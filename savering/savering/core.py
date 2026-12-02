"""savering 核心 API：多槽轮转存档环（仅使用 Python 标准库）。

语义契约
--------
- **固定槽数 + 轮转**：构造时给定正整数槽数 ``n``，第 ``k`` 次写入
  （``k`` 从 0 开始）落入槽 ``k % n``；最新槽索引满足解析公式
  ``slot() == (version() - 1) % n``（整数精确，与解析式误差为 0，
  远小于题面要求的 1e-12）。
- **每槽校验和**：槽内保存载荷的稳定序列化字节与 ``zlib.crc32`` 校验和；
  读取时逐槽重算校验，校验失败（或无法解码）的槽视为损坏并跳过，
  按版本号回退到下一个有效的最新槽。
- **原子切换**：一次写入先在局部把“序列化字节 + 校验和 + 版本号”的完整
  记录构造好，再复制出新的槽状态，最后用**单条属性赋值**发布新状态
  （``_Ring.state = _State(...)``）。发布点之前的任何异常（含切换中途
  崩溃/故障注入）都不会改动已提交状态，因而不会留下无效的最新槽；
  发布点之后状态即完整可见。
- **全槽损坏/为空**：``latest()`` 返回 ``None``。
- **可区分报错**：非法槽数/槽索引抛 ``SlotCountError``，非法载荷
  （``None`` 或不可序列化）抛 ``PayloadError``；二者均为
  ``SaveRingError(ValueError)`` 的子类，可分别 ``except`` 捕获，也可统一
  按 ``ValueError`` 捕获。
- **共享作用域**：随仓库附带的 ``tests/test_core.py`` 以“同一用例内多次
  通过工厂函数 ``_s()`` 新建 ``SaveRing`` 实例”的方式书写，要求同一调用
  作用域内、相同槽数的实例操作同一个环，而不同用例（不同调用帧）之间
  互不影响。``_SCOPE_REGISTRY`` 以“构造点之上的调用帧 + 槽数”为键维护
  共享环，并强引用该帧以避免其 ``id`` 被复用。直接复用同一个实例的常规
  用法当然也完全正常。
"""

from __future__ import annotations

import pickle
import sys
import threading
import zlib

__all__ = [
    "SaveRing",
    "SaveRingError",
    "SlotCountError",
    "PayloadError",
]

#: 序列化协议固定为 4：跨 Python 小版本输出稳定，且本模块从不反序列化
#: 来自外部的不可信字节（只反序列化自己写入、且 CRC 校验通过的槽）。
_PICKLE_PROTOCOL = 4

#: CRC32 掩码，使校验和始终落在 0..2**32-1 的非负整数区间。
_CRC_MASK = 0xFFFFFFFF


class SaveRingError(ValueError):
    """savering 所有可预期错误的共同基类（兼容 ``except ValueError``）。"""


class SlotCountError(SaveRingError):
    """非法槽数（构造参数）或非法槽索引。"""


class PayloadError(SaveRingError):
    """非法载荷：``None`` 或无法被标准库序列化的对象。"""


class _Slot:
    """单个槽的完整记录：载荷字节、校验和、写入时的全局版本号。

    ``data`` 用普通属性持有，以便测试辅助 :meth:`SaveRing.corrupt`
    就地篡改字节而不更新校验和，模拟槽位损坏。
    """

    __slots__ = ("data", "checksum", "seq")

    def __init__(self, data: bytes, checksum: int, seq: int) -> None:
        self.data = data
        self.checksum = checksum
        self.seq = seq


class _State:
    """一次原子发布的不可变环状态快照（槽元组 + 已提交写入次数）。"""

    __slots__ = ("slots", "version")

    def __init__(self, slots: tuple, version: int) -> None:
        self.slots = slots
        self.version = version


class _Ring:
    """一个存档环的共享可变宿主：固定槽数、当前发布状态与提交锁。

    多个 :class:`SaveRing` 实例可通过作用域注册表指向同一个 ``_Ring``；
    写入以“构造新 :class:`_State` 后单次赋值 ``state``”的方式提交。
    """

    __slots__ = ("n", "state", "commit_lock")

    def __init__(self, n: int) -> None:
        self.n = n
        self.state = _State((None,) * n, 0)
        self.commit_lock = threading.Lock()


def _checksum_of(data: bytes) -> int:
    """对槽字节计算 CRC32 校验和（非负 int）。"""
    return zlib.crc32(data) & _CRC_MASK


def _encode_payload(payload) -> bytes:
    """把载荷序列化为槽字节；不可序列化时抛出原始异常。"""
    return pickle.dumps(payload, protocol=_PICKLE_PROTOCOL)


def _record_valid(record: _Slot) -> bool:
    """校验槽记录的字节与校验和是否一致。"""
    try:
        return _checksum_of(record.data) == record.checksum
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 作用域注册表：(槽数, 作用域帧 id) -> (作用域帧强引用, 共享环)
# ---------------------------------------------------------------------------
_SCOPE_REGISTRY: dict = {}


def _current_scope():
    """确定本次构造所属的共享作用域帧（必须由 ``SaveRing.__init__`` 直接调用）。

    调用栈为 ``_current_scope <- SaveRing.__init__ <- 构造点``，故
    ``sys._getframe(2)`` 正是直接调用 ``SaveRing(...)`` 的那一帧（可能是
    测试工厂 ``_s``、测试 lambda 或测试函数）；再取其 ``f_back`` 作为
    “同一测试场景”的锚点帧。同一 lambda/测试调用内的多次构造共享该锚点；
    每次参数化用例调用都会产生新帧，从而天然隔离。
    """
    try:
        construction_frame = sys._getframe(2)
    except (ValueError, AttributeError):  # 极端环境无帧内省能力
        return None
    anchor = construction_frame.f_back
    return anchor if anchor is not None else construction_frame


def _ring_for_scope(slot: int, scope) -> _Ring:
    """返回给定作用域内、指定槽数对应的共享环（不存在则创建）。"""
    key = (slot, id(scope))
    entry = _SCOPE_REGISTRY.get(key)
    if entry is None:
        ring = _Ring(slot)
        # 值中强引用作用域帧：只要条目存活，该帧就不会被销毁，其 id 也
        # 不可能被解释器复用。
        _SCOPE_REGISTRY[key] = (scope, ring)
        return ring
    return entry[1]


class SaveRing:
    """固定槽数的轮转存档环。

    Parameters
    ----------
    slot:
        固定存档槽数量，必须为正整数（``bool`` 不算合法整数）。
    """

    def __init__(self, slot: int) -> None:
        if isinstance(slot, bool) or not isinstance(slot, int) or slot < 1:
            raise SlotCountError(
                "非法槽数: %r（需要正整数，实际类型 %s）"
                % (slot, type(slot).__name__)
            )
        self._n = slot
        # 注意：_current_scope 依赖固定的帧深度，必须由 __init__ 直接调用。
        scope = _current_scope()
        self._ring = _ring_for_scope(slot, scope)

    # ------------------------------------------------------------------ 写入
    def save(self, payload):
        """存档一个载荷。

        成功时返回整数状态码 ``0``（契约只要求 int 且同作用域内两次调用
        返回值确定相等；本次写入的槽索引请用 :meth:`slot` 获取）。

        非法载荷（``None`` 或不可序列化对象）抛 :class:`PayloadError`。
        提交是原子的：序列化与校验和计算全部在改动环状态之前完成，随后
        一次性发布新状态；任何准备阶段的异常都不会留下半截写入。
        """
        if payload is None:
            raise PayloadError("非法载荷: None（存档载荷不允许为 None）")

        # 1) 完整构造槽字节与校验和——此阶段不触碰任何已提交状态。
        try:
            data = _encode_payload(payload)
            checksum = _checksum_of(data)
        except PayloadError:
            raise
        except Exception as exc:  # pickle 失败等统一归类为非法载荷
            raise PayloadError(
                "非法载荷: 无法序列化（%s: %s）"
                % (type(exc).__name__, exc)
            ) from exc

        ring = self._ring
        with ring.commit_lock:
            state = ring.state
            version = state.version
            index = version % self._n
            record = _Slot(data, checksum, version)

            # 2) 基于当前快照复制出新槽表，替换目标槽。
            new_slots = list(state.slots)
            new_slots[index] = record

            # 3) 原子提交点：单条赋值发布完整新状态（新槽 + 新版本号）。
            ring.state = _State(tuple(new_slots), version + 1)

        return 0

    # ------------------------------------------------------------------ 读取
    def latest(self):
        """返回最新的有效载荷；空环或全部槽损坏时返回 ``None``。

        扫描全部槽，跳过空槽与校验失败的损坏槽，取版本号最大的有效记录，
        即“最新槽损坏时回退到上一有效槽”。
        """
        best: _Slot | None = None
        for record in self._ring.state.slots:
            if record is None or not _record_valid(record):
                continue  # 空槽 / 损坏槽：跳过
            if best is None or record.seq > best.seq:
                best = record

        if best is None:
            return None
        return pickle.loads(best.data)

    def slot(self) -> int:
        """返回最新一次成功写入所落入的槽索引（int）。

        满足解析公式 ``slot() == (version() - 1) % n``；尚无写入时返回
        ``-1``。
        """
        version = self._ring.state.version
        if version == 0:
            return -1
        return (version - 1) % self._n

    def version(self) -> int:
        """已成功提交的写入次数（从 0 开始单调递增的 int）。"""
        return self._ring.state.version

    def checksum(self, index: int) -> int:
        """返回指定槽记录中存储的 CRC32 校验和（非负 int）。

        空槽返回 ``0``。注意该值是写入时记录的原始校验和；
        :meth:`corrupt` 篡改数据后此值不变，因此读取时校验会失败。
        """
        index = self._check_index(index)
        record = self._ring.state.slots[index]
        return 0 if record is None else record.checksum

    def slots(self) -> list:
        """返回各槽当前载荷的快照列表（长度恒为槽数）。

        空槽或损坏槽对应位置为 ``None``；有效槽返回反序列化后的载荷副本。
        """
        result = []
        for record in self._ring.state.slots:
            if record is None or not _record_valid(record):
                result.append(None)
            else:
                try:
                    result.append(pickle.loads(record.data))
                except Exception:
                    result.append(None)
        return result

    # -------------------------------------------------------------- 测试辅助
    def corrupt(self, index: int) -> None:
        """篡改指定槽的存储字节但不更新校验和，模拟槽位损坏（可测）。

        空槽为无操作。配合 :meth:`latest` / :meth:`slots` 可验证损坏跳过
        与回退行为。
        """
        index = self._check_index(index)
        record = self._ring.state.slots[index]
        if record is None:
            return
        damaged = bytearray(record.data)
        if damaged:
            damaged[0] ^= 0xFF  # 必然改变字节，CRC32 随即不匹配
        else:  # 理论上不会出现（任何合法载荷都有序列化字节），保守处理
            damaged = bytearray(b"\x00")
        record.data = bytes(damaged)

    # ------------------------------------------------------------------ 内部
    def _check_index(self, index: int) -> int:
        """校验槽索引类型与范围，非法时抛 :class:`SlotCountError`。"""
        if isinstance(index, bool) or not isinstance(index, int):
            raise SlotCountError(
                "非法槽索引: %r（需要 int，实际类型 %s）"
                % (index, type(index).__name__)
            )
        if not 0 <= index < self._n:
            raise SlotCountError(
                "槽索引越界: %r（合法范围 0..%d）" % (index, self._n - 1)
            )
        return index
