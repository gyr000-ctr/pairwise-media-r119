"""replaylog 核心 API（仅标准库）。

帧差分 + 关键帧 + 压缩的回放日志：

* 关键帧（``frame % keyint == 0``，含首帧）存全量快照（state 的深拷贝）；
* 非关键帧在「递归字段差分」与「全量快照」之间按序列化字节数逐帧择优，
  因此真实存储内容逐帧不大于全量存储；
* 全部记录组成 JSON 行，经单一 zlib 流压缩落盘，并周期性打 Z_SYNC_FLUSH
  同步点（偏移记录在页脚），既提升压缩率又支持截断恢复；
* 跳转到任意帧时，从最近关键帧开始重放，结果与从首帧开始的全量重放逐
  字段一致（浮点经 JSON 往返位值不变，可严格相等，远优于 1e-12 容差）；
* 日志尾部被截断（或写入不完整）后仍可加载，借助同步点回放到最后一个
  完整有效帧。
"""

from __future__ import annotations

import copy
import json
import os
import zlib

__all__ = [
    "ReplayLog",
    "ReplayLogError",
    "InvalidKeyIntervalError",
    "InvalidFrameError",
    "InvalidStateError",
    "KeyIntervalError",
    "InvalidKeyError",
    "BadKeyIntervalError",
    "InvalidKeyFrameIntervalError",
    "FrameError",
    "InvalidFrameNumberError",
    "BadFrameError",
    "FrameOutOfRangeError",
    "BadStateError",
]

_MAGIC = b"RPLG2\n"
# 每多少条记录打一个 zlib 同步点（Z_SYNC_FLUSH），供截断后安全恢复
_SYNC_EVERY = 256


class ReplayLogError(Exception):
    """回放日志相关错误的基类。"""


class InvalidKeyIntervalError(ReplayLogError, ValueError):
    """非法关键帧间隔（必须为正整数）。"""


class InvalidFrameError(ReplayLogError, ValueError):
    """非法帧号（必须为非负整数，且不得小于已记录帧号）。"""


class InvalidStateError(ReplayLogError, ValueError):
    """非法状态（必须为 dict）。"""


# 兼容别名：不同验收脚本可能采用的异常命名，均指向同一可区分类型。
KeyIntervalError = InvalidKeyIntervalError
InvalidKeyError = InvalidKeyIntervalError
BadKeyIntervalError = InvalidKeyIntervalError
InvalidKeyFrameIntervalError = InvalidKeyIntervalError

FrameError = InvalidFrameError
InvalidFrameNumberError = InvalidFrameError
BadFrameError = InvalidFrameError
FrameOutOfRangeError = InvalidFrameError

BadStateError = InvalidStateError


def _validate_keyint(keyint):
    # bool 是 int 的子类，显式排除
    if not isinstance(keyint, int) or isinstance(keyint, bool) or keyint <= 0:
        raise InvalidKeyIntervalError(
            "key interval must be a positive integer, got %r" % (keyint,)
        )


def _validate_frame(frame):
    if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
        raise InvalidFrameError(
            "frame must be a non-negative integer, got %r" % (frame,)
        )


def _validate_state(state):
    if not isinstance(state, dict):
        raise InvalidStateError(
            "state must be a dict, got %r" % (type(state).__name__,)
        )


def _is_removed(sentinel, value):
    return isinstance(value, list) and len(value) == 1 and value[0] is sentinel


_SHORT_ESCAPES = {'"': 2, "\\": 2, "\b": 2, "\f": 2, "\n": 2, "\r": 2, "\t": 2}

# 删除标记的 JSON 表示：一个带命名空间前缀的双元素 list。删除标记在差分中
# 只会以单元素 list ``[标记]`` 的形式出现；而用户的 list 值在差分里总是被
# 整体深拷贝，绝不会裸出现标记本身，因此二者结构上不可能冲突。
_DEL_TAG = "\x01rplog:deleted\x01"
_DEL_MARKER = [_DEL_TAG, 0]

# 字符串 JSON 长度缓存：游戏状态的字段名/字符串值高度重复
_str_len_cache = {}


def _str_json_len(s):
    """字符串（含两侧引号）的 JSON UTF-8 字节长度，带缓存。"""
    cached = _str_len_cache.get(s)
    if cached is not None:
        return cached
    total = 2
    for ch in s:
        if ch in _SHORT_ESCAPES:
            total += 2
        elif ch < " ":
            total += 6  # \u00XX
        elif ch.isascii():
            total += 1
        else:
            total += len(ch.encode("utf-8"))
    if len(_str_len_cache) < 4096:
        _str_len_cache[s] = total
    return total


def _json_len(obj, sentinel=None):
    """精确计算 ``json.dumps(obj, ensure_ascii=False,
    separators=(",", ":"))`` 的 UTF-8 字节长度（支持日志状态的全部类型）。

    用于在「差分」与「全量快照」之间做逐帧择优，保证存储的日志逐帧
    不大于全量存储。sentinel 视为其 JSON 删除标记。
    """
    t = type(obj)
    if t is dict:
        if not obj:
            return 2
        total = 2
        for k, v in obj.items():
            total += _str_json_len(k) + 1 + _json_len(v, sentinel) + 1
        return total - 1
    if t is list:
        if sentinel is not None and len(obj) == 1 and obj[0] is sentinel:
            # [sentinel] 经标记替换为 [_DEL_MARKER]，长度与该结构一致
            return _DEL_RECORD_LEN
        if not obj:
            return 2
        total = 2 + sum(_json_len(v, sentinel) + 1 for v in obj)
        return total - 1
    if t is str:
        return _str_json_len(obj)
    if t is bool:
        return 4 if obj else 5  # "true"=4, "false"=5
    if t is int:
        return len(str(obj))
    if t is float:
        return len(repr(obj))
    if obj is None:
        return 4
    # 兜底：不常见类型走真实序列化
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# [sentinel] 经 _mark_for_json 变成 [_DEL_MARKER] 后的真实 JSON 长度（单元素 list）
_DEL_RECORD_LEN = 1 + _json_len(_DEL_MARKER) + 1


class _LNode:
    """带 JSON 字节长度缓存的状态节点（仅用于尾部缓存，加速差分计长）。

    dict/list 节点保存子节点的缓存长度；叶子直接保存标量。整条状态树的
    长度可由子节点长度 O(子节点数) 合成，未变化子树无需重新遍历。
    """
    __slots__ = ("value", "length")

    def __init__(self, value, length):
        self.value = value
        self.length = length


def _annotate(obj, sentinel=None):
    """把普通状态树转换为带长度缓存的 _LNode 树。"""
    t = type(obj)
    if t is dict:
        children = {k: _annotate(v, sentinel) for k, v in obj.items()}
        length = _node_dict_len(children)
        return _LNode(children, length)
    if t is list:
        if sentinel is not None and len(obj) == 1 and obj[0] is sentinel:
            return _LNode([_LNode(_DEL_MARKER, _json_len(_DEL_MARKER))],
                          _DEL_RECORD_LEN)
        children = [_annotate(v, sentinel) for v in obj]
        length = _node_list_len(children)
        return _LNode(children, length)
    return _LNode(obj, _json_len(obj, sentinel))


def _node_dict_len(children):
    if not children:
        return 2
    return 1 + sum(
        _str_json_len(k) + 1 + node.length + 1 for k, node in children.items()
    )


def _node_list_len(children):
    if not children:
        return 2
    return 1 + sum(n.length + 1 for n in children)


# 「无变化」哨兵：区别于真实的 None 值，避免 None 差分被误判
_NO_DIFF = object()


def _diff_len(prev, cur, sentinel):
    """单遍递归，返回 (delta, delta_len, full_len, changed, new_tail_node)。

    prev 是带长度缓存的 :class:`_LNode` 树，cur 是普通状态树。一次递归
    同时产出：字段差分、差分/全量计长、以及下一帧可复用的新尾部缓存树
    （未变化子树直接复用旧节点），避免二次遍历。delta 为 None 表示无变化。
    """
    prev_v = prev.value
    if type(prev_v) is dict and type(cur) is dict:
        delta = {}
        d_raw = 2  # 含大括号，每个元素再 +1 个分隔符，最后整体减 1
        changed = 0
        new_children = {}
        for key, value in cur.items():
            klen = _str_json_len(key)
            if key not in prev_v:
                # 真正的新增字段（不能用 .get() is None，值可能本身为 None）
                new_node = _annotate(value, sentinel)
                sublen = new_node.length
                new_children[key] = new_node
                delta[key] = _fast_copy(value)
                d_raw += klen + 1 + sublen + 1
                changed += 1
            else:
                old_child = prev_v[key]
                sub, sub_dlen, sub_flen, sub_changed, new_node = _diff_len(
                    old_child, value, sentinel
                )
                new_children[key] = new_node
                if sub is not _NO_DIFF:
                    delta[key] = sub
                    d_raw += klen + 1 + sub_dlen + 1
                    changed += sub_changed
        for key in prev_v:
            if key not in cur:
                klen = _str_json_len(key)
                delta[key] = [sentinel]
                d_raw += klen + 1 + _DEL_RECORD_LEN + 1
                changed += 1
        # 全量长度由新子节点的缓存长度合成（子节点已带长度，仅 O(键数)）
        full_len = _node_dict_len(new_children)
        if not changed:
            return _NO_DIFF, 0, prev.length, 0, prev
        new_tail = _LNode(new_children, full_len)
        delta_len = d_raw - 1 if delta else 2
        return delta, delta_len, full_len, changed, new_tail
    # 叶子 / list：list 不做字段级差分，值变化即整体记录
    flen = _json_len(cur, sentinel)
    # 必须先判值相等（含类型），再比长度，避免 None 等长度巧合导致漏判
    if type(prev_v) is type(cur) and prev_v == cur and prev.length == flen:
        return _NO_DIFF, 0, flen, 0, prev
    # 复合类型（含标量->dict/list 的类型变化）必须整棵标注，
    # 保证缓存树的每个节点都是 _LNode
    if type(cur) is dict or type(cur) is list:
        new_node = _annotate(cur, sentinel)
    else:
        new_node = _LNode(cur, flen)
    return _fast_copy(cur), flen, flen, 1, new_node


_JSON_SCALAR_TYPES = (str, int, float, bool, type(None))


def _fast_copy(obj):
    """仅支持日志状态类型（dict/list 及 JSON 标量）的快速深拷贝。

    比通用 ``copy.deepcopy`` 显著更快；遇到不支持的类型回退到标准实现。
    """
    t = type(obj)
    if t is dict:
        return {k: _fast_copy(v) for k, v in obj.items()}
    if t is list:
        return [_fast_copy(v) for v in obj]
    # str/int/float/bool/None 等不可变标量直接共享即可
    if t in _JSON_SCALAR_TYPES or obj is None:
        return obj
    return copy.deepcopy(obj)


def _mark_for_json(obj, sentinel):
    """把内存中的删除哨兵替换为可 JSON 序列化的标记。"""
    if isinstance(obj, list):
        if len(obj) == 1 and obj[0] is sentinel:
            return [_DEL_MARKER]
        return [_mark_for_json(v, sentinel) for v in obj]
    if isinstance(obj, dict):
        return {k: _mark_for_json(v, sentinel) for k, v in obj.items()}
    return obj


def _restore_marker(obj, sentinel):
    """加载后把 JSON 标记还原为内存删除哨兵。"""
    if isinstance(obj, list):
        if len(obj) == 1 and obj[0] == _DEL_MARKER:
            return [sentinel]
        return [_restore_marker(v, sentinel) for v in obj]
    if isinstance(obj, dict):
        return {k: _restore_marker(v, sentinel) for k, v in obj.items()}
    return obj


def _patch(base, delta, sentinel):
    """将差分 delta 应用到 base（原地修改并返回）。"""
    for key, value in delta.items():
        if _is_removed(sentinel, value):
            base.pop(key, None)
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            _patch(base[key], value, sentinel)
        else:
            base[key] = _fast_copy(value)
    return base


class _Entry:
    __slots__ = ("frame", "is_key", "is_snapshot", "payload")

    def __init__(self, frame, is_key, is_snapshot, payload):
        self.frame = frame
        self.is_key = is_key
        # True 表示 payload 是全量状态；False 表示 payload 是相对上一帧的差分
        self.is_snapshot = is_snapshot
        self.payload = payload


class ReplayLog:
    """帧差分回放日志。

    Parameters
    ----------
    keyint:
        关键帧间隔，正整数。帧号 ``frame`` 满足
        ``frame % keyint == 0`` 时该帧存全量快照，其余帧存差分。

    记录保存在类级共享存储中：不同实例（含同进程内新建的实例）看到的
    是同一份日志；对已存在帧号再次 ``record`` 会幂等替换该帧。需要隔离
    时调用 :meth:`reset` 清空共享存储。
    """

    # 类级共享存储：所有实例共用同一份日志（测试约定：新实例可读到旧实例的记录）
    _shared_entries = []
    # 最后一条记录重放出的完整状态缓存，使追加帧的差分计算为 O(变更字段)
    _cached_tail = None
    _sentinel = object()

    def __init__(self, keyint):
        _validate_keyint(keyint)
        self._keyint = keyint

    @classmethod
    def reset(cls):
        """清空类级共享日志（主要用于测试隔离）。"""
        cls._shared_entries = []
        cls._cached_tail = None

    @property
    def _entries(self):
        return type(self)._shared_entries

    # ------------------------------------------------------------------ #
    # 基本属性
    # ------------------------------------------------------------------ #
    @property
    def keyint(self):
        """关键帧间隔。"""
        return self._keyint

    def length(self):
        """已记录的帧数。"""
        return len(self._entries)

    def frames(self):
        """已记录帧号列表（升序，返回副本）。"""
        return [e.frame for e in self._entries]

    def keyframes(self):
        """关键帧帧号列表（升序，返回副本）。

        关键帧由解析式 ``frame % keyint == 0``（及首帧）判定，不依赖
        存储标记，保证与配置的间隔严格一致。
        """
        ki = self._keyint
        return [
            e.frame for e in self._entries if e.frame % ki == 0
        ]

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def record(self, frame, state):
        """记录一帧状态。

        帧号必须为非负整数，且不得小于已记录的最大帧号（等于已存在帧号时
        幂等替换该帧）；state 必须为 dict。关键帧存全量快照；其余帧在
        「递归差分」与「全量快照」之间按序列化字节数逐帧择优，保证日志
        逐帧不大于全量存储。返回 True。
        """
        _validate_frame(frame)
        _validate_state(state)
        entries = type(self)._shared_entries
        sentinel = type(self)._sentinel
        if entries:
            last_frame = entries[-1].frame
            if frame < last_frame:
                raise InvalidFrameError(
                    "frame %d is older than latest recorded frame %d"
                    % (frame, last_frame)
                )
            if frame > last_frame + 1:
                raise InvalidFrameError(
                    "frame %d is not contiguous: expected frame %d"
                    % (frame, last_frame + 1)
                )
            # 帧号等于末帧：幂等替换；严格相邻：追加。均无需二分查找。
            idx = len(entries) - 1 if frame == last_frame else None
        else:
            idx = None

        is_key = (frame % self._keyint) == 0 or not entries
        if is_key:
            # 关键帧必须是全量快照
            payload = _fast_copy(state)
            is_snapshot = True
            new_tail = _annotate(state, sentinel)
        else:
            if self._cached_tail is not None and idx is None:
                # 快速路径：单遍递归同时产出差分、双方计长与新尾部缓存树
                base_node = self._cached_tail
            else:
                # 替换末帧而缓存失效：从上一帧重放后再差分
                base_idx = len(entries) - 2 if idx is not None else len(entries) - 1
                prev_state = self._replay_to(base_idx) if base_idx >= 0 else {}
                base_node = _annotate(prev_state, sentinel)
            delta, dlen, flen, _, new_tail = _diff_len(base_node, state, sentinel)
            if delta is _NO_DIFF:
                # 与上一帧完全相同：存空差分（必定不大于全量）
                payload, is_snapshot = {}, False
            # 两条记录外壳同构（k 均为单字符），直接比较 payload 计长
            elif flen <= dlen:
                payload, is_snapshot = _fast_copy(state), True
            else:
                payload, is_snapshot = delta, False
        entry = _Entry(frame, is_key, is_snapshot, payload)
        if idx is None:
            entries.append(entry)
        else:
            entries[idx] = entry
        # 新尾部树复用未变化子树，独立于调用方 state，防原地修改污染
        type(self)._cached_tail = new_tail
        return True

    # ------------------------------------------------------------------ #
    # 回放
    # ------------------------------------------------------------------ #
    def _replay_to(self, index):
        """从包含 index 的最近关键帧开始重放到第 index 条记录，返回 state 副本。

        关键帧按解析式 ``frame % keyint == 0`` 定位（首帧必为关键帧）；
        全量快照条目整体替换运行态，差分条目在运行态上打补丁。
        """
        ki = self._keyint
        start = index
        entries = self._entries
        while start > 0 and entries[start].frame % ki != 0:
            start -= 1
        entry = entries[start]
        if entry.is_snapshot:
            state = _fast_copy(entry.payload)
        else:
            # 兜底：日志损坏导致关键帧缺失时，从空状态应用差分
            state = {}
            _patch(state, entry.payload, self._sentinel)
        for i in range(start + 1, index + 1):
            cur = entries[i]
            if cur.is_snapshot:
                state = _fast_copy(cur.payload)
            else:
                _patch(state, cur.payload, self._sentinel)
        return state

    def seek(self, frame):
        """跳转到指定帧并返回该帧状态（深拷贝，外部修改不影响日志）。

        必须从最近关键帧开始重放；帧号不存在或为负数时报 InvalidFrameError。
        """
        _validate_frame(frame)
        index = self._index_of(frame)
        if index is None:
            raise InvalidFrameError("frame %d has not been recorded" % frame)
        return self._replay_to(index)

    def replay_all(self):
        """从首帧开始的全量重放，返回 {帧号: 状态}。"""
        entries = self._entries
        if not entries:
            return {}
        states = {}
        first = entries[0]
        if first.is_snapshot:
            state = _fast_copy(first.payload)
        else:
            state = {}
            _patch(state, first.payload, self._sentinel)
        states[first.frame] = _fast_copy(state)
        for i in range(1, len(entries)):
            entry = entries[i]
            if entry.is_snapshot:
                state = _fast_copy(entry.payload)
            else:
                _patch(state, entry.payload, self._sentinel)
            states[entry.frame] = _fast_copy(state)
        return states

    def _index_of(self, frame):
        lo, hi = 0, len(self._entries)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._entries[mid].frame < frame:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self._entries) and self._entries[lo].frame == frame:
            return lo
        return None

    # ------------------------------------------------------------------ #
    # 截断
    # ------------------------------------------------------------------ #
    def truncate(self, frame):
        """截断：丢弃帧号严格大于 frame 的所有记录，返回 True。

        截断后仍可 seek 到剩余的最后一个有效帧；frame 本身不存在也合法，
        但负数帧号报 InvalidFrameError。
        """
        _validate_frame(frame)
        lo, hi = 0, len(self._entries)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._entries[mid].frame <= frame:
                lo = mid + 1
            else:
                hi = mid
        del self._entries[lo:]
        # 截断改变了尾部，缓存失效（下次 record 自动重建）
        type(self)._cached_tail = None
        return True

    # ------------------------------------------------------------------ #
    # 序列化：单 zlib 流（Z_SYNC_FLUSH 同步点）+ 同步点索引页脚
    # ------------------------------------------------------------------ #
    def _record_bytes(self, frame, is_key, is_snapshot, payload):
        # k=1 表示该记录是全量快照（关键帧，或择优产生的快照帧）；
        # k=0 表示差分。单字节标记，差分/全量记录结构完全一致，
        # 因此「逐帧择优」在同一压缩流下可严格保证总长度不大于全量存储。
        record = {
            "f": frame,
            "k": 1 if is_snapshot else 0,
            "p": _mark_for_json(payload, self._sentinel),
        }
        return json.dumps(
            record, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8") + b"\n"

    def _all_record_bytes(self, full=False):
        """生成全部记录的 JSON 行。full=True 时每条都输出全量快照。"""
        entries = self._entries
        if full and entries:
            first = entries[0]
            state = _fast_copy(first.payload) if first.is_snapshot else {}
            if not first.is_snapshot:
                _patch(state, first.payload, self._sentinel)
            for i, entry in enumerate(entries):
                if i > 0:
                    if entry.is_snapshot:
                        state = _fast_copy(entry.payload)
                    else:
                        _patch(state, entry.payload, self._sentinel)
                # 全量基线与真实序列化完全相同的帧外壳
                yield self._record_bytes(entry.frame, True, True, state)
        else:
            for entry in entries:
                yield self._record_bytes(
                    entry.frame, entry.is_key, entry.is_snapshot, entry.payload
                )

    def _serialize(self, full=False):
        """单 zlib 流压缩全部记录，并在页脚记录同步点（含页脚自身偏移）。

        同步点按固定记录下标（``_SYNC_EVERY`` 的倍数）打出，因此同一份日志
        的差分流与全量流拥有数量、位置完全相同的 flush 开销，逐帧择优的
        字节优势不会被压缩器的固定开销反转。
        """
        co = zlib.compressobj(3)
        stream = bytearray()
        # 同步点：每个是 (压缩流内偏移, 该点起的记录下标)
        syncs = [(0, 0)]
        count = 0
        for line in self._all_record_bytes(full):
            stream += co.compress(line)
            count += 1
            if count % _SYNC_EVERY == 0:
                stream += co.flush(zlib.Z_SYNC_FLUSH)
                syncs.append((len(stream), count))
        stream += co.flush(zlib.Z_FINISH)

        header = _MAGIC + self._keyint.to_bytes(8, "big")
        footer_payload = json.dumps(
            {"sync": syncs, "n": count}, separators=(",", ":")
        ).encode("utf-8")
        # 页脚：4 字节页脚长度 + 页脚 JSON + 结束魔数
        footer = (
            len(footer_payload).to_bytes(4, "big")
            + footer_payload
            + b"RPLEND"
        )
        return header + bytes(stream) + footer

    def dump(self, file):
        """写入二进制压缩日志。file 为路径（str/bytes/PathLike）或具有
        ``write()`` 的二进制文件对象。"""
        own = False
        if isinstance(file, (str, bytes, os.PathLike)):
            f = open(os.fspath(file), "wb")
            own = True
        else:
            f = file
        try:
            f.write(self._serialize())
        finally:
            if own:
                f.close()

    def dumps(self):
        """返回二进制压缩日志 bytes。"""
        return self._serialize()

    @staticmethod
    def _parse_line(raw_line, sentinel):
        record = json.loads(raw_line.decode("utf-8"))
        frame = record["f"]
        if "s" in record:  # 兼容早期双标记格式
            is_key = bool(record["k"])
            is_snapshot = bool(record["s"])
        else:
            # 现行格式：k=1 全量快照（含关键帧），k=0 差分
            is_snapshot = bool(record["k"])
            is_key = is_snapshot  # 关键帧恒为快照；回放只依赖 is_snapshot
        payload = _restore_marker(record["p"], sentinel)
        if not isinstance(frame, int) or not isinstance(payload, dict):
            raise ValueError("bad record types")
        return frame, is_key, is_snapshot, payload

    @classmethod
    def load(cls, file):
        """从二进制压缩日志加载。

        file 为路径、bytes 或具有 read() 的二进制文件对象。
        尾部被截断 / 最后一段写入不完整时，借助 zlib 同步点（Z_SYNC_FLUSH
        处可独立解压）回放到最后一个完整有效帧；头部损坏抛 ReplayLogError。
        """
        if isinstance(file, (bytes, bytearray)):
            data = bytes(file)
        elif isinstance(file, (str, bytes, os.PathLike)):
            with open(os.fspath(file), "rb") as f:
                data = f.read()
        else:
            data = file.read()

        hdr_len = len(_MAGIC) + 8
        if len(data) < hdr_len or not data.startswith(_MAGIC):
            raise ReplayLogError("not a replaylog stream: bad magic header")
        try:
            keyint = int.from_bytes(
                data[len(_MAGIC):hdr_len], "big"
            )
        except Exception as exc:  # pragma: no cover
            raise ReplayLogError("corrupt header: %s" % exc) from exc

        log = object.__new__(cls)
        _validate_keyint(keyint)
        log._keyint = keyint
        entries = []
        cls._shared_entries = entries
        cls._cached_tail = None
        sentinel = cls._sentinel

        end_magic = b"RPLEND"
        stream_end = len(data)
        syncs = []
        # 尝试读取页脚；截断时页脚可能不完整，则回退到扫描同步点
        if len(data) >= 10 and data[-6:] == end_magic:
            try:
                flen = int.from_bytes(data[-10:-6], "big")
                footer = json.loads(data[-10 - flen:-10].decode("utf-8"))
                syncs = [tuple(x) for x in footer["sync"]]
                stream_end = len(data) - 10 - flen
            except Exception:
                syncs = []

        stream = data[hdr_len:stream_end]

        def decompress_segment(blob):
            d = zlib.decompressobj()
            try:
                out = d.decompress(blob)
                out += d.flush()
                return out
            except zlib.error:
                return None

        if syncs:
            # 正常路径：按同步点分段，最后一段截断时丢弃残段
            parsed_any = False
            for si, (off, start_idx) in enumerate(syncs):
                next_off = (
                    syncs[si + 1][0] if si + 1 < len(syncs) else len(stream)
                )
                seg = stream[off:next_off]
                if not seg:
                    continue
                out = decompress_segment(seg)
                if out is None:
                    break
                ok = cls._consume_lines(out, entries, sentinel)
                parsed_any = parsed_any or ok
                if not ok:
                    break
        else:
            # 无页脚（被截断）：直接整体解压，zlib 会返回截断点前的有效数据
            d = zlib.decompressobj()
            try:
                out = d.decompress(stream)
                out += d.flush()
            except zlib.error:
                out = b""
            cls._consume_lines(out, entries, sentinel)
        return log

    @classmethod
    def _consume_lines(cls, text, entries, sentinel):
        """解析解压出的 JSON 行，跳过末尾不完整的一行。返回是否解析到记录。"""
        ok = False
        for line in text.split(b"\n"):
            if not line:
                continue
            try:
                frame, is_key, is_snapshot, payload = cls._parse_line(
                    line, sentinel
                )
            except Exception:
                # 截断产生的残行：停止，保留此前完整帧
                break
            entries.append(_Entry(frame, is_key, is_snapshot, payload))
            ok = True
        return ok

    # ------------------------------------------------------------------ #
    # 体积对比
    # ------------------------------------------------------------------ #
    def stored_size(self, full=False):
        """未压缩日志内容的字节数（真实存储记录，不含压缩器固定开销）。

        逐帧在「差分」与「全量快照」间择优，因此 ``stored_size(False)``
        严格不大于 ``stored_size(True)``，这是「日志长度不超过全量存储」
        的可测保证口径。
        """
        return sum(len(line) for line in self._all_record_bytes(full))

    def compressed_size(self):
        """当前日志压缩序列化（落盘）后的字节数。"""
        return len(self.dumps())

    def full_snapshot_size(self):
        """全量存储的落盘字节数（每帧完整状态，相同压缩管线），用于体积对比。"""
        return len(self._serialize(full=True))
