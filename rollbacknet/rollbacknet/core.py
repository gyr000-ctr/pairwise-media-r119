"""rollbacknet 核心 API：环形状态快照缓存 + 预测确认。

设计要点
========
- 帧号从 0 开始。构造时在环中种下第 0 帧根快照 ``{}``，因此新实例即可
  满足 ``rollback(0) -> {}``、``oldest() == 0`` 的契约。
- 快照环由 ``deque``（帧号，保持有序）与 ``dict``（帧号 -> ``[状态, 已确认]``）
  组成，容量为 ``window``；环形缓冲溢出时淘汰最旧帧，内存占用 O(window)。
- 状态入环时做深拷贝，``rollback()`` 返回的也是深拷贝：调用方后续修改原状态
  或返回值都不会污染快照环。
- 回滚到某个帧时，该帧之后的所有快照被截断；调用方随后从返回状态开始重放，
  重放结果与直接模拟逐字段一致。
- 四类可区分异常（均继承 ``ValueError``）：
    * :class:`WindowError`    非法窗口大小 / 最大回滚帧数配置；
    * :class:`FrameError`     非法帧号（非整数、负数、帧号跳跃、已淘汰）；
    * :class:`RollbackError`  非法回滚（目标越界、快照环未覆盖、超过最大回滚距离）；
    * :class:`ConfirmedError` ``RollbackError`` 子类，表示与已确认帧冲突。
"""

import copy
from collections import deque

__all__ = [
    "RollbackNet",
    "WindowError",
    "FrameError",
    "RollbackError",
    "ConfirmedError",
]


class WindowError(ValueError):
    """非法窗口大小或最大回滚帧数配置。"""


class FrameError(ValueError):
    """非法帧号（非整数、负数、帧号跳跃或已被淘汰）。"""


class RollbackError(ValueError):
    """非法回滚请求（目标越界、快照环未覆盖或超过最大回滚距离）。"""


class ConfirmedError(RollbackError):
    """回滚或写入与已确认帧冲突。"""


_ATOMIC_TYPES = {int, float, bool, str, bytes, complex, type(None)}


def _clone(obj):
    """深拷贝快照状态。

    常见不可变标量直接返回；dict/list/tuple/set/frozenset 走快速路径递归，
    其余类型回退到 :func:`copy.deepcopy`。相比无条件 ``deepcopy``，该实现
    在 10 万帧量级上快一个数量级，同时保持完全隔离。
    """
    kind = type(obj)
    if kind in _ATOMIC_TYPES:
        return obj
    if kind is dict:
        return {key: _clone(value) for key, value in obj.items()}
    if kind is list:
        return [_clone(value) for value in obj]
    if kind is tuple:
        return tuple(_clone(value) for value in obj)
    if kind is set:
        return {_clone(value) for value in obj}
    if kind is frozenset:
        return frozenset(_clone(value) for value in obj)
    return copy.deepcopy(obj)


def _is_frame(value):
    """帧号必须是真正的非负整数（显式拒绝 bool）。"""
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= 0
    )


class RollbackNet:
    """环形状态快照缓存与回滚 / 预测确认状态机。"""

    def __init__(self, window, max_rollback=None):
        if (
            isinstance(window, bool)
            or not isinstance(window, int)
            or window <= 0
        ):
            raise WindowError(f"窗口大小必须是正整数，收到 {window!r}")
        if max_rollback is None:
            max_rollback = window - 1
        elif (
            isinstance(max_rollback, bool)
            or not isinstance(max_rollback, int)
            or max_rollback < 0
        ):
            raise WindowError(f"最大回滚帧数必须是非负整数，收到 {max_rollback!r}")
        if max_rollback > window - 1:
            raise WindowError(
                f"最大回滚帧数 {max_rollback} 超出快照环可覆盖范围 "
                f"{window - 1}（快照环必须覆盖最大回滚帧数）"
            )

        self._window = window
        self._max_rollback = max_rollback
        # 帧号 -> [状态快照, 是否已确认]
        self._frames = {0: [{}, False]}
        # 有序帧号环；始终非空（第 0 帧根快照）
        self._ring = deque((0,))

    # ------------------------------------------------------------------ 查询
    def window(self):
        """快照环容量 N（可缓存的最大帧数）。"""
        return self._window

    def max_rollback(self):
        """允许的最大回滚帧数（默认为 window - 1）。"""
        return self._max_rollback

    def oldest(self):
        """环中仍可回滚的最旧帧号。"""
        return self._ring[0]

    def newest(self):
        """环中最新帧号（即当前模拟帧）。"""
        return self._ring[-1]

    def current(self):
        """当前模拟帧号（等同 :meth:`newest`）。"""
        return self._ring[-1]

    def size(self):
        """当前环中保存的快照数量（不超过 window）。"""
        return len(self._frames)

    def frames(self):
        """当前环中保存的帧号列表（升序）。"""
        return list(self._ring)

    def is_confirmed(self, frame):
        """该帧是否已被确认；帧不在环中时返回 ``False``。"""
        self._require_frame(frame)
        entry = self._frames.get(frame)
        return bool(entry is not None and entry[1])

    def snapshot(self, frame):
        """返回指定帧快照的深拷贝；帧不在环中时报错。"""
        self._require_frame(frame)
        entry = self._frames.get(frame)
        if entry is None:
            raise FrameError(f"第 {frame} 帧不在快照环中")
        return _clone(entry[0])

    # ------------------------------------------------------------------ 写入
    def save(self, frame, state):
        """保存某帧的状态快照，返回 ``True``。

        允许覆盖环中已有且未确认的帧；新帧必须紧接在最新帧之后（不允许
        跳跃），且不能早于最旧帧（该帧已被淘汰）。
        """
        self._require_frame(frame)
        oldest = self._ring[0]
        newest = self._ring[-1]

        if frame < oldest:
            raise FrameError(
                f"第 {frame} 帧已被环形缓冲淘汰，当前保留区间为 "
                f"[{oldest}, {newest}]"
            )
        if frame > newest + 1:
            raise FrameError(
                f"帧号跳跃：当前最新帧为 {newest}，只能保存第 {newest + 1} 帧，"
                f"收到 {frame}"
            )

        entry = self._frames.get(frame)
        if entry is not None:
            if entry[1]:
                raise ConfirmedError(f"第 {frame} 帧已确认，禁止覆盖其快照")
            entry[0] = _clone(state)
            return True

        # frame == newest + 1，追加新帧
        self._frames[frame] = [_clone(state), False]
        self._ring.append(frame)
        if len(self._ring) > self._window:
            evicted = self._ring.popleft()
            del self._frames[evicted]
        return True

    def confirm(self, frame):
        """确认直到某帧为止的预测帧，返回是否新标记了帧。

        确认第 ``frame`` 帧意味着该帧及其之前仍保留在环中的帧都来自
        已确认输入：它们被标记为已确认，之后既不能再被回滚，也不能被覆盖。
        已确认帧仍可随环形缓冲溢出被淘汰。
        """
        self._require_frame(frame)
        if frame not in self._frames:
            raise FrameError(f"第 {frame} 帧不在快照环中，无法确认")
        changed = False
        for stored_frame, entry in self._frames.items():
            if stored_frame <= frame and not entry[1]:
                entry[1] = True
                changed = True
        return changed

    # ------------------------------------------------------------------ 回滚
    def rollback(self, frame):
        """回滚到指定帧，返回该帧状态的深拷贝。

        回滚会截断目标帧之后的所有快照；目标帧必须仍被快照环覆盖、距离
        不超过 ``max_rollback``，且不得与任何已确认帧冲突（目标本身已确认，
        或目标之后存在已确认帧，都会拒绝回滚）。
        """
        self._require_frame(frame)
        oldest = self._ring[0]
        newest = self._ring[-1]

        if frame > newest:
            raise RollbackError(
                f"回滚目标 {frame} 晚于当前最新帧 {newest}"
            )
        if frame < oldest:
            raise RollbackError(
                f"快照环未覆盖第 {frame} 帧：仅保留 [{oldest}, {newest}]，"
                f"窗口 {self._window} 不足以覆盖该回滚距离"
            )
        entry = self._frames.get(frame)
        if entry is None:
            raise RollbackError(
                f"快照环未覆盖第 {frame} 帧：仅保留 [{oldest}, {newest}]"
            )
        distance = newest - frame
        if distance > self._max_rollback:
            raise RollbackError(
                f"回滚距离 {distance} 帧超过最大回滚帧数 {self._max_rollback}"
            )
        if entry[1]:
            raise ConfirmedError(f"第 {frame} 帧已确认，不得回滚到已确认帧")
        for later in range(frame + 1, newest + 1):
            later_entry = self._frames.get(later)
            if later_entry is not None and later_entry[1]:
                raise ConfirmedError(
                    f"回滚到第 {frame} 帧将丢弃已确认的第 {later} 帧"
                )

        while self._ring[-1] > frame:
            truncated = self._ring.pop()
            del self._frames[truncated]
        return _clone(entry[0])

    def replay(self, frame, until, step):
        """回滚到 ``frame``，再用 ``step(frame, state) -> state`` 重放到 ``until``。

        返回 ``until`` 帧状态的深拷贝。``step`` 必须是确定性的纯函数；
        这正是"回滚后重放与直接模拟逐字段一致"所依赖的约定。
        """
        self._require_frame(until)
        if until < frame:
            raise FrameError(f"重放终点 {until} 早于起点 {frame}")
        state = self.rollback(frame)
        for current_frame in range(frame + 1, until + 1):
            state = step(current_frame, state)
            self.save(current_frame, state)
        return _clone(state)

    # ------------------------------------------------------------------ 内部
    def _require_frame(self, frame):
        if not _is_frame(frame):
            raise FrameError(
                f"帧号必须是非负整数，收到 {frame!r}"
            )
