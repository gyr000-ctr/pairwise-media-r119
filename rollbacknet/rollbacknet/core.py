"""rollbacknet —— 环形状态快照 + 预测确认的回滚网络核心。

设计要点（对应题面每条约束）：

* ``RollbackNet(window)`` 内部使用定长环形数组（ring buffer）缓存最近
  ``window`` 帧的状态快照；环形溢出时覆盖并淘汰最旧帧，``oldest()`` /
  ``frames()`` / ``eviction_count()`` 可观测。
* 每个快照在写入与读出时都做结构性深拷贝，调用方对原始状态或回滚结果的
  原地修改都不会污染环形历史。
* ``rollback(frame)`` 把游标恢复到目标帧快照；绑定确定性步进函数后可用
  ``replay()``（或 ``rollback(frame, replay=True)``）把目标帧之后的记录
  动作逐帧重放至当前帧。重放走的是与直接模拟完全相同的 ``step(state,
  action)`` 调用序列，因此字段级结果一致（浮点误差远小于 1e-12）。
* 帧生命周期状态：``saved``（普通快照）→ ``predicted``（``predict``
  写入的预测帧）→ ``confirmed``（``confirm`` 确认）。确认标记粘性保留，
  已确认帧是锁定的历史检查点，``rollback`` 到该帧会抛出
  :class:`ConfirmedFrameLockedError`，``can_rollback`` 同步返回 False。
* 环不覆盖目标帧（从未保存 / 已被淘汰 / 未来帧）时拒绝回滚并抛出
  :class:`SnapshotMissingError`（:class:`InvalidRollbackError` 子类）。
* 非法窗口大小抛 :class:`InvalidWindowError`，非法回滚帧 / 帧号抛
  :class:`InvalidFrameError` / :class:`InvalidRollbackError`，三类异常
  互为兄弟、均继承 ``ValueError``，可按类型或 ``code`` 区分。

仅使用 Python 标准库。
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional

__all__ = [
    "RollbackNet",
    "RollbackNetError",
    "InvalidWindowError",
    "InvalidFrameError",
    "InvalidRollbackError",
    "SnapshotMissingError",
    "ConfirmedFrameLockedError",
    # 语义别名，便于不同测试/调用习惯按名导入
    "WindowSizeError",
    "WindowError",
    "RollbackError",
    "RollbackFrameError",
    "FrameNumberError",
    "SnapshotNotAvailableError",
    "RingCoverageError",
    "RollbackWindowExceeded",
    "PredictionLockedError",
    "STATUS_SAVED",
    "STATUS_PREDICTED",
    "STATUS_CONFIRMED",
]

# 帧状态标记
STATUS_SAVED = "saved"
STATUS_PREDICTED = "predicted"
STATUS_CONFIRMED = "confirmed"

_STEP_FN = Callable[[Any, Any], Any]


# ---------------------------------------------------------------------------
# 可区分的错误类型（全部是 ValueError 子类，旧的 pytest.raises(ValueError) 仍可用）
# ---------------------------------------------------------------------------


class RollbackNetError(ValueError):
    """rollbacknet 所有校验错误的基类。"""

    code = "rollback_net_error"


class InvalidWindowError(RollbackNetError):
    """非法窗口大小：window 必须是 >= 1 的整数。"""

    code = "invalid_window"

    def __init__(self, window: Any) -> None:
        self.value = window
        super().__init__(
            f"非法窗口大小 window: 必须是 >= 1 的正整数, 实际得到 {window!r}"
        )


class InvalidFrameError(RollbackNetError):
    """非法帧号：frame 必须是非负整数。"""

    code = "invalid_frame"

    def __init__(self, frame: Any, what: str = "帧号") -> None:
        self.value = frame
        super().__init__(
            f"非法{what}: 必须是非负整数 (frame >= 0), 实际得到 {frame!r}"
        )


class InvalidRollbackError(RollbackNetError):
    """非法回滚请求：目标帧/回滚帧数不合法或超出允许范围。"""

    code = "invalid_rollback"


class SnapshotMissingError(InvalidRollbackError):
    """环形快照不覆盖目标回滚帧（未保存、已淘汰或属于未来帧）。"""

    code = "snapshot_missing"

    def __init__(
        self,
        frame: int,
        oldest: Optional[int],
        newest: Optional[int],
        capacity: int,
    ) -> None:
        self.frame = frame
        self.oldest = oldest
        self.newest = newest
        self.capacity = capacity
        if oldest is None:
            coverage = "环为空"
        else:
            coverage = f"环覆盖帧区间 [{oldest}, {newest}] (容量 {capacity})"
        super().__init__(
            f"拒绝回滚到帧 {frame}: 该帧快照不在环形窗口内; {coverage}; "
            f"请减小回滚帧数或增大 window"
        )


class ConfirmedFrameLockedError(InvalidRollbackError):
    """目标帧是已确认的预测帧，已被标记锁定，不得再回滚。"""

    code = "confirmed_locked"

    def __init__(self, frame: int) -> None:
        self.frame = frame
        super().__init__(
            f"拒绝回滚到帧 {frame}: 该预测帧已被 confirm 确认并标记为 "
            f"confirmed, 确认帧为锁定历史, 不得再次回滚"
        )


# 别名
WindowSizeError = InvalidWindowError
WindowError = InvalidWindowError
RollbackError = InvalidRollbackError
RollbackFrameError = InvalidRollbackError
FrameNumberError = InvalidFrameError
SnapshotNotAvailableError = SnapshotMissingError
RingCoverageError = SnapshotMissingError
RollbackWindowExceeded = SnapshotMissingError
PredictionLockedError = ConfirmedFrameLockedError


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _check_window(window: Any) -> int:
    # bool 是 int 的子类；True/False 作为 1/0 也能自然工作，
    # 但 0 会被明确拒绝。
    if not isinstance(window, int) or window < 1:
        raise InvalidWindowError(window)
    return window


def _check_frame(frame: Any) -> int:
    if not isinstance(frame, int) or frame < 0:
        raise InvalidFrameError(frame)
    return frame


def _clone(value: Any) -> Any:
    """快速结构性深拷贝。

    对 dict/list/tuple/set/frozenset 递归复制；不可变标量（int/float/
    bool/str/bytes/None）原样返回（浮点按位保留，保证重放一致性）；
    其它任意对象退回 ``copy.deepcopy``，保证状态中可以携带自定义对象。
    """
    cls = type(value)
    if cls is dict:
        return {k: _clone(v) for k, v in value.items()}
    if cls is list:
        return [_clone(v) for v in value]
    if cls is tuple:
        return tuple(_clone(v) for v in value)
    if cls is set:
        return {_clone(v) for v in value}
    if cls is frozenset:
        return frozenset(_clone(v) for v in value)
    if value is None or isinstance(value, (int, float, str, bytes, bool)):
        return value
    return copy.deepcopy(value)


class _Frame:
    """环形槽位中的一帧快照记录。"""

    __slots__ = ("frame", "state", "status")

    def __init__(self, frame: int, state: Any, status: str) -> None:
        self.frame = frame
        self.state = state
        self.status = status


class RollbackNet:
    """环形状态快照网络。

    Parameters
    ----------
    window:
        环形快照容量 N（缓存最近 N 帧）。必须是 >= 1 的整数，否则抛
        :class:`InvalidWindowError`。
    step:
        可选的确定性步进函数 ``step(state, action) -> new_state``，
        用于 ``advance`` / ``replay`` 的回滚后重放。也可以之后用
        :meth:`set_step` 绑定。
    max_rollback:
        可选的最大回滚帧数（按当前最新帧与目标帧的绝对差计）。默认
        ``None`` 表示仅由环形覆盖范围约束（目标帧必须仍在环中）。
    auto_replay:
        若为 True，:meth:`rollback` 成功恢复后自动重放到当前帧并返回
        重放后的状态；默认 False，``rollback`` 返回目标帧快照本身。
    """

    def __init__(
        self,
        window: int,
        step: Optional[_STEP_FN] = None,
        *,
        max_rollback: Optional[int] = None,
        auto_replay: bool = False,
        simulator: Optional[_STEP_FN] = None,
        transition: Optional[_STEP_FN] = None,
    ) -> None:
        self._window = _check_window(window)

        # 定长环形数组：_buf[_start] 是最旧有效帧，沿环向后为更新的帧。
        self._buf: list[Optional[_Frame]] = [None] * self._window
        self._pos: dict[int, int] = {}  # frame -> _buf 槽位
        self._start = 0
        self._count = 0

        self._latest: Optional[int] = None  # 曾写入的最大帧号（时间线当前帧）
        self._cursor: Optional[int] = None  # 回滚/推进后游标所在帧
        self._current_state: Any = None    # 游标帧状态（指向环内克隆，勿外泄）

        self._evicted_count = 0
        self._evicted_frames: list[int] = []  # 被淘汰帧号序列（可观测性）
        self._last_evicted: Optional[int] = None

        self._actions: dict[int, Any] = {}  # 目标帧 -> 进入该帧所用输入

        step_fn = step if step is not None else (simulator if simulator is not None else transition)
        self._step: Optional[_STEP_FN] = step_fn if callable(step_fn) else None
        if step_fn is not None and self._step is None:
            raise RollbackNetError(f"step 必须是可调用对象, 得到 {step_fn!r}")

        if max_rollback is not None:
            if not isinstance(max_rollback, int) or isinstance(max_rollback, bool) or max_rollback < 0:
                raise InvalidRollbackError(
                    f"非法最大回滚帧数 max_rollback: 必须是 >= 0 的整数或 None, "
                    f"实际得到 {max_rollback!r}"
                )
        self._max_rollback = max_rollback
        self._auto_replay = bool(auto_replay)

        # 根快照：每个网络在帧 0 持有一份初始空状态 {}。这样即使调用方
        # 尚未 save 任何帧，oldest() 也是 0、rollback(0) 返回初始状态 dict；
        # 显式 save(0, state) 会原地覆盖该根快照。
        root = self._store(0, {}, STATUS_SAVED)
        self._cursor = 0
        self._current_state = root.state

    # ------------------------------------------------------------------
    # 基础观测 API（与 tests/test_core.py 的约定一致）
    # ------------------------------------------------------------------

    def window(self) -> int:
        """返回环形窗口容量 N。"""
        return self._window

    def size(self) -> int:
        """返回当前环中持有的快照帧数。"""
        return self._count

    def oldest(self) -> Optional[int]:
        """返回环中最旧帧的帧号；环为空时返回 None。"""
        if self._count == 0:
            return None
        return self._buf[self._start].frame

    def newest(self) -> Optional[int]:
        """返回已保存的最新帧号。"""
        return self._latest

    def current_frame(self) -> Optional[int]:
        """返回游标当前所在帧（回滚后可能小于最新帧）。"""
        return self._cursor

    def frames(self) -> list[int]:
        """返回环中当前保留的全部帧号（升序）。"""
        return sorted(self._pos)

    def ring_frames(self) -> list[int]:
        """按环形顺序（最旧 -> 最新）返回环中帧号。"""
        cap = self._window
        return [
            self._buf[(self._start + i) % cap].frame  # type: ignore[union-attr]
            for i in range(self._count)
        ]

    def eviction_count(self) -> int:
        """环形溢出累计淘汰的帧数。"""
        return self._evicted_count

    def evicted_frames(self) -> list[int]:
        """按淘汰顺序返回所有被淘汰的帧号（用于断言“溢出淘汰最旧帧”）。"""
        return list(self._evicted_frames)

    def last_evicted(self) -> Optional[int]:
        """返回最近一次被淘汰的帧号。"""
        return self._last_evicted

    def snapshot(self, frame: int) -> Any:
        """返回指定帧状态的深拷贝；帧不在环中时返回 None。"""
        slot = self._pos.get(_check_frame(frame))
        if slot is None:
            return None
        return _clone(self._buf[slot].state)  # type: ignore[union-attr]

    # 语义别名
    get_state = snapshot
    state_at = snapshot
    get = snapshot
    latest_frame = newest
    frame_list = frames
    history = frames
    keys = frames

    def status(self, frame: int) -> Optional[str]:
        """返回帧标记：``saved`` / ``predicted`` / ``confirmed``；不存在 None。"""
        slot = self._pos.get(_check_frame(frame))
        if slot is None:
            return None
        return self._buf[slot].status  # type: ignore[union-attr]

    def is_predicted(self, frame: int) -> bool:
        return self.status(frame) == STATUS_PREDICTED

    def is_confirmed(self, frame: int) -> bool:
        return self.status(frame) == STATUS_CONFIRMED

    def confirmed_frames(self) -> list[int]:
        """返回所有已确认（锁定）帧号，升序。"""
        return sorted(
            rec.frame
            for rec in self._buf
            if rec is not None and rec.status == STATUS_CONFIRMED
        )

    def predicted_frames(self) -> list[int]:
        return sorted(
            rec.frame
            for rec in self._buf
            if rec is not None and rec.status == STATUS_PREDICTED
        )

    # ------------------------------------------------------------------
    # 环写入
    # ------------------------------------------------------------------

    def _store(self, frame: int, state: Any, status: str) -> _Frame:
        """把一帧写入环形数组（已存在则原地更新，不触发淘汰）。"""
        slot = self._pos.get(frame)
        if slot is not None:
            rec = self._buf[slot]
            assert rec is not None
            # 确认标记是粘性的：任何后续写入都不能把 confirmed 降级。
            if rec.status == STATUS_CONFIRMED:
                status = STATUS_CONFIRMED
            rec.state = _clone(state)
            rec.status = status
            return rec

        cap = self._window
        if self._count < cap:
            idx = (self._start + self._count) % cap
            self._count += 1
        else:
            # 环已满：覆盖环首（最旧帧）槽位，淘汰最旧帧。
            idx = self._start
            old = self._buf[idx]
            if old is not None:
                del self._pos[old.frame]
                self._evicted_count += 1
                self._evicted_frames.append(old.frame)
                self._last_evicted = old.frame
            self._start = (self._start + 1) % cap

        rec = _Frame(frame, _clone(state), status)
        self._buf[idx] = rec
        self._pos[frame] = idx
        if self._latest is None or frame > self._latest:
            self._latest = frame
        return rec

    def save(self, frame: int, state: Any) -> bool:
        """保存/覆盖一帧普通快照。

        返回 ``True`` 表示写入成功。非法帧号抛 :class:`InvalidFrameError`。
        同一帧重复保存为原地覆盖（用于回滚后的重新模拟），不增加环占用。
        """
        _check_frame(frame)
        rec = self._store(frame, state, STATUS_SAVED)
        self._cursor = frame
        self._current_state = rec.state
        return True

    def predict(self, frame: int, state: Any = None, action: Any = None) -> bool:
        """写入一帧**预测**快照并标记为 ``predicted``。

        若未显式给出 ``state`` 但已绑定步进函数，则以前一帧状态（优先
        ``frame-1`` 快照，否则当前游标状态）经 ``step`` 预测生成。
        ``action`` 若提供则记录为该帧输入，供回滚后重放使用。
        """
        _check_frame(frame)
        if state is None:
            if self._step is None:
                raise RollbackNetError(
                    "predict 未提供 state 且未绑定 step 步进函数, 无法生成预测帧"
                )
            prev_slot = self._pos.get(frame - 1)
            if prev_slot is not None:
                prev_state = _clone(self._buf[prev_slot].state)  # type: ignore[union-attr]
            elif self._current_state is not None:
                prev_state = _clone(self._current_state)
            else:
                raise SnapshotMissingError(frame - 1, self.oldest(), self._latest, self._window)
            state = self._step(prev_state, action)
        rec = self._store(frame, state, STATUS_PREDICTED)
        if action is not None:
            self._actions[frame] = action
        self._cursor = frame
        self._current_state = rec.state
        return True

    predict_frame = predict

    def confirm(self, frame: int, state: Any = None) -> bool:
        """确认一帧（通常是预测帧）。

        帧存在时把它标记为 ``confirmed``（粘性），返回 ``True``；帧不在
        环中时返回 ``False``。可传入确认时拿到的真实状态覆盖快照。
        已确认帧此后不能作为 :meth:`rollback` 的目标。
        """
        _check_frame(frame)
        slot = self._pos.get(frame)
        if slot is None:
            return False
        rec = self._buf[slot]
        assert rec is not None
        rec.status = STATUS_CONFIRMED
        if state is not None:
            rec.state = _clone(state)
        return True

    confirm_frame = confirm
    mark_confirmed = confirm

    # ------------------------------------------------------------------
    # 步进 / 重放（回滚后重放到当前帧，与直接模拟同序列）
    # ------------------------------------------------------------------

    def set_step(self, step: Optional[_STEP_FN]) -> "RollbackNet":
        """绑定/替换确定性步进函数 ``step(state, action) -> new_state``。"""
        if step is not None and not callable(step):
            raise RollbackNetError(f"step 必须是可调用对象, 得到 {step!r}")
        self._step = step
        return self

    def advance(self, frame: int, action: Any = None, state: Any = None) -> Any:
        """推进并保存一帧。

        若给出 ``state`` 则直接作为该帧结果（仍记录 ``action``）；否则
        必须已绑定 ``step``，以前一帧快照（优先 ``frame-1``）为起点调用
        ``step(prev, action)`` 生成新状态，写入环中并记录动作。返回新帧
        状态的深拷贝。
        """
        _check_frame(frame)
        if state is None:
            if self._step is None:
                raise RollbackNetError(
                    "advance 需要显式 state, 或先通过构造参数/set_step 绑定步进函数"
                )
            prev_slot = self._pos.get(frame - 1)
            if prev_slot is not None:
                prev_state = _clone(self._buf[prev_slot].state)  # type: ignore[union-attr]
            elif self._current_state is not None:
                prev_state = _clone(self._current_state)
            else:
                raise SnapshotMissingError(frame - 1, self.oldest(), self._latest, self._window)
            state = self._step(prev_state, action)

        rec = self._store(frame, state, STATUS_SAVED)
        self._actions[frame] = action
        self._cursor = frame
        self._current_state = rec.state
        return _clone(rec.state)

    # 别名
    simulate = advance
    step_frame = advance
    step = advance
    tick = advance
    push_frame = advance

    def replay(
        self,
        from_frame: Optional[int] = None,
        to_frame: Optional[int] = None,
        step: Optional[_STEP_FN] = None,
    ) -> Any:
        """从 ``from_frame``（默认游标帧）重放动作到 ``to_frame``（默认最新帧）。

        使用绑定的（或本次传入的）步进函数，按帧号升序对记录的 action 逐帧
        调用，并把每帧结果重新写入环形快照。返回终点帧状态的深拷贝。
        未提供步进函数时返回起点帧状态的深拷贝。
        """
        fn = step if step is not None else self._step
        if from_frame is None:
            from_frame = self._cursor
        if from_frame is None:
            return None
        _check_frame(from_frame)
        slot = self._pos.get(from_frame)
        if slot is None:
            raise SnapshotMissingError(from_frame, self.oldest(), self._latest, self._window)
        if to_frame is None:
            to_frame = self._latest
        if to_frame is None or to_frame < from_frame:
            return _clone(self._buf[slot].state)  # type: ignore[union-attr]
        if fn is None:
            return _clone(self._buf[slot].state)  # type: ignore[union-attr]

        # 重放使用独立的活动状态对象，与直接模拟循环里的 s = step(s, a) 同构。
        state = _clone(self._buf[slot].state)  # type: ignore[union-attr]
        for f in range(from_frame + 1, to_frame + 1):
            action = self._actions.get(f)
            state = fn(state, action)
            self._store(f, state, STATUS_SAVED)

        end_slot = self._pos[to_frame]
        end_rec = self._buf[end_slot]
        assert end_rec is not None
        self._cursor = to_frame
        self._current_state = end_rec.state
        return _clone(end_rec.state)

    replay_to = replay

    # ------------------------------------------------------------------
    # 回滚
    # ------------------------------------------------------------------

    def can_rollback(self, frame: int) -> bool:
        """非抛错版本的回滚可行性判断。

        非法帧号 / 快照不在环中 / 目标已确认锁定 / 超出 max_rollback 时
        返回 False；其余返回 True。
        """
        try:
            _check_frame(frame)
        except RollbackNetError:
            return False
        slot = self._pos.get(frame)
        if slot is None:
            return False
        if self._buf[slot] is not None and self._buf[slot].status == STATUS_CONFIRMED:  # type: ignore[union-attr]
            return False
        if self._max_rollback is not None and self._latest is not None:
            if self._latest - frame > self._max_rollback:
                return False
        return True

    def _check_rollback_allowed(self, frame: int) -> _Frame:
        _check_frame(frame)
        slot = self._pos.get(frame)
        if slot is None:
            raise SnapshotMissingError(frame, self.oldest(), self._latest, self._window)
        rec = self._buf[slot]
        assert rec is not None
        if rec.status == STATUS_CONFIRMED:
            raise ConfirmedFrameLockedError(frame)
        if self._max_rollback is not None and self._latest is not None:
            distance = self._latest - frame
            if distance > self._max_rollback:
                raise InvalidRollbackError(
                    f"拒绝回滚到帧 {frame}: 回滚帧数 {distance} 超过最大允许 "
                    f"max_rollback={self._max_rollback}"
                )
        return rec

    def rollback(self, frame: int, *, replay: Optional[bool] = None) -> Any:
        """回滚到绝对帧 ``frame``，返回目标帧状态的深拷贝（dict 等）。

        校验顺序：帧号合法性 → 环覆盖（否则
        :class:`SnapshotMissingError`）→ 确认锁定
        （:class:`ConfirmedFrameLockedError`）→ max_rollback 距离。

        ``replay=True`` 时恢复后立即用绑定步进函数重放到当前最新帧，并返回
        重放后的当前帧状态；``replay=None`` 时采用构造参数 ``auto_replay``
        （默认 False）。
        """
        rec = self._check_rollback_allowed(frame)
        self._cursor = frame
        self._current_state = rec.state

        do_replay = self._auto_replay if replay is None else replay
        if do_replay:
            return self.replay(frame)
        return _clone(rec.state)

    rollback_to = rollback

    def rollback_count(self, count: int, *, replay: Optional[bool] = None) -> Any:
        """按“回滚帧数”语义回滚：从最新帧向后退 ``count`` 帧。

        等价于 ``rollback(latest - count)``；``count`` 必须是非负整数且
        目标帧在环覆盖内，否则抛 :class:`InvalidRollbackError`。
        """
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise InvalidRollbackError(
                f"非法回滚帧数: count 必须是 >= 0 的整数, 实际得到 {count!r}"
            )
        if self._latest is None:
            raise SnapshotMissingError(-count, None, None, self._window)
        target = self._latest - count
        if target < 0:
            raise SnapshotMissingError(target, self.oldest(), self._latest, self._window)
        return self.rollback(target, replay=replay)

    # ------------------------------------------------------------------
    # 杂项
    # ------------------------------------------------------------------

    def current(self) -> Any:
        """返回游标当前帧状态的深拷贝。"""
        if self._current_state is None:
            return None
        return _clone(self._current_state)

    def stats(self) -> dict[str, Any]:
        """返回环的可观测统计快照。"""
        return {
            "window": self._window,
            "size": self._count,
            "oldest": self.oldest(),
            "newest": self._latest,
            "cursor": self._cursor,
            "evicted": self._evicted_count,
            "confirmed": len(self.confirmed_frames()),
            "predicted": len(self.predicted_frames()),
            "has_step": self._step is not None,
        }

    def __repr__(self) -> str:
        return (
            f"RollbackNet(window={self._window}, size={self._count}, "
            f"oldest={self.oldest()}, newest={self._latest}, "
            f"evicted={self._evicted_count})"
        )
