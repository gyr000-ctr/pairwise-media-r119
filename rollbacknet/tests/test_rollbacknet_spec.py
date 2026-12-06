"""rollbacknet 规格测试：逐条覆盖题面约束。"""

import math
import time

import pytest

import rollbacknet
from rollbacknet.core import (
    ConfirmedError,
    FrameError,
    RollbackError,
    RollbackNet,
    WindowError,
)

# ---------------------------------------------------------------- 基础契约


def test_fresh_instance_seeded_with_frame_zero():
    net = RollbackNet(8)
    assert net.window() == 8
    assert net.oldest() == 0
    assert net.newest() == 0
    assert net.current() == 0
    assert net.size() == 1
    assert net.frames() == [0]
    assert net.rollback(0) == {}
    assert net.snapshot(0) == {}


def test_save_returns_true_and_accepts_overwrite():
    net = RollbackNet(4)
    assert net.save(0, {"x": 1}) is True
    assert net.save(0, {"x": 2}) is True
    assert net.rollback(0) == {"x": 2}


def test_window_must_be_positive_int():
    for bad in (0, -1, -8):
        with pytest.raises(WindowError):
            RollbackNet(bad)
    for bad in (1.5, "8", None, True, False):
        with pytest.raises(WindowError):
            RollbackNet(bad)


# ------------------------------------------------- 环形快照缓存最近 N 帧


def test_ring_keeps_only_latest_window_frames():
    net = RollbackNet(5)
    for frame in range(1, 13):
        net.save(frame, {"n": frame})
    assert net.window() == 5
    assert net.size() == 5
    assert net.frames() == [8, 9, 10, 11, 12]
    assert net.oldest() == 8
    assert net.newest() == 12
    # 每个仍在环中的帧都可以回滚
    for frame in net.frames():
        assert net.snapshot(frame) == {"n": frame if frame else {}}


def test_ring_overflow_evicts_oldest_frame():
    net = RollbackNet(3)
    net.save(1, {"n": 1})
    net.save(2, {"n": 2})
    net.save(3, {"n": 3})
    assert net.frames() == [1, 2, 3]
    assert net.oldest() == 1

    net.save(4, {"n": 4})
    assert net.frames() == [2, 3, 4]  # 第 1 帧被淘汰
    assert net.oldest() == 2

    net.save(5, {"n": 5})
    assert net.frames() == [3, 4, 5]
    assert net.oldest() == 3

    # 已淘汰帧不可再访问 / 写入
    with pytest.raises(FrameError):
        net.snapshot(2)
    with pytest.raises(FrameError):
        net.save(1, {"n": 99})


def test_ring_capacity_never_exceeds_window():
    net = RollbackNet(2)
    net.save(1, 1)
    assert net.size() == 2
    net.save(2, 2)
    assert net.size() == 2
    net.save(3, 3)
    assert net.size() == 2
    assert net.frames() == [2, 3]


# --------------------------------------- 回滚后重放与直接模拟逐字段一致


def _sim_step(frame, state):
    """确定性模拟步骤：含浮点、嵌套 dict/list/tuple。"""
    players = [
        {
            "id": player["id"],
            "x": player["x"] + 0.1 * frame + math.sin(frame + player["id"]) / 7,
            "y": player["y"] + 0.05 * (player["id"] + 1),
            "hist": player["hist"] + [frame],
        }
        for player in state["players"]
    ]
    return {
        "frame": frame,
        "players": players,
        "meta": (state["meta"][0] + 1, {"tag": f"f{frame}", "v": frame * 0.01}),
        "flags": {frame % 3},
    }


def _direct_simulation(steps):
    state = {
        "frame": 0,
        "players": [
            {"id": 0, "x": 0.0, "y": 0.0, "hist": []},
            {"id": 1, "x": 10.0, "y": 0.0, "hist": []},
        ],
        "meta": (0, {"tag": "f0", "v": 0.0}),
        "flags": {0},
    }
    history = [state]
    for frame in range(1, steps + 1):
        state = _sim_step(frame, state)
        history.append(state)
    return history


def _max_field_diff(a, b):
    """逐字段比较，返回最大绝对误差；结构不一致则报错。"""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), (set(a), set(b))
        return max((_max_field_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        return max((_max_field_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        assert a == b
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b))
    assert a == b, (a, b)
    return 0.0


def test_replay_after_rollback_matches_direct_simulation():
    net = RollbackNet(16)
    direct = _direct_simulation(40)
    net.save(0, direct[0])
    for frame in range(1, 21):
        net.save(frame, direct[frame])

    state = net.rollback(6)
    assert _max_field_diff(state, direct[6]) <= 1e-12
    for frame in range(7, 41):
        state = _sim_step(frame, state)
        net.save(frame, state)

    replayed = net.snapshot(40)
    assert _max_field_diff(replayed, direct[40]) <= 1e-12

    # 回滚后环中的每一帧都与直接模拟一致
    for frame in net.frames():
        if frame < 41:
            assert _max_field_diff(net.snapshot(frame), direct[frame]) <= 1e-12


def test_replay_helper_matches_direct_simulation():
    net = RollbackNet(16)
    direct = _direct_simulation(30)
    net.save(0, direct[0])
    for frame in range(1, 11):
        net.save(frame, direct[frame])

    result = net.replay(3, 30, _sim_step)
    assert _max_field_diff(result, direct[30]) <= 1e-12
    for frame in net.frames():
        assert _max_field_diff(net.snapshot(frame), direct[frame]) <= 1e-12


def test_replay_uses_caller_state_not_internal_snapshot():
    net = RollbackNet(8)
    net.save(0, {"v": [0]})
    for frame in range(1, 6):
        net.save(frame, {"v": [frame]})

    state = net.rollback(2)
    state["v"][0] = 999  # 调用方随意修改回滚结果
    assert net.snapshot(2) == {"v": [2]}
    # 从调用方状态重放仍然正确
    net.save(3, state)
    assert net.rollback(3) == {"v": [999]}


# --------------------------------- 快照环必须覆盖最大回滚帧数（不足即报错）


def test_default_max_rollback_is_window_minus_one():
    assert RollbackNet(8).max_rollback() == 7
    assert RollbackNet(1).max_rollback() == 0


def test_max_rollback_must_fit_in_window():
    with pytest.raises(WindowError):
        RollbackNet(5, max_rollback=5)  # 覆盖不了 5 帧距离
    with pytest.raises(WindowError):
        RollbackNet(3, max_rollback=100)
    for bad in (-1, 1.5, "3", True):
        with pytest.raises(WindowError):
            RollbackNet(8, max_rollback=bad)
    assert RollbackNet(5, max_rollback=4).max_rollback() == 4
    assert RollbackNet(5, max_rollback=0).max_rollback() == 0


def test_rollback_boundary_covered_by_ring():
    net = RollbackNet(5, max_rollback=4)
    net.save(0, {"n": 0})
    for frame in range(1, 10):
        net.save(frame, {"n": frame})  # 环最终为 [5..9]

    # 距离恰为 max_rollback=4 且被环覆盖：成功
    assert net.rollback(5) == {"n": 5}
    assert net.oldest() == 5 and net.newest() == 5

    # 重新铺满回 [5..9]
    for frame in range(6, 10):
        net.save(frame, {"n": frame})
    assert net.frames() == [5, 6, 7, 8, 9]

    # 第 4 帧已被环形缓冲淘汰：报"未覆盖"
    with pytest.raises(RollbackError) as info:
        net.rollback(4)
    assert "覆盖" in str(info.value)

    # 刚好被覆盖的第 5 帧：距离 4，仍在允许范围内
    assert net.rollback(5) == {"n": 5}


def test_window_too_small_for_rollback_distance_is_rejected():
    # 窗口 3 只能缓存 3 帧，回滚距离上限为 2；尝试回滚到更早的帧必须拒绝
    net = RollbackNet(3)
    net.save(0, {"n": 0})
    for frame in range(1, 9):
        net.save(frame, {"n": frame})  # 环为 [6, 7, 8]
    with pytest.raises(RollbackError):
        net.rollback(5)  # 距离 3 超出窗口覆盖范围
    assert net.rollback(6) == {"n": 6}  # 距离 2 恰好覆盖

def test_rollback_rejects_excess_distance_even_if_present():
    net = RollbackNet(5, max_rollback=2)
    net.save(0, {"n": 0})
    for frame in range(1, 6):
        net.save(frame, {"n": frame})
    assert net.snapshot(4) == {"n": 4}  # 帧存在
    with pytest.raises(RollbackError) as info:
        net.rollback(2)  # 距离 3 > max_rollback 2
    assert "最大回滚帧数" in str(info.value)
    assert net.rollback(3) == {"n": 3}  # 距离 2 允许


def test_rollback_rejects_uncovered_frame():
    net = RollbackNet(3)
    net.save(0, {"n": 0})
    for frame in range(1, 8):
        net.save(frame, {"n": frame})  # 环为 [5, 6, 7]
    with pytest.raises(RollbackError) as info:
        net.rollback(4)
    assert "覆盖" in str(info.value)
    assert net.rollback(5) == {"n": 5}


# ------------------------------------------- 预测帧确认后标记且不得回滚


def test_confirm_marks_frames_and_blocks_rollback():
    net = RollbackNet(8)
    net.save(0, {"n": 0})
    for frame in range(1, 6):
        net.save(frame, {"n": frame})

    assert net.confirm(3) is True
    for frame in range(0, 4):
        assert net.is_confirmed(frame) is True
    for frame in range(4, 6):
        assert net.is_confirmed(frame) is False
    assert net.confirm(3) is False  # 已标记，无变化

    # 已确认帧不得回滚（目标本身已确认）
    for frame in range(0, 4):
        with pytest.raises(ConfirmedError):
            net.rollback(frame)

    # 不能回滚到会丢弃已确认帧的位置
    with pytest.raises(ConfirmedError):
        net.rollback(3)

    # 未确认区间仍可正常回滚
    assert net.rollback(4) == {"n": 4}
    assert net.frames() == [0, 1, 2, 3, 4]

    # 确认后的目标即使后来位于环中也仍然不可回滚
    net.save(5, {"n": 5})
    with pytest.raises(ConfirmedError):
        net.rollback(2)


def test_confirmed_frame_cannot_be_overwritten():
    net = RollbackNet(4)
    net.save(0, {"n": 0})
    net.save(1, {"n": 1})
    net.save(2, {"n": 2})
    assert net.confirm(1) is True
    with pytest.raises(ConfirmedError):
        net.save(1, {"n": "hacked"})
    assert net.snapshot(1) == {"n": 1}
    assert net.save(0, {"n": "hacked"}) if False else True  # 0 也已确认
    with pytest.raises(ConfirmedError):
        net.save(0, {"n": "hacked"})


def test_confirmed_frames_still_evictable():
    net = RollbackNet(3)
    net.save(0, {"n": 0})
    net.save(1, {"n": 1})
    net.save(2, {"n": 2})
    assert net.confirm(2) is True
    assert all(net.is_confirmed(f) for f in (0, 1, 2))

    net.save(3, {"n": 3})  # 溢出淘汰最旧的已确认帧 0
    assert net.frames() == [1, 2, 3]
    assert net.oldest() == 1
    assert net.is_confirmed(1) and net.is_confirmed(2)


def test_confirm_unknown_frame_rejected():
    net = RollbackNet(4)
    net.save(0, {})
    with pytest.raises(FrameError):
        net.confirm(7)
    with pytest.raises(FrameError):
        net.confirm(-1)


# -------------------------------------------- 非法帧号 / 跳跃 / 类型校验


@pytest.mark.parametrize("bad", [-1, -100, 1.5, "3", None, True, False])
def test_invalid_frame_numbers(bad):
    net = RollbackNet(4)
    with pytest.raises(FrameError):
        net.save(bad, {})
    with pytest.raises(FrameError):
        net.rollback(bad)


def test_frame_jump_rejected():
    net = RollbackNet(8)
    net.save(0, {})
    with pytest.raises(FrameError):
        net.save(5, {})
    with pytest.raises(FrameError):
        net.save(2, {})
    assert net.save(1, {}) is True


# ------------------------------------ 非法回滚 / 窗口错误可区分（均 ValueError）


def test_error_types_are_distinguishable():
    assert issubclass(WindowError, ValueError)
    assert issubclass(FrameError, ValueError)
    assert issubclass(RollbackError, ValueError)
    assert issubclass(ConfirmedError, RollbackError)
    assert not issubclass(WindowError, FrameError)
    assert not issubclass(FrameError, WindowError)
    assert not issubclass(WindowError, RollbackError)
    assert not issubclass(RollbackError, WindowError)

    with pytest.raises(WindowError):
        RollbackNet(0)

    net = RollbackNet(8)
    with pytest.raises(RollbackError):
        net.rollback(99)
    with pytest.raises(FrameError):
        net.rollback(-1)
    with pytest.raises(WindowError):
        RollbackNet(8, max_rollback=9)


def test_rollback_target_beyond_newest_rejected():
    net = RollbackNet(8)
    net.save(0, {})
    net.save(1, {})
    with pytest.raises(RollbackError):
        net.rollback(2)
    assert net.newest() == 1


# -------------------------------------------------- 快照深拷贝隔离


def test_snapshot_and_rollback_are_deep_copies():
    net = RollbackNet(4)
    state = {"players": [{"x": 1.5}], "tags": {"a", "b"}}
    net.save(0, state)
    state["players"][0]["x"] = 2.0
    state["tags"].add("c")
    assert net.snapshot(0) == {"players": [{"x": 1.5}], "tags": {"a", "b"}}

    returned = net.rollback(0)
    returned["players"][0]["x"] = 3.0
    returned["tags"].clear()
    assert net.snapshot(0) == {"players": [{"x": 1.5}], "tags": {"a", "b"}}


def test_snapshot_supports_tuple_set_and_custom_values():
    class Point:
        def __init__(self, x):
            self.x = x

        def __eq__(self, other):
            return isinstance(other, Point) and self.x == other.x

    net = RollbackNet(4)
    compact = (1, 2, [3, {"k": {4, 5}}])
    net.save(0, {"compact": compact, "point": Point(1)})
    compact[2][1]["k"].add(6)
    copy_result = net.rollback(0)
    assert copy_result["compact"] == (1, 2, [3, {"k": {4, 5}}])
    copy_result["point"].x = 99
    assert net.snapshot(0)["point"].x == 1


# -------------------------------------------------- 性能：10 万帧 ≤ 700 ms


def test_100k_frames_under_700ms():
    net = RollbackNet(8)
    state = {"frame": 0, "pos": [0.0, 0.0], "players": {"p": {"hp": 100}}}
    start = time.perf_counter()
    for frame in range(1, 100_001):
        state["frame"] = frame
        state["pos"][0] = frame * 0.1
        net.save(frame, state)
    elapsed = time.perf_counter() - start
    assert elapsed <= 0.700, f"10 万帧保存耗时 {elapsed * 1000:.1f} ms > 700 ms"
    assert net.newest() == 100_000
    assert net.frames() == [99_993, 99_994, 99_995, 99_996, 99_997, 99_998, 99_999, 100_000]
    assert net.rollback(99_993) == {
        "frame": 99_993,
        "pos": [99_993 * 0.1, 0.0],
        "players": {"p": {"hp": 100}},
    }
