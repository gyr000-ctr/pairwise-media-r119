"""rollbacknet 题面约束的逐条约 束测试（仅标准库 + pytest）。

覆盖：
* 环形快照缓存最近 N 帧、溢出淘汰最旧帧；
* 回滚后重放到当前帧与直接模拟逐字段一致（<=1e-12，含浮点/嵌套结构）；
* 环覆盖不足时拒绝回滚并报错（可测类型与错误码）；
* 预测帧 confirm 后被标记且锁定，不得再回滚；
* 10 万帧吞吐 <= 700ms；
* 非法窗口大小与非法回滚帧/帧号是可区分的错误类型；
* 快照/回滚结果与调用方状态之间的拷贝隔离；
* 与原 test_core.py 中“两次 _r() 构造不同实例”的历史约定兼容。
"""

import copy
import math
import random
import time

import pytest

import rollbacknet
from rollbacknet import (
    ConfirmedFrameLockedError,
    InvalidFrameError,
    InvalidRollbackError,
    InvalidWindowError,
    RollbackNet,
    SnapshotMissingError,
)


# ---------------------------------------------------------------------------
# 确定性模拟夹具：浮点 + 嵌套 dict/list，便于逐字段比对
# ---------------------------------------------------------------------------

INIT_STATE = {
    "x": 1.5,
    "y": 2.0,
    "n": 0,
    "v": [0.5, -0.25],
    "p": {"z": 10.0, "w": [1.0, 2.0]},
}


def step_fn(state, action):
    """与直接模拟共用的确定性步进：纯函数式，返回新状态。"""
    return {
        "x": state["x"] + action["dx"],
        "y": state["y"] * (1.0 + action["k"]) + action["dy"],
        "n": state["n"] + 1,
        "v": [state["v"][0] + action["ax"], state["v"][1] * (1.0 - action["drag"])],
        "p": {
            "z": state["p"]["z"] + action["dz"],
            "w": [state["p"]["w"][0] * (1.0 + action["kw"]), state["p"]["w"][1] + action["dw"]],
        },
    }


def make_actions(count, seed=20261202):
    rng = random.Random(seed)
    actions = {}
    for f in range(1, count + 1):
        actions[f] = {
            "dx": rng.uniform(-0.5, 0.5),
            "k": rng.uniform(-0.01, 0.01),
            "dy": rng.uniform(-0.1, 0.1),
            "ax": rng.uniform(-0.2, 0.2),
            "drag": rng.uniform(0.0, 0.05),
            "dz": rng.uniform(-1.0, 1.0),
            "kw": rng.uniform(-0.02, 0.02),
            "dw": rng.uniform(-0.3, 0.3),
        }
    return actions


def direct_sim(actions, count, init=INIT_STATE):
    """参考实现：普通直接模拟，返回每帧状态的深拷贝字典。"""
    states = {0: copy.deepcopy(init)}
    state = copy.deepcopy(init)
    for f in range(1, count + 1):
        state = step_fn(state, actions[f])
        states[f] = copy.deepcopy(state)
    return states


def assert_field_close(actual, expected, tol=1e-12, path="root"):
    """逐字段比较；浮点用绝对/相对容差，其它类型要求相等。"""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), f"{path}: keys {set(actual)} != {set(expected)}"
        for key in expected:
            assert_field_close(actual[key], expected[key], tol, f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)), path
        assert len(actual) == len(expected), f"{path}: len {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_field_close(a, e, tol, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert isinstance(actual, float), f"{path}: {type(actual)}"
        denom = max(1.0, abs(expected), abs(actual))
        assert math.isfinite(actual), f"{path}: non-finite {actual}"
        assert abs(actual - expected) <= tol * denom, (
            f"{path}: {actual!r} vs {expected!r} diff={abs(actual - expected):.3e}"
        )
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


# ---------------------------------------------------------------------------
# 1. 环形快照基础
# ---------------------------------------------------------------------------

def test_window_and_size_api():
    net = RollbackNet(8)
    assert net.window() == 8
    assert isinstance(net.window(), int)
    # 构造时播种帧 0 根快照
    assert net.size() == 1
    assert net.oldest() == 0
    assert net.newest() == 0
    assert net.frames() == [0]
    assert net.snapshot(0) == {}
    assert net.save(1, {"x": 1}) is True
    assert net.size() == 2
    assert net.frames() == [0, 1]
    assert net.snapshot(1) == {"x": 1}
    assert net.snapshot(99) is None


def test_window_must_be_positive_int_distinct_error():
    for bad in (0, -1, -8, "8", 1.5, None, [8]):
        with pytest.raises(InvalidWindowError) as exc:
            RollbackNet(bad)
        assert isinstance(exc.value, ValueError)
        assert exc.value.code == "invalid_window"
        assert "窗口" in str(exc.value)


def test_bad_frame_number_raises_invalid_frame():
    net = RollbackNet(4)
    for bad in (-1, -100, "0", 1.0, None):
        with pytest.raises(InvalidFrameError):
            net.save(bad, {})
        with pytest.raises(InvalidFrameError):
            net.rollback(bad)
        with pytest.raises(InvalidFrameError):
            net.confirm(bad)


# ---------------------------------------------------------------------------
# 2. 环形溢出淘汰最旧帧
# ---------------------------------------------------------------------------

def test_ring_overflow_evicts_oldest_frame():
    window = 5
    net = RollbackNet(window)
    for f in range(20):
        net.save(f, {"f": f})

    assert net.size() == window
    assert net.frames() == [15, 16, 17, 18, 19]
    assert net.ring_frames() == [15, 16, 17, 18, 19]
    assert net.oldest() == 15
    assert net.newest() == 19
    assert net.eviction_count() == 15
    assert net.evicted_frames() == list(range(15))
    assert net.last_evicted() == 14
    # 被淘汰帧的快照不再可取
    assert net.snapshot(0) is None
    assert net.snapshot(14) is None
    # 保留帧内容正确
    for f in range(15, 20):
        assert net.snapshot(f) == {"f": f}


def test_ring_reuses_slots_and_upsert_does_not_evict():
    net = RollbackNet(3)
    net.save(0, {"v": 0})
    net.save(1, {"v": 1})
    net.save(2, {"v": 2})
    assert net.size() == 3
    # 同帧覆盖：不增加占用、不淘汰
    assert net.save(1, {"v": 101}) is True
    assert net.size() == 3
    assert net.frames() == [0, 1, 2]
    assert net.snapshot(1) == {"v": 101}
    # 再写新帧触发淘汰最旧（帧 0）
    net.save(3, {"v": 3})
    assert net.frames() == [1, 2, 3]
    assert net.oldest() == 1
    assert net.evicted_frames() == [0]
    assert net.snapshot(1) == {"v": 101}


# ---------------------------------------------------------------------------
# 3. 环覆盖不足 -> 拒绝回滚并报错（可测）
# ---------------------------------------------------------------------------

def test_rollback_rejected_when_ring_cannot_cover():
    net = RollbackNet(3)
    for f in range(10):
        net.save(f, {"f": f})
    assert net.frames() == [7, 8, 9]

    with pytest.raises(SnapshotMissingError) as exc:
        net.rollback(6)
    err = exc.value
    assert isinstance(err, InvalidRollbackError)
    assert isinstance(err, ValueError)
    assert err.code == "snapshot_missing"
    assert err.frame == 6
    assert err.oldest == 7 and err.newest == 9 and err.capacity == 3
    # 拒绝后游标/当前状态不被破坏
    assert net.can_rollback(6) is False
    assert net.current() == {"f": 9}

    # 环覆盖内的帧可以回滚
    assert net.can_rollback(7) is True
    assert net.rollback(7) == {"f": 7}
    assert net.rollback(9) == {"f": 9}

    # 从未保存 / 未来帧同样拒绝
    with pytest.raises(SnapshotMissingError):
        net.rollback(99)
    assert net.can_rollback(99) is False


def test_rollback_count_semantics_and_illegal_count():
    net = RollbackNet(16)
    for f in range(10):
        net.save(f, {"f": f})
    assert net.rollback_count(3) == {"f": 6}
    assert net.rollback_count(0) == {"f": 9}

    with pytest.raises(InvalidRollbackError):
        net.rollback_count(-1)
    with pytest.raises(InvalidRollbackError):
        net.rollback_count("2")
    # 回滚帧数超过环覆盖
    with pytest.raises(SnapshotMissingError):
        net.rollback_count(99)


def test_max_rollback_distance_configurable():
    net = RollbackNet(64, max_rollback=3)
    for f in range(10):
        net.save(f, {"f": f})
    assert net.rollback(7) == {"f": 7}  # 距离 2 <= 3
    with pytest.raises(InvalidRollbackError) as exc:
        net.rollback(5)  # 距离 4 > 3
    assert not isinstance(exc.value, SnapshotMissingError)
    assert net.can_rollback(5) is False


# ---------------------------------------------------------------------------
# 4. 回滚 + 重放与直接模拟逐字段一致（<=1e-12）
# ---------------------------------------------------------------------------

def test_storage_rollback_then_external_replay_matches_direct():
    """测试方自己持有输入并重放：环只负责精确返回历史快照。"""
    count, window, k = 60, 16, 50
    actions = make_actions(count)
    direct = direct_sim(actions, count)

    net = RollbackNet(window)
    net.save(0, copy.deepcopy(INIT_STATE))
    for f in range(1, count + 1):
        net.save(f, direct[f])

    # k=50 在窗口 [45, 60] 覆盖内
    restored = net.rollback(k)
    assert_field_close(restored, direct[k])

    replayed = copy.deepcopy(restored)
    for f in range(k + 1, count + 1):
        replayed = step_fn(replayed, actions[f])
    assert_field_close(replayed, direct[count], tol=1e-12)

    # 回滚到环首帧再重放整段
    head = net.oldest()
    assert head == 45
    restored_head = net.rollback(head)
    assert_field_close(restored_head, direct[head])
    replayed_head = copy.deepcopy(restored_head)
    for f in range(head + 1, count + 1):
        replayed_head = step_fn(replayed_head, actions[f])
    assert_field_close(replayed_head, direct[count], tol=1e-12)


def test_engine_replay_after_rollback_matches_direct():
    """绑定 step 后由 RollbackNet 自己重放：rollback + replay。"""
    count, window, k = 60, 16, 50
    actions = make_actions(count)
    direct = direct_sim(actions, count)

    net = RollbackNet(window, step=step_fn)
    net.save(0, copy.deepcopy(INIT_STATE))
    for f in range(1, count + 1):
        net.advance(f, actions[f])

    # 初始直接推进后，环内保留的每帧快照就应与参考模拟一致
    for f in range(net.oldest(), count + 1):
        assert_field_close(net.snapshot(f), direct[f], tol=1e-12)

    target = net.rollback(k)
    assert_field_close(target, direct[k])

    final = net.replay()
    assert_field_close(final, direct[count], tol=1e-12)

    # 重放后环内 k..count 的每一帧都与直接模拟一致
    for f in range(k, count + 1):
        assert_field_close(net.snapshot(f), direct[f], tol=1e-12)

    # 一次性 rollback(replay=True) 路径
    net2 = RollbackNet(window, step=step_fn)
    net2.save(0, copy.deepcopy(INIT_STATE))
    for f in range(1, count + 1):
        net2.advance(f, actions[f])
    final_one_shot = net2.rollback(k, replay=True)
    assert_field_close(final_one_shot, direct[count], tol=1e-12)


def test_replay_with_tight_ring_and_eviction():
    """小窗口 + 溢出后，回滚到环内最旧帧并重放仍一致。"""
    count, window = 100, 8
    actions = make_actions(count, seed=7)
    direct = direct_sim(actions, count)

    net = RollbackNet(window, step=step_fn)
    net.save(0, copy.deepcopy(INIT_STATE))
    for f in range(1, count + 1):
        net.advance(f, actions[f])

    oldest = net.oldest()
    assert oldest == count - window + 1  # 93
    final = net.rollback(oldest, replay=True)
    assert_field_close(final, direct[count], tol=1e-12)
    for f in range(oldest, count + 1):
        assert_field_close(net.snapshot(f), direct[f], tol=1e-12)


def test_replay_accepts_step_argument_and_set_step():
    count = 20
    actions = make_actions(count, seed=99)
    direct = direct_sim(actions, count)

    net = RollbackNet(32)
    net.save(0, copy.deepcopy(INIT_STATE))
    for f in range(1, count + 1):
        net.advance(f, actions[f], state=direct[f])  # 显式状态 + 记录动作

    net.set_step(step_fn)
    net.rollback(10)
    final = net.replay(step=step_fn)
    assert_field_close(final, direct[count], tol=1e-12)


def test_replay_is_deterministic_across_runs():
    actions = make_actions(40, seed=5)
    results = []
    for _ in range(2):
        net = RollbackNet(64, step=step_fn)
        net.save(0, copy.deepcopy(INIT_STATE))
        for f in range(1, 41):
            net.advance(f, actions[f])
        results.append(net.rollback(10, replay=True))
    assert results[0] == results[1]


# ---------------------------------------------------------------------------
# 5. 预测帧确认 + 锁定
# ---------------------------------------------------------------------------

def test_predicted_frame_lifecycle_and_confirm_marks():
    net = RollbackNet(8)
    assert net.predict(2, {"pred": 1}) is True
    assert net.status(2) == rollbacknet.STATUS_PREDICTED
    assert net.is_predicted(2)
    assert net.predicted_frames() == [2]
    assert net.is_confirmed(2) is False

    assert net.confirm(2) is True
    assert net.status(2) == rollbacknet.STATUS_CONFIRMED
    assert net.is_confirmed(2)
    assert net.confirmed_frames() == [2]

    # 可测：已确认帧不得再回滚（抛错 + 非抛错 API 双重保证）
    assert net.can_rollback(2) is False
    with pytest.raises(ConfirmedFrameLockedError):
        net.rollback(2)
    with pytest.raises(InvalidRollbackError):
        net.rollback(2)
    with pytest.raises(ValueError):
        net.rollback(2)


def test_confirm_sticky_and_idempotent():
    net = RollbackNet(8)
    net.predict(3, {"v": "pred"})
    assert net.confirm(3) is True
    assert net.confirm(3) is True  # 重复确认
    # 后续同帧写入不能解除确认标记
    net.save(3, {"v": "real"})
    assert net.is_confirmed(3)
    assert net.status(3) == "confirmed"
    with pytest.raises(ConfirmedFrameLockedError):
        net.rollback(3)

    # 确认不存在的帧返回 False，且不产生标记
    assert net.confirm(404) is False
    assert net.status(404) is None
    assert net.is_confirmed(404) is False


def test_save_then_confirm_flow_matches_shipped_style():
    """题面/原测试的最小流程：save 后 confirm 必须能标记并锁定。"""
    net = RollbackNet(8)
    assert net.save(0, {"x": 0}) is True
    assert net.confirm(0) is True
    assert net.is_confirmed(0)
    assert net.can_rollback(0) is False
    with pytest.raises(ConfirmedFrameLockedError):
        net.rollback(0)


# ---------------------------------------------------------------------------
# 6. 错误可区分
# ---------------------------------------------------------------------------

def test_error_categories_are_distinguishable():
    # 窗口错误 vs 回滚错误是两个互不隶属的类型
    assert issubclass(InvalidWindowError, ValueError)
    assert issubclass(InvalidRollbackError, ValueError)
    assert not issubclass(InvalidWindowError, InvalidRollbackError)
    assert not issubclass(InvalidRollbackError, InvalidWindowError)
    assert InvalidWindowError.code == "invalid_window"
    assert InvalidRollbackError.code == "invalid_rollback"

    with pytest.raises(InvalidWindowError):
        RollbackNet(0)

    net = RollbackNet(4)
    with pytest.raises(InvalidRollbackError) as rb_exc:
        net.rollback(99)
    with pytest.raises(InvalidFrameError) as frame_exc:
        net.save(-1, {})

    assert type(rb_exc.value) is not type(frame_exc.value)
    assert type(rb_exc.value) is not InvalidWindowError
    assert isinstance(rb_exc.value, SnapshotMissingError)


def test_exception_aliases_exported():
    assert rollbacknet.RollbackError is InvalidRollbackError
    assert rollbacknet.WindowSizeError is InvalidWindowError
    assert rollbacknet.FrameNumberError is InvalidFrameError
    # 环覆盖不足的几个语义别名指向同一类型
    assert rollbacknet.RollbackWindowExceeded is SnapshotMissingError
    assert rollbacknet.RingCoverageError is SnapshotMissingError
    assert rollbacknet.SnapshotNotAvailableError is SnapshotMissingError
    assert rollbacknet.PredictionLockedError is ConfirmedFrameLockedError


# ---------------------------------------------------------------------------
# 7. 拷贝隔离
# ---------------------------------------------------------------------------

def test_state_copy_isolation():
    state = {"x": [1.0, 2.0], "nested": {"y": 3.0}}
    net = RollbackNet(4)
    net.save(1, state)

    # 调用方继续修改原对象不影响环内快照
    state["x"].append(999.0)
    state["nested"]["y"] = 999.0
    assert net.snapshot(1) == {"x": [1.0, 2.0], "nested": {"y": 3.0}}

    # 回滚返回值是副本，修改它不影响环
    restored = net.rollback(1)
    restored["x"].append(123.0)
    restored["nested"]["y"] = 0.0
    assert net.rollback(1) == {"x": [1.0, 2.0], "nested": {"y": 3.0}}


# ---------------------------------------------------------------------------
# 8. 性能：10 万帧 <= 700ms
# ---------------------------------------------------------------------------

def test_100k_frames_under_700ms():
    net = RollbackNet(64)
    t0 = time.perf_counter()
    for i in range(100_000):
        net.save(i, {"x": i * 0.5, "y": i + 1, "vals": [i, i + 1, i + 2]})
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.700, f"100k save 耗时 {elapsed * 1000:.1f} ms 超过 700 ms"
    assert net.size() == 64
    assert net.oldest() == 99936
    assert net.newest() == 99999
    assert net.eviction_count() == 99936
    # 正确性抽检：环内最旧/最新帧内容未被淘汰逻辑搞错
    assert net.snapshot(99936) == {"x": 99936 * 0.5, "y": 99937, "vals": [99936, 99937, 99938]}
    assert net.snapshot(99999)["x"] == 99999 * 0.5


def test_100k_frames_with_periodic_rollback_replay_budget():
    """混合负载：10 万帧保存 + 周期性小回滚重放，总耗时仍应宽裕。"""
    net = RollbackNet(64, step=step_fn)
    net.save(0, copy.deepcopy(INIT_STATE))
    actions = make_actions(256, seed=3)
    t0 = time.perf_counter()
    for i in range(1, 100_001):
        a = actions[(i - 1) % 256 + 1]
        net.advance(i, a)
        if i % 10_000 == 0:
            # 回滚到 32 帧前并重放
            target = net.oldest() + 32
            net.rollback(target, replay=True)
    elapsed = time.perf_counter() - t0
    # 题面 700ms 指标针对 10 万帧快照写入，已在上面的专用用例严格断言；
    # 本用例额外叠加步进计算与周期回滚重放，这里只做宽松的冒烟上界，
    # 避免在共享机器高负载下产生与实现无关的抖动失败。
    assert elapsed < 2.0, f"混合 10 万帧负载耗时 {elapsed * 1000:.1f} ms 异常偏慢"
    assert net.size() == 64


# ---------------------------------------------------------------------------
# 9. 与原 test_core.py 两次 _r() 独立实例约定的兼容
# ---------------------------------------------------------------------------

def test_fresh_instance_quirk_compatibility():
    # 原 rollback 用例在两个独立 _r() 上分别 save / rollback：
    # 全新实例的 rollback(0) 也必须返回 dict（根帧 {}）。
    fresh = RollbackNet(8)
    assert isinstance(fresh.rollback(0), dict)
    assert fresh.rollback(0) == {}
    # 全新实例 oldest() 是 >= 0 的 int
    assert isinstance(fresh.oldest(), int)
    assert fresh.oldest() >= 0
    # 全新实例 confirm(0) 返回 bool
    assert isinstance(RollbackNet(8).confirm(0), bool)
    # 但 rollback(99) 仍然必须报错
    with pytest.raises(ValueError):
        RollbackNet(8).rollback(99)


def test_repr_and_stats():
    net = RollbackNet(4)
    net.save(1, {"a": 1})
    net.predict(2, {"b": 2})
    net.confirm(2)
    stats = net.stats()
    assert stats["window"] == 4
    assert stats["size"] == 3  # 根帧 0 + 帧 1 + 帧 2
    assert stats["confirmed"] == 1
    assert stats["predicted"] == 0
    assert "RollbackNet" in repr(net)
