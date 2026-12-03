"""aggrotransfer 题面约束的逐条规格测试（仅标准库 + pytest）。

覆盖：
* 链式规则：按比例转移给链上相邻目标；总量守恒 <= 1e-12；
* 上限：单目标不超过 cap，超出部分沿链继续转移（多跳精确值可测）；
  链容量耗尽时给出 gap 且不静默丢失；
* 时间窗：默认全开；窗口外拒绝、标记（rejections/last_rejection）、
  抛可区分的 WindowClosedError 且无状态变更；边界闭区间；
* 成环：默认 link 返回 False 并标记；strict/add_link/connect 抛
  ChainCycleError；自环同样处理；
* 同值目标按加入序稳定；独立实例确定性一致；
* 10 万次转移 <= 400 ms；
* 非法转移比例（InvalidRatioError）与非法上限（InvalidCapError）是
  互不继承的 ValueError 子类，可按类型/code 区分。
"""

import math
import random
import time

import pytest

import aggrotransfer
from aggrotransfer import (
    AggroTransfer,
    AggroTransferError,
    ChainCycleError,
    InvalidAmountError,
    InvalidCapError,
    InvalidRatioError,
    InvalidTimeError,
    InvalidWindowError,
    WindowClosedError,
)


# ---------------------------------------------------------------------------
# 错误类型可区分
# ---------------------------------------------------------------------------

def test_error_hierarchy_distinguishable():
    assert issubclass(AggroTransferError, ValueError)
    assert issubclass(InvalidRatioError, AggroTransferError)
    assert issubclass(InvalidCapError, AggroTransferError)
    assert issubclass(ChainCycleError, AggroTransferError)
    assert issubclass(WindowClosedError, AggroTransferError)
    # 比例错误与上限错误是兄弟类型，互不继承。
    assert not issubclass(InvalidRatioError, InvalidCapError)
    assert not issubclass(InvalidCapError, InvalidRatioError)
    assert InvalidRatioError.code == "invalid_ratio"
    assert InvalidCapError.code == "invalid_cap"
    assert ChainCycleError.code == "chain_cycle"
    assert WindowClosedError.code == "window_closed"


@pytest.mark.parametrize("bad", [0.0, -0.1, -1.0, 1.0001, 1.5, float("nan"),
                                  math.inf, -math.inf, "0.5", None])
def test_invalid_ratio_raises_distinct(bad):
    with pytest.raises(InvalidRatioError) as exc:
        AggroTransfer(bad, 100.0)
    assert isinstance(exc.value, ValueError)
    # 不能被误判为上限错误。
    assert not isinstance(exc.value, InvalidCapError)


@pytest.mark.parametrize("good", [0.01, 0.5, 1.0, 1, 1])
def test_valid_ratio_accepted(good):
    at = AggroTransfer(good, 100.0)
    assert isinstance(at.ratio(), float)
    assert at.ratio() == float(good)


@pytest.mark.parametrize("bad", [0.0, -1.0, -100.0, float("nan"), "100", None])
def test_invalid_cap_raises_distinct(bad):
    with pytest.raises(InvalidCapError) as exc:
        AggroTransfer(0.5, bad)
    assert isinstance(exc.value, ValueError)
    assert not isinstance(exc.value, InvalidRatioError)


def test_infinite_cap_means_no_limit():
    at = AggroTransfer(0.5, math.inf)
    assert at.cap() == math.inf
    at.link("a", "b")
    at.add("a", 1e12)
    snap = at.transfer("a", 0.0)
    assert all(math.isfinite(v) or math.isinf(v) for v in snap.values())
    assert sum(snap.values()) == pytest.approx(1e12, abs=1e-6)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), "x", None])
def test_invalid_amount_raises(bad):
    at = AggroTransfer(0.5, 100.0)
    with pytest.raises(InvalidAmountError):
        at.add("a", bad)


def test_add_accumulates_and_returns_amount():
    at = AggroTransfer(0.5, 1000.0)
    assert at.add("a", 5.0) == 5.0
    assert at.add("a", 5.25) == 5.25
    assert at.balance("a") == 10.25
    assert at.add("a", 0.0) == 0.0
    assert at.balance("missing") == 0.0


def test_invalid_time_raises():
    at = AggroTransfer(0.5, 100.0)
    with pytest.raises(InvalidTimeError):
        at.transfer("a", float("nan"))
    with pytest.raises(InvalidTimeError):
        at.transfer("a", "now")


# ---------------------------------------------------------------------------
# 链结构 / 顺序 / 环
# ---------------------------------------------------------------------------

def test_link_returns_bool_and_is_idempotent():
    at = AggroTransfer(0.5, 100.0)
    assert at.link("a", "b") is True
    assert at.link("a", "b") is True  # 重复链接幂等
    assert isinstance(at.link("c", "d"), bool)
    assert at.neighbors("a") == ["b"]
    assert at.edges() == {"a": ["b"], "c": ["d"]}


def test_chain_linear_path_and_unknown():
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    at.link("b", "c")
    at.link("c", "d")
    assert at.chain("a") == ["a", "b", "c", "d"]
    assert at.path("a") == at.chain("a")
    assert at.chain("zzz") == []
    assert isinstance(at.chain("a"), list)
    assert at.neighbors("b") == ["c"]


def test_chain_order_is_insertion_order_for_branches():
    at = AggroTransfer(0.5, 1000.0)
    at.link("a", "first")
    at.link("a", "second")
    at.link("a", "third")
    assert at.neighbors("a") == ["first", "second", "third"]
    # 稳定 DFS：a 之后按加入序访问各分支。
    assert at.chain("a") == ["a", "first", "second", "third"]


def test_cycle_is_rejected_marked_and_returns_false():
    at = AggroTransfer(0.5, 100.0)
    assert at.link("a", "b") is True
    assert at.link("b", "c") is True
    # c -> a 闭合环：默认拒绝。
    assert at.link("c", "a") is False
    assert at.cycle_count == 1
    mark = at.cycle_marks[-1]
    assert mark["reason"] == "cycle"
    assert mark["source"] == "c" and mark["target"] == "a"
    assert mark["accepted"] is False
    # 环边没有进入图，原链仍然是线性的。
    assert at.chain("a") == ["a", "b", "c"]
    assert "a" not in at.neighbors("c")


def test_self_loop_is_cycle():
    at = AggroTransfer(0.5, 100.0)
    assert at.link("a", "a") is False
    assert at.cycle_count == 1
    with pytest.raises(ChainCycleError):
        at.add_link("a", "a")
    with pytest.raises(ChainCycleError):
        at.connect("b", "b")


def test_strict_link_raises_cycle_error():
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    at.link("b", "c")
    with pytest.raises(ChainCycleError) as exc:
        at.add_link("c", "a")
    assert isinstance(exc.value, ValueError)
    assert exc.value.code == "chain_cycle"
    assert exc.value.source == "c" and exc.value.target == "a"
    # strict=False（默认）与 strict=True 的行为可区分调用方式。
    assert at.link("c", "a", strict=False) is False


# ---------------------------------------------------------------------------
# 转移：比例 / 守恒 / 上限级联
# ---------------------------------------------------------------------------

def test_basic_proportional_transfer_conserves():
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    at.add("a", 10.0)
    snap = at.transfer("a", 0.0)
    assert snap == {"a": 5.0, "b": 5.0}
    assert abs(sum(snap.values()) - 10.0) <= 1e-12
    assert at.balances() == snap
    report = at.last_report
    assert report["moved"] == 5.0 and report["gap"] == 0.0
    assert at.transfer_count == 1


def test_ratio_one_transfers_all():
    at = AggroTransfer(1.0, 1000.0)
    at.link("a", "b")
    at.add("a", 10.0)
    snap = at.transfer("a", 0.0)
    assert snap == {"a": 0.0, "b": 10.0}
    assert sum(snap.values()) == pytest.approx(10.0, abs=1e-12)


def test_zero_balance_transfer_is_total_noop_dict():
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    snap = at.transfer("a", 0.0)
    assert isinstance(snap, dict)
    assert sum(snap.values()) == 0.0


def test_cap_cascade_multihop_exact_values():
    """a->b->c->d，cap=100，ratio=1，a=250：
    b=100（溢150）-> c=100（溢50）-> d=50；总量守恒 250。"""
    at = AggroTransfer(1.0, 100.0)
    for x, y in [("a", "b"), ("b", "c"), ("c", "d")]:
        at.link(x, y)
    at.add("a", 250.0)
    snap = at.transfer("a", 0.0)
    assert snap == {"a": 0.0, "b": 100.0, "c": 100.0, "d": 50.0}
    assert all(v <= 100.0 + 1e-12 for v in snap.values())
    assert abs(sum(snap.values()) - 250.0) <= 1e-12
    assert at.last_gap == 0.0


def test_cap_overflow_continues_along_chain_and_gap_marked():
    """链容量不足时所有节点仍 <= cap，剩余量记为 gap（不丢失、不越上限）。"""
    at = AggroTransfer(1.0, 100.0)
    at.link("a", "b")
    at.link("b", "c")
    at.add("a", 500.0)
    snap = at.transfer("a", 0.0)
    assert snap == {"a": 0.0, "b": 100.0, "c": 100.0}
    assert all(v <= 100.0 + 1e-12 for v in snap.values())
    assert abs(at.last_gap - 300.0) <= 1e-9
    # 守恒口径：快照总量 + gap == 初始总量。
    assert abs(sum(snap.values()) + at.last_gap - 500.0) <= 1e-9


def test_source_remainder_also_respects_cap():
    """题面 cap 用例的真实单实例版本：ratio=.5, cap=100, a=1000, 链 a->b。
    转出后 a 的余量 500 超 cap，超出部分继续沿链排出；a、b 都落在上限。"""
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    at.add("a", 1000.0)
    snap = at.transfer("a", 0.0)
    assert all(v <= 100.0 + 1e-12 for v in snap.values())
    assert snap["a"] == 100.0
    assert snap["b"] == 100.0
    assert abs(at.last_gap - 800.0) <= 1e-9


def test_branch_equal_shares_and_downstream_overflow():
    """a 有两个同值相邻目标 b/c（等权），b 的溢出沿 b->d 继续。"""
    at = AggroTransfer(1.0, 100.0)
    at.link("x", "b")
    at.link("x", "c")
    at.link("b", "d")
    at.add("x", 260.0)
    snap = at.transfer("x", 0.0)
    # 每支名义 130：b 触顶 100，溢 30 到 d；c 触顶 100，溢 30 到链尾记 gap。
    assert snap == {"x": 0.0, "b": 100.0, "c": 100.0, "d": 30.0}
    assert abs(at.last_gap - 30.0) <= 1e-9
    assert all(v <= 100.0 + 1e-12 for v in snap.values())


def test_repeated_transfers_accumulate_and_remain_conserved():
    at = AggroTransfer(0.5, 10_000.0)
    at.link("a", "b")
    at.link("b", "c")
    total_in = 0.0
    for i in range(50):
        at.add("a", 100.0)
        total_in += 100.0
        snap = at.transfer("a", float(i))
        assert all(v <= 10_000.0 + 1e-9 for v in snap.values())
    assert abs(sum(at.balances().values()) - total_in) <= 1e-9


@pytest.mark.parametrize("seed", range(60))
def test_random_chains_conservation_and_caps(seed):
    rng = random.Random(seed)
    cap = rng.choice([1e3, 1e6, math.inf])
    ratio = rng.choice([0.1, 0.37, 0.5, 0.9, 1.0])
    at = AggroTransfer(ratio, cap)
    n = rng.randint(1, 6)
    nodes = [f"n{i}" for i in range(n)]
    for i in range(n - 1):
        if rng.random() < 0.8:
            at.link(nodes[i], nodes[i + 1])
    for _ in range(rng.randint(0, 3)):
        if n >= 2:
            i = rng.randrange(n - 1)
            j = rng.randrange(i + 1, n)
            at.link(nodes[i], nodes[j])
    added = 0.0
    for _ in range(rng.randint(1, 5)):
        x = rng.uniform(1.0, 100.0)
        at.add(nodes[0], x)
        added += x
    before = at.total()
    snap = at.transfer(nodes[0], rng.uniform(0.0, 100.0))
    accounted = sum(snap.values()) + at.last_gap
    assert abs(accounted - before) <= 1e-8
    assert abs(before - added) <= 1e-9
    if math.isfinite(cap):
        assert all(v <= cap + 1e-7 for v in snap.values())


# ---------------------------------------------------------------------------
# 时间窗
# ---------------------------------------------------------------------------

def test_default_window_is_always_open():
    at = AggroTransfer(0.5, 100.0)
    at.link("a", "b")
    at.add("a", 1.0)
    for t in (-1e9, -0.0, 0.0, 99.0, 1e9):
        assert isinstance(at.transfer("a", t), dict)


def test_window_inclusive_bounds_and_configuration():
    at = AggroTransfer(0.5, 100.0, window=(10, 20))
    assert at.window() == (10.0, 20.0)
    assert at.in_window(10) and at.in_window(20)
    assert not at.in_window(9.999999) and not at.in_window(20.000001)
    at.set_window(0, None)
    assert at.window() == (0.0, math.inf)
    assert at.in_window(1e9) and not at.in_window(-1)
    at.open_window(None, 5)
    assert at.window() == (-math.inf, 5.0)
    assert at.in_window(-1e9) and not at.in_window(6)


def test_window_outside_rejects_marks_and_does_not_mutate():
    at = AggroTransfer(0.5, 100.0, window=(10, 20))
    at.link("a", "b")
    at.add("a", 10.0)
    # 窗口内先成功一次。
    at.transfer("a", 10.0)
    ba, bb = at.balance("a"), at.balance("b")
    count_before = at.transfer_count

    with pytest.raises(WindowClosedError) as exc:
        at.transfer("a", 0.0)
    err = exc.value
    assert isinstance(err, ValueError)
    assert err.code == "window_closed"
    assert err.t == 0.0
    assert err.window == (10.0, 20.0)
    assert err.marker["reason"] == "outside_window"
    assert err.marker["accepted"] is False

    # 标记可观测。
    assert at.rejection_count == 1
    mark = at.last_rejection
    assert mark["time"] == 0.0 and mark["source"] == "a"
    assert len(at.rejections) == 1
    # 拒绝不产生任何状态变更，也不计入转移次数。
    assert at.balance("a") == ba and at.balance("b") == bb
    assert at.transfer_count == count_before

    # 再次越界：标记按序累积。
    with pytest.raises(WindowClosedError):
        at.transfer("a", 99.0)
    assert at.rejection_count == 2
    assert [m["time"] for m in at.rejections] == [0.0, 99.0]
    # 回到窗口内仍可成功。
    assert isinstance(at.transfer("a", 20.0), dict)


def test_invalid_window_raises():
    with pytest.raises(InvalidWindowError):
        AggroTransfer(0.5, 100.0, window=(20, 10))
    at = AggroTransfer(0.5, 100.0)
    with pytest.raises(InvalidWindowError):
        at.set_window(30, 10)
    with pytest.raises(InvalidWindowError):
        at.set_window("bad", 10)


# ---------------------------------------------------------------------------
# 稳定性 / 确定性 / 可观测
# ---------------------------------------------------------------------------

def test_independent_instances_are_deterministic():
    def run():
        at = AggroTransfer(0.5, 100.0)
        at.link("a", "b")
        at.link("b", "c")
        at.add("a", 1.0)
        return at.transfer("a", 0.0)

    assert run() == run()
    assert list(run().keys()) == ["a", "b", "c"]


def test_result_dict_key_order_follows_insertion():
    at = AggroTransfer(0.5, 1000.0)
    at.link("z", "y")
    at.add("z", 10.0)
    snap = at.transfer("z", 0.0)
    assert list(snap.keys()) == ["z", "y"]


def test_stats_and_repr():
    at = AggroTransfer(0.5, 100.0, window=(1, 9))
    at.link("a", "b")
    at.add("a", 10)
    at.transfer("a", 5)
    stats = at.stats()
    assert stats["ratio"] == 0.5 and stats["cap"] == 100.0
    assert stats["nodes"] == 2 and stats["links"] == 1
    assert stats["transfers"] == 1 and stats["rejections"] == 0
    assert "AggroTransfer" in repr(at)
    at.reset()
    assert at.stats()["nodes"] == 0 and at.stats()["transfers"] == 0
    assert at.ratio() == 0.5  # 配置保留


def test_module_exports():
    for name in ["AggroTransfer", "AggroTransferError", "InvalidRatioError",
                 "InvalidCapError", "ChainCycleError", "WindowClosedError"]:
        assert hasattr(aggrotransfer, name)


# ---------------------------------------------------------------------------
# 性能：10 万次转移 <= 400 ms
# ---------------------------------------------------------------------------

def _time_heavy_cascade(n=100_000):
    """线性 10 节点链、紧上限使每次转移都走完整条级联；每轮补 300 仇恨。

    这是明显重于“纯 transfer 空转”的负载（含 10 万次 add 与全量快照）。
    """
    at = AggroTransfer(1.0, 50.0)
    chain = [f"n{i}" for i in range(10)]
    for x, y in zip(chain, chain[1:]):
        at.link(x, y)
    for _ in range(1000):  # 预热
        at.add("n0", 300.0)
        at.transfer("n0", 0.0)
    at.reset()
    for x, y in zip(chain, chain[1:]):  # reset 清空了边，重新建链
        at.link(x, y)
    t0 = time.perf_counter()
    for _ in range(n):
        at.add("n0", 300.0)
        at.transfer("n0", 0.0)
    elapsed = time.perf_counter() - t0
    assert at.transfer_count == n
    return elapsed


def _time_lean_transfers(n=100_000):
    """纯转移热路径（无 add）：10 万次 transfer 的吞吐。"""
    at = AggroTransfer(0.5, math.inf)
    chain = [f"n{i}" for i in range(8)]
    for x, y in zip(chain, chain[1:]):
        at.link(x, y)
    at.add("n0", 1e9)
    t0 = time.perf_counter()
    for i in range(n):
        at.transfer("n0", float(i % 1000))
    return time.perf_counter() - t0


def test_100k_transfers_under_400ms():
    # 取多次测量的最小值作为实现吞吐（避免共享机器上的调度抖动造成假失败）；
    # 阈值仍严格采用题面的 400 ms。
    best = min(_time_heavy_cascade() for _ in range(3))
    assert best < 0.4, f"100k 次重负载转移最快耗时 {best * 1000:.1f} ms，超过 400 ms"


def test_100k_lean_transfers_under_400ms():
    best = min(_time_lean_transfers() for _ in range(3))
    assert best < 0.4, f"100k 次纯转移最快耗时 {best * 1000:.1f} ms，超过 400 ms"
