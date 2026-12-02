"""projilesync 题面契约测试：逐条覆盖 README 中的约束。

仅使用标准库（``math`` / ``random`` / ``time``）与 pytest。
"""

import math
import random
import time

import pytest

from projilesync import (
    HitPoint,
    InvalidFrameError,
    InvalidPointError,
    InvalidRadiusError,
    InvalidWindowError,
    OutOfOrderFrameError,
    ProjileSync,
)


def _brute(items, q):
    """逐帧暴力最近点：返回 ``(frame, point, distance)`` 或 None。"""
    best = None
    for frame, point in items:
        d = math.hypot(point[0] - q[0], point[1] - q[1])
        if best is None or d < best[2]:
            best = (frame, point, d)
    return best


def _brute_sample(items, t):
    """独立实现的分段线性插值（区间外钳制）。"""
    if not items:
        return None
    if t <= items[0][0]:
        return items[0][1]
    if t >= items[-1][0]:
        return items[-1][1]
    for (f0, p0), (f1, p1) in zip(items, items[1:]):
        if f0 <= t <= f1:
            w = (t - f0) / (f1 - f0)
            return (p0[0] + (p1[0] - p0[0]) * w, p0[1] + (p1[1] - p0[1]) * w)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# 环形容量 + 命中回溯与逐帧暴力一致
# ---------------------------------------------------------------------------


def test_window_and_seed():
    ps = ProjileSync(8)
    assert ps.window() == 8 and ps.size() == 1 and ps.frames() == [0]
    ps.push(1, (1.0, 0.0))
    assert ps.frames() == [1]  # 出生点占位被第一次真实写入移除


def test_hit_matches_bruteforce_within_1e_12():
    rng = random.Random(11)
    worst = 0.0
    for _ in range(60):
        n = rng.choice([1, 2, 3, 8, 17, 64])
        ps = ProjileSync(n, seed=False)
        frame = -1
        for _ in range(rng.randint(1, 3 * n)):
            frame += rng.randint(1, 4)
            ps.push(frame, (rng.uniform(-100, 100), rng.uniform(-100, 100)))
        for _ in range(10):
            q = (rng.uniform(-120, 120), rng.uniform(-120, 120))
            r = rng.uniform(0.001, 60.0)
            got = ps.hit(q, r)
            best = _brute(ps.items(), q)
            if best[2] > r:
                assert got is None
            else:
                assert got is not None
                worst = max(worst, abs(got.distance - best[2]))
                assert got.frame == best[0] and got.point == best[1]
    assert worst <= 1e-12


def test_hit_boundary_inclusive_and_tie_break():
    ps = ProjileSync(4, seed=False)
    ps.push(4, (1.0, 0.0))
    ps.push(9, (-1.0, 0.0))
    got = ps.hit((0.0, 0.0), 2.0)
    assert got.frame == 4 and got.distance == 1.0  # 等距取更早帧
    assert ps.hit((9.0, 9.0), 1.0) is None
    ps2 = ProjileSync(4, seed=False)
    ps2.push(2, (3.0, 0.0))
    assert ps2.hit((0.0, 0.0), 3.0) is not None
    assert ps2.hit((0.0, 0.0), 3.0 - 1e-12) is None


def test_hit_point_shape():
    ps = ProjileSync(8, seed=False)
    ps.push(3, (1.0, 2.0))
    h = ps.hit((0.0, 0.0), 10.0)
    assert isinstance(h, HitPoint)
    assert h == (3, (1.0, 2.0), math.hypot(1.0, 2.0), 3.0)
    assert h["frame"] == 3 and h.x == 1.0 and dict(h)["distance"] == h.distance


# ---------------------------------------------------------------------------
# 时间单调 + 插值连续
# ---------------------------------------------------------------------------


def test_frames_monotonic_and_out_of_order_rejected():
    ps = ProjileSync(6, seed=False)
    ps.push(5, (0.0, 0.0))
    ps.push(9, (1.0, 0.0))
    with pytest.raises(OutOfOrderFrameError):
        ps.push(8, (2.0, 0.0))
    assert ps.frames() == [5, 9]


def test_sample_matches_bruteforce_and_is_continuous():
    ps = ProjileSync(16, seed=False)
    for f in range(200):
        ps.push(f, (math.sin(f * 0.2) * 10.0, math.cos(f * 0.2) * 10.0))
    items = ps.items()
    for t in [items[0][0] - 3, items[0][0], 3.7, 55.25, items[-1][0], items[-1][0] + 3]:
        got = ps.sample(t)
        want = _brute_sample(items, t)
        assert abs(got[0] - want[0]) <= 1e-9 and abs(got[1] - want[1]) <= 1e-9
    for f in ps.frames():
        assert ps.sample(f) == ps.point_at(f)


def test_interpolation_continuity_sub_1e_9():
    ps = ProjileSync(9, seed=False)
    for f in range(120):
        ps.push(f, (math.sin(f) * 5.0, math.cos(f * 0.7) * 5.0))
    worst = 0.0
    for k in range(20001):
        t = 111.0 + 10.0 * k / 20000
        a = ps.sample(t)
        b = ps.sample(t + 1e-10)
        worst = max(worst, math.hypot(a[0] - b[0], a[1] - b[1]))
    assert worst <= 1e-9


# ---------------------------------------------------------------------------
# 溢出淘汰最旧帧、不破坏插值；同帧覆盖
# ---------------------------------------------------------------------------


def test_overflow_evicts_oldest_keeps_linear_trace():
    ps = ProjileSync(5, seed=False)
    for f in range(20):
        ps.push(f, (2.0 * f, 3.0 * f))
    assert ps.frames() == [15, 16, 17, 18, 19]
    assert ps.evicted_frames() == list(range(15))
    assert ps.eviction_count() == 15 and ps.last_evicted() == 14
    assert ps.sample(15) == (30.0, 45.0)
    assert ps.sample(17.5) == (35.0, 52.5)
    assert ps.sample(0) == (30.0, 45.0)   # 钳制到新端点，不外推
    assert ps.sample(100) == (38.0, 57.0)


def test_same_frame_overwrites_not_appends():
    ps = ProjileSync(4, seed=False)
    ps.push(0, (1.0, 0.0))
    ps.push(0, (2.0, 0.0))
    assert ps.size() == 1 and ps.frames() == [0]
    assert ps.point_at(0) == (2.0, 0.0)
    for f in range(10):
        ps.push(f, (float(f), 0.0))
    frames, evicted = ps.frames(), ps.evicted_frames()
    for f in frames:
        ps.push(f, (-1.0, 0.0))
    assert ps.frames() == frames
    assert ps.evicted_frames() == evicted and ps.size() == 4
    assert all(p == (-1.0, 0.0) for _f, p in ps.items())


# ---------------------------------------------------------------------------
# 性能
# ---------------------------------------------------------------------------


def test_100k_push_under_600ms():
    ps = ProjileSync(64, seed=False)
    start = time.perf_counter()
    for f in range(100_000):
        ps.push(f, (math.sin(f * 0.01) * 100.0, math.cos(f * 0.013) * 100.0))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 600.0
    assert ps.size() == 64 and ps.newest() == 99_999


def test_100k_mixed_push_and_hit_under_600ms():
    ps = ProjileSync(64, seed=False)
    start = time.perf_counter()
    for f in range(100_000):
        ps.push(f, (math.sin(f * 0.01) * 100.0, math.cos(f * 0.013) * 100.0))
        if f % 10 == 0:
            ps.hit((0.0, 0.0), 5.0)
    assert (time.perf_counter() - start) * 1000.0 < 600.0


# ---------------------------------------------------------------------------
# 可区分的错误类型
# ---------------------------------------------------------------------------


def test_bad_frame_and_bad_radius_are_distinct():
    assert issubclass(InvalidFrameError, ValueError)
    assert issubclass(InvalidRadiusError, ValueError)
    assert not issubclass(InvalidFrameError, InvalidRadiusError)
    assert not issubclass(InvalidRadiusError, InvalidFrameError)
    assert InvalidFrameError.code == "invalid_frame"
    assert InvalidRadiusError.code == "invalid_radius"
    assert OutOfOrderFrameError.code == "out_of_order_frame"
    assert InvalidWindowError.code == "invalid_window"

    ps = ProjileSync(8)
    for bad in (-1, 2.5, "3", None, True):
        with pytest.raises(InvalidFrameError):
            ps.push(bad, (0.0, 0.0))
    for bad in (0, 0.0, -1.0, float("nan"), float("inf"), True, "x", None):
        with pytest.raises(InvalidRadiusError):
            ps.hit((0.0, 0.0), bad)


def test_bad_window_point_and_time():
    for bad in (0, -1, 1.5, "8", None, True):
        with pytest.raises(InvalidWindowError):
            ProjileSync(bad)
    with pytest.raises(InvalidWindowError):
        ProjileSync(-3)
    ps = ProjileSync(8)
    for bad in ((float("nan"), 0.0), (0.0, float("inf")), (0.0,), "ab", None,
                (True, 0.0)):
        with pytest.raises(InvalidPointError):
            ps.push(10, bad)
    with pytest.raises(InvalidPointError):
        ps.sample(float("nan"))


# ---------------------------------------------------------------------------
# 其它不变量
# ---------------------------------------------------------------------------


def test_push_copies_point_and_deterministic():
    ps = ProjileSync(4, seed=False)
    point = [1.0, 2.0]
    ps.push(0, point)
    point[0] = 99.0
    assert ps.point_at(0) == (1.0, 2.0)

    rng = random.Random(31)
    a, b = ProjileSync(9, seed=False), ProjileSync(9, seed=False)
    for f in range(50):
        p = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        a.push(f, p)
        b.push(f, p)
    for q in ((0.0, 0.0), (1.0, 1.0), (-3.0, 2.0)):
        assert a.hit(q, 1.0) == b.hit(q, 1.0)
    assert a.sample(42.5) == b.sample(42.5)
