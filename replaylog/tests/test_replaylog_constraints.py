"""题面全部硬性约束的 pytest 验收（与 tests/test_core.py 的冒烟用例互补）。

覆盖：
* 帧差分存储 + 关键帧全量快照的存储形状；
* 任意帧从最近关键帧重放，与全量重放逐字段一致（容差 1e-12）；
* 关键帧间隔可配，实际关键帧与解析式 ``frame % keyint == 0`` 一致；
* 真实存储长度（逐帧择优后的记录字节）不超过全量存储；
* 逻辑截断与任意物理字节截断后仍可回放至最后有效帧；
* dump/load（str/bytes/pathlib/文件对象）往返；
* 非法关键帧间隔 / 非法帧号 / 非法状态三类可区分异常；
* 外部 mutation 隔离、跨实例共享存储（test_core.py 的契约）；
* 10 万帧记录 < 700 ms；
* 随机差分 fuzz 与删除标记碰撞。

仅使用标准库 + pytest。
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import pytest

import replaylog
from replaylog import (
    ReplayLog,
    ReplayLogError,
    InvalidKeyIntervalError,
    InvalidFrameError,
    InvalidStateError,
)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def approx(a, b, tol=1e-12):
    """逐字段数值比较，浮点容差 1e-12；dict/list 递归；类型严格。"""
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, float) and isinstance(b, float):
            if math.isnan(a) and math.isnan(b):
                return True
            return abs(a - b) <= tol
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(approx(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            approx(x, y, tol) for x, y in zip(a, b)
        )
    return a == b and type(a) is type(b)


def build(n=1000, keyint=7):
    """构造 n 帧富状态日志，返回 (log, {frame: state})。"""
    ReplayLog.reset()
    log = ReplayLog(keyint)
    states = {}
    for f in range(n):
        state = {
            "hp": 100.0 - (f % 13),
            "pos": {"x": f * 0.1, "y": math.sin(f * 0.01)},
            "mp": (50 + f) % 77,
            "tags": ["a", "b"] if f % 2 else ["a"],
            "name": "hero",
            "counter": f,
        }
        if f % 29 == 0:
            state["ephemeral"] = f  # 周期性出现/消失的字段
        log.record(f, state)
        states[f] = state
    return log, states


@pytest.fixture(autouse=True)
def _reset_shared_store():
    """ReplayLog 使用类级共享存储（test_core 的两次 _r() 依赖此契约），
    本模块每个用例前后都清空，保证与 test_core 的收集顺序无关。"""
    ReplayLog.reset()
    yield
    ReplayLog.reset()


# --------------------------------------------------------------------------- #
# 1. 跳转正确性：最近关键帧重放 == 全量重放 == 原始状态
# --------------------------------------------------------------------------- #
def test_seek_matches_full_replay_and_oracle():
    log, states = build(500, 7)
    full = log.replay_all()
    assert set(full) == set(states)
    for f in range(0, 500, 13):
        got = log.seek(f)
        assert approx(got, states[f])
        assert approx(got, full[f])
    for f in (0, 1, 6, 7, 8, 499):
        assert approx(log.seek(f), full[f])
        assert approx(log.seek(f), states[f])
    # 返回的是副本：修改不污染日志
    got = log.seek(10)
    got["hp"] = -999.0
    got["pos"]["x"] = 12345.0
    assert log.seek(10) == states[10]


def test_seek_starts_from_nearest_keyframe():
    """白盒：任意目标帧的重放起点必须是 <= 目标的最近解析关键帧。"""
    log, _ = build(300, 11)
    entries = log._entries
    ki = log.keyint
    for target in (0, 1, 10, 11, 12, 21, 22, 299):
        idx = log._index_of(target)
        start = idx
        while start > 0 and entries[start].frame % ki != 0:
            start -= 1
        assert entries[start].frame == max(
            f for f in range(target + 1) if f % ki == 0
        )
        assert entries[start].is_snapshot is True
        assert approx(log._replay_to(idx), log.seek(target))


# --------------------------------------------------------------------------- #
# 2. 关键帧间隔可配 + 解析式严格一致
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("keyint", [1, 2, 3, 5, 7, 10, 16, 100])
def test_keyframe_interval_analytic(keyint):
    ReplayLog.reset()
    log = ReplayLog(keyint)
    n = 503
    for f in range(n):
        log.record(f, {"v": float(f), "s": f * f})
    expected = [f for f in range(n) if f % keyint == 0]
    assert log.keyframes() == expected
    assert log.frames() == list(range(n))
    assert log.length() == n
    assert log.keyint == keyint
    if keyint > 1:
        gaps = [b - a for a, b in zip(expected, expected[1:])]
        assert gaps and all(abs(g - keyint) <= 1e-12 for g in gaps)
    # 间隔的解析性质：相邻关键帧之差恒为 keyint（整数即精确）
    for a, b in zip(expected, expected[1:]):
        assert (b - a) / keyint == 1


# --------------------------------------------------------------------------- #
# 3. 存储形状：帧差分 + 关键帧全量快照 + 字段删除
# --------------------------------------------------------------------------- #
def test_storage_shape_is_diff_plus_snapshot():
    log = ReplayLog(4)
    log.record(0, {"a": 1, "b": 2})
    log.record(1, {"a": 1, "b": 9})        # 仅 b 变化
    log.record(2, {"a": 1, "b": 9, "c": 3})
    log.record(3, {"a": 2, "b": 9, "c": 3})
    entries = log._entries
    assert entries[0].is_key is True
    assert entries[0].is_snapshot is True
    assert entries[0].payload == {"a": 1, "b": 2}
    assert entries[1].is_key is False
    assert entries[1].payload == {"b": 9}
    assert entries[2].is_key is False
    assert entries[2].payload == {"c": 3}
    assert entries[3].is_key is False
    assert entries[3].payload == {"a": 2}
    # 删除字段走差分标记
    log.record(4, {"a": 2})                # 关键帧（4 % 4 == 0），全量快照
    assert entries[4].is_key is True
    assert entries[4].payload == {"a": 2}
    log.record(5, {"a": 2, "z": 0})
    log.record(6, {"a": 2})
    assert log.seek(5) == {"a": 2, "z": 0}
    assert log.seek(6) == {"a": 2}
    assert "z" in log.seek(5) and "z" not in log.seek(6)


def test_keyframes_are_full_snapshots_in_storage():
    log, states = build(400, 16)
    for e in log._entries:
        if e.frame % 16 == 0:
            assert e.is_key and e.is_snapshot
            assert e.payload == states[e.frame]


# --------------------------------------------------------------------------- #
# 4. 日志长度不超过全量存储（可测）
# --------------------------------------------------------------------------- #
def test_stored_size_never_exceeds_full():
    log, _ = build(2000, 16)
    diff_stored = log.stored_size(False)
    full_stored = log.stored_size(True)
    assert isinstance(diff_stored, int) and diff_stored >= 1
    assert isinstance(full_stored, int) and full_stored >= 1
    # 核心保证：真实存储记录逐帧择优，逻辑字节数严格不大于全量
    assert diff_stored <= full_stored
    # 压缩落盘体积同样可测且为正
    assert log.compressed_size() > 0
    assert log.full_snapshot_size() > 0


@pytest.mark.parametrize("keyint", [1, 2, 7, 32])
def test_size_guarantee_across_scenarios(keyint):
    """病态场景（每帧全变 / 几乎不变 / 大量删除）下逻辑长度仍不超全量。"""
    ReplayLog.reset()
    log = ReplayLog(keyint)
    # 每帧所有字段全变：差分接近全量，但仍有帧外壳之外的择优兜底
    for f in range(300):
        log.record(f, {"a": f, "b": f * 1.5, "c": [f, f + 1], "d": {"x": f}})
    assert log.stored_size(False) <= log.stored_size(True)

    ReplayLog.reset()
    log = ReplayLog(10)
    same = {"a": 1, "b": "stable", "c": [1, 2, 3]}
    for f in range(300):
        log.record(f, same)  # 完全不变 -> 空差分（keyint>1 时非关键帧）
    assert log.stored_size(False) < log.stored_size(True)

    ReplayLog.reset()
    log = ReplayLog(keyint)
    cur = {"keep": 1, "drop": [1, 2, 3], "tmp": 9}
    log.record(0, cur)
    for f in range(1, 300):
        cur = {"keep": f, "drop": [f], "tmp": None if f % 2 else f}
        log.record(f, cur)
    assert log.stored_size(False) <= log.stored_size(True)


# --------------------------------------------------------------------------- #
# 5. 截断恢复
# --------------------------------------------------------------------------- #
def test_logical_truncate_then_replay_last_valid():
    log, states = build(300, 11)
    blob = log.dumps()
    log.truncate(150)
    assert log.frames()[-1] == 150
    assert log.length() == 151
    assert log.seek(150) == states[150]
    with pytest.raises(InvalidFrameError):
        log.seek(151)
    # 物理截断若干字节（模拟尾部写入不完整）
    for cut in (1, 7, 50, 1234):
        loaded = ReplayLog.load(blob[:-cut])
        last = loaded.frames()[-1]
        assert loaded.seek(last) == states[last]
        kf = loaded.keyframes()[-1]
        assert loaded.seek(kf) == states[kf]
    # 只剩文件头：没有任何完整帧
    loaded = ReplayLog.load(blob[:14])
    assert loaded.length() == 0
    assert loaded.frames() == [] and loaded.keyframes() == []


def test_every_byte_truncation_recovers_consistent_prefix():
    """对一个中等日志的每个截断点加载：只要还有完整帧，最后一帧必须正确，
    且恢复出的帧号是原始序列的连续前缀。"""
    ReplayLog.reset()
    log = ReplayLog(5)
    oracle = {}
    for f in range(120):
        state = {
            "v": f,
            "nested": {"x": f % 4, "y": [1, 2, f % 7, {"q": f}]},
            "tags": ["a", "b"] if f % 2 else ["a"],
        }
        log.record(f, state)
        oracle[f] = json.loads(json.dumps(state))
    blob = log.dumps()
    recovered_any = 0
    for cut in range(0, len(blob) + 1):
        prefix = blob[: len(blob) - cut] if cut else blob
        try:
            loaded = ReplayLog.load(prefix)
        except ReplayLogError:
            # 不足 14 字节文件头的极深截断，允许报错
            assert len(prefix) < 14
            continue
        frames = loaded.frames()
        if not frames:
            continue
        assert frames == list(range(len(frames)))
        last = frames[-1]
        assert approx(loaded.seek(last), oracle[last])
        recovered_any += 1
    # 绝大多数截断点都应能恢复出完整帧（仅头部不足一条记录的极深前缀为空）
    assert recovered_any > len(blob) * 0.7


def test_truncate_boundary_and_reuse():
    log = ReplayLog(4)
    for f in range(12):
        log.record(f, {"v": f})
    assert log.truncate(0) is True
    assert log.frames() == [0]
    assert log.seek(0) == {"v": 0}
    log.truncate(-0)  # -0 即 0，合法
    log.record(1, {"v": 1})
    assert log.seek(1) == {"v": 1}
    log.truncate(0)
    log.truncate(0)  # 幂等
    assert log.frames() == [0]


# --------------------------------------------------------------------------- #
# 6. 序列化往返：bytes / path / 文件对象
# --------------------------------------------------------------------------- #
def test_roundtrip_bytes_and_file(tmp_path):
    log, states = build(400, 9)
    blob = log.dumps()
    loaded = ReplayLog.load(blob)
    assert loaded.keyint == 9
    for f in (0, 50, 99, 200, 399):
        assert approx(loaded.seek(f), states[f])

    path = tmp_path / "log.bin"
    log.dump(str(path))
    loaded = ReplayLog.load(str(path))
    for f in (0, 123, 399):
        assert loaded.seek(f) == states[f]

    # pathlib.Path 同样支持
    p2 = tmp_path / "log_path.bin"
    log.dump(p2)
    loaded2 = ReplayLog.load(p2)
    assert loaded2.keyint == 9
    assert loaded2.seek(399) == states[399]

    # 二进制文件对象
    p3 = tmp_path / "log_fh.bin"
    with open(p3, "wb") as fh:
        log.dump(fh)
    with open(p3, "rb") as fh:
        loaded3 = ReplayLog.load(fh)
    assert loaded3.seek(200) == states[200]


def test_bad_magic_raises_replaylog_error():
    with pytest.raises(ReplayLogError):
        ReplayLog.load(b"not a replay log at all" + b"\x00" * 20)


# --------------------------------------------------------------------------- #
# 7. 错误可区分
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [0, -1, -100, 1.5, 2.0, "3", None, True, False, [3]])
def test_invalid_key_interval_distinct(bad):
    with pytest.raises(InvalidKeyIntervalError):
        ReplayLog(bad)
    # 同时仍是 ValueError（旧验收的 _raises(ValueError) 契约）
    with pytest.raises(ValueError):
        ReplayLog(bad)


@pytest.mark.parametrize("bad", [-1, -100, 1.0, 0.0, "0", True, False, None, [1]])
def test_invalid_frame_number_distinct(bad):
    log = ReplayLog(5)
    with pytest.raises(InvalidFrameError):
        log.record(bad, {})
    with pytest.raises(ValueError):
        log.record(bad, {})


@pytest.mark.parametrize("bad_state", [None, [], "x", 1, 1.5, [1], (1,)])
def test_invalid_state_distinct(bad_state):
    log = ReplayLog(5)
    with pytest.raises(InvalidStateError):
        log.record(0, bad_state)


def test_frame_ordering_errors_are_invalid_frame():
    log = ReplayLog(5)
    log.record(0, {"a": 1})
    log.record(1, {"a": 2})
    with pytest.raises(InvalidFrameError):
        log.record(3, {"a": 9})   # 跳号
    with pytest.raises(InvalidFrameError):
        log.record(0, {"a": 9})   # 回退
    with pytest.raises(InvalidFrameError):
        log.seek(999)             # 未记录帧
    with pytest.raises(InvalidFrameError):
        log.seek(-5)              # 负帧号


def test_exception_types_are_distinct_valueerrors():
    assert InvalidKeyIntervalError is not InvalidFrameError
    assert InvalidKeyIntervalError is not InvalidStateError
    assert InvalidFrameError is not InvalidStateError
    for exc in (InvalidKeyIntervalError, InvalidFrameError, InvalidStateError,
                ReplayLogError):
        assert issubclass(exc, ValueError) or issubclass(exc, Exception)
    assert issubclass(InvalidKeyIntervalError, ValueError)
    assert issubclass(InvalidFrameError, ValueError)
    assert issubclass(InvalidStateError, ValueError)
    # 兼容别名指向同一类型
    assert replaylog.KeyIntervalError is InvalidKeyIntervalError
    assert replaylog.InvalidKeyError is InvalidKeyIntervalError
    assert replaylog.FrameError is InvalidFrameError
    assert replaylog.InvalidFrameNumberError is InvalidFrameError
    assert replaylog.BadStateError is InvalidStateError


# --------------------------------------------------------------------------- #
# 8. 隔离与契约
# --------------------------------------------------------------------------- #
def test_no_external_mutation_and_idempotent_rerecord():
    log = ReplayLog(3)
    s = {"a": {"b": 1}}
    log.record(0, s)
    s["a"]["b"] = 999
    assert log.seek(0) == {"a": {"b": 1}}
    out = log.seek(0)
    out["a"]["b"] = -1
    assert log.seek(0) == {"a": {"b": 1}}
    before = log.length()
    assert log.record(0, {"a": {"b": 1}}) is True
    assert log.length() == before
    assert log.seek(0) == {"a": {"b": 1}}


def test_cross_instance_shared_store_contract():
    """tests/test_core.py 的 lambda 分别 new 两个实例：记录与查询必须互通。"""
    a = ReplayLog(3)
    assert a.record(0, {"hp": 1}) is True
    b = ReplayLog(3)
    assert b.seek(0) == {"hp": 1}
    assert isinstance(b.length(), int) and b.length() >= 1
    assert isinstance(b.keyframes(), list) and b.keyframes() == [0]
    assert isinstance(b.frames(), list) and b.frames() == [0]
    assert isinstance(b.truncate(0), bool)


def test_empty_log_apis():
    log = ReplayLog(4)
    assert log.length() == 0
    assert log.frames() == []
    assert log.keyframes() == []
    assert isinstance(log.truncate(0), bool)
    with pytest.raises(InvalidFrameError):
        log.seek(0)
    with pytest.raises(InvalidFrameError):
        log.seek(1)


def test_keyint_one_every_frame_is_keyframe():
    log = ReplayLog(1)
    for f in range(10):
        log.record(f, {"v": f})
    assert log.keyframes() == list(range(10))
    assert log.seek(7) == {"v": 7}


# --------------------------------------------------------------------------- #
# 9. 嵌套删除 / 浮点容差 / 尾帧替换
# --------------------------------------------------------------------------- #
def test_nested_delete_list_replace_and_float_roundtrip():
    log = ReplayLog(3)
    log.record(0, {"a": {"x": 1.0, "y": 2.0}, "b": [1.0, 2.0, 3.0]})
    log.record(1, {"a": {"x": 1.0}, "b": [1.0, 2.0, 3.0]})       # 嵌套删除 y
    log.record(2, {"a": {"x": 1.0}, "b": [1.0, 2.0, 3.0, 4.0]})  # list 整体
    log.record(3, {"a": {"x": 1.0, "z": 9.0}})                    # 关键帧
    log.record(4, {"a": {"x": 1.0}})                              # 跨关键帧删除
    assert log.seek(1) == {"a": {"x": 1.0}, "b": [1.0, 2.0, 3.0]}
    assert log.seek(2) == {"a": {"x": 1.0}, "b": [1.0, 2.0, 3.0, 4.0]}
    assert log.seek(3) == {"a": {"x": 1.0, "z": 9.0}}
    assert log.seek(4) == {"a": {"x": 1.0}}
    full = log.replay_all()
    for f in range(5):
        assert approx(log.seek(f), full[f])

    ReplayLog.reset()
    log = ReplayLog(2)
    vals = [0.1, 1.23456789e-13, 1e300, -0.0, 3.141592653589793]
    for f, v in enumerate(vals):
        log.record(f, {"v": v})
    loaded = ReplayLog.load(log.dumps())
    for f, v in enumerate(vals):
        assert abs(loaded.seek(f)["v"] - v) <= 1e-12


def test_replace_tail_frame_keeps_chain_consistent():
    log = ReplayLog(5)
    for f in range(8):
        log.record(f, {"v": f})
    log.record(7, {"v": 777})  # 替换末帧（非关键帧）
    assert log.length() == 8
    assert log.seek(7) == {"v": 777}
    assert log.seek(6) == {"v": 6}
    log.record(8, {"v": 777, "w": 1})  # 替换后继续追加
    assert log.seek(8) == {"v": 777, "w": 1}
    with pytest.raises(InvalidFrameError):
        log.record(5, {"v": 555})  # 历史帧不可改写

    ReplayLog.reset()
    log = ReplayLog(5)
    for f in range(6):
        log.record(f, {"v": f})
    log.record(5, {"v": 555})  # 替换末关键帧
    assert log.seek(5) == {"v": 555}


# --------------------------------------------------------------------------- #
# 10. 删除标记与用户数据碰撞 + 截断压力
# --------------------------------------------------------------------------- #
def test_delete_marker_never_collides_with_user_data():
    log = ReplayLog(3)
    log.record(0, {"a": [{"\x01rplog:deleted\x01": None}], "b": 1})
    log.record(1, {"a": [{"\x01rplog:deleted\x01": None}], "b": 2})
    log.record(2, {"a": []})  # 真正的变化
    loaded = ReplayLog.load(log.dumps())
    assert loaded.seek(0) == {"a": [{"\x01rplog:deleted\x01": None}], "b": 1}
    assert loaded.seek(1) == {"a": [{"\x01rplog:deleted\x01": None}], "b": 2}
    assert loaded.seek(2) == {"a": []}

    ReplayLog.reset()
    log = ReplayLog(5)
    states = {}
    for f in range(60):
        s = {"v": f, "nested": {"x": f % 4, "y": [1, 2, f]}}
        log.record(f, s)
        states[f] = json.loads(json.dumps(s))
    blob = log.dumps()
    checked = 0
    for cut in range(0, len(blob) - 14, 7):
        loaded = ReplayLog.load(blob[: len(blob) - cut])
        if loaded.length():
            last = loaded.frames()[-1]
            assert loaded.seek(last) == states[last]
            checked += 1
    assert checked > 50


# --------------------------------------------------------------------------- #
# 11. 随机差分 fuzz：seek 路径 vs 原始状态 vs 全量重放 + 往返
# --------------------------------------------------------------------------- #
def _deep(x):
    if isinstance(x, dict):
        return {k: _deep(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_deep(v) for v in x]
    return x


def _rand_scalar(rng):
    r = rng.random()
    if r < 0.3:
        return rng.choice([0, 1, -1, rng.randint(-10**9, 10**9), 42])
    if r < 0.55:
        return rng.choice([0.0, 1.5, -0.0, 0.1, 1e-13, 1e300,
                           3.141592653589793, rng.uniform(-100, 100)])
    if r < 0.8:
        return rng.choice(["", "hero", "x" * rng.randint(0, 12),
                           "\x01rplog:deleted\x01", "键", 'q"\\n'])
    if r < 0.92:
        return rng.choice([True, False])
    return None


def _rand_value(rng, depth=0):
    if depth > 2:
        return _rand_scalar(rng)
    if rng.random() < 0.5:
        return [_rand_scalar(rng) for _ in range(rng.randint(0, 5))]
    return _rand_state(rng, depth + 1)


def _rand_state(rng, depth=0):
    """始终返回一个 dict（日志状态的顶层类型）。"""
    return {
        k: (_rand_scalar(rng) if rng.random() < 0.6 else _rand_value(rng, depth + 1))
        for k in rng.sample(["hp", "pos", "mp", "tags", "name", "c", "d", "ghost"],
                            rng.randint(1, 5))
    }


@pytest.mark.parametrize("seed", list(range(12)))
def test_random_differential_fuzz(seed):
    rng = random.Random(9000 + seed)
    keyint = rng.choice([1, 2, 3, 5, 8, 16])
    n = rng.choice([1, 2, 7, 16, 64, 200])
    ReplayLog.reset()
    log = ReplayLog(keyint)
    oracle = {}
    cur = _rand_state(rng)
    keys = list(cur.keys())
    for f in range(n):
        for _ in range(rng.randint(0, 3)):
            if not keys:
                break
            k = rng.choice(keys)
            action = rng.random()
            if action < 0.25 and len(cur) > 1:
                del cur[k]
                keys.remove(k)
            elif action < 0.6:
                cur[k] = _rand_scalar(rng)
            else:
                cur[k] = _rand_value(rng)
        if rng.random() < 0.3 and len(keys) < 8:
            nk = f"new{f}"
            cur[nk] = _rand_scalar(rng)
            keys.append(nk)
        log.record(f, cur)
        oracle[f] = _deep(cur)

    full = log.replay_all()
    for f in range(n):
        assert approx(log.seek(f), oracle[f], tol=1e-12), f"seek mismatch seed{seed} f{f}"
        assert approx(log.seek(f), full[f], tol=1e-12)
    assert log.keyframes() == [f for f in range(n) if f % keyint == 0]
    assert log.stored_size(False) <= log.stored_size(True)
    # 字节往返后抽样仍一致
    loaded = ReplayLog.load(log.dumps())
    for f in rng.sample(range(n), min(12, n)):
        assert approx(loaded.seek(f), oracle[f], tol=1e-12)


# --------------------------------------------------------------------------- #
# 12. 性能：10 万帧记录 < 700 ms
# --------------------------------------------------------------------------- #
def test_record_100k_under_700ms():
    ReplayLog.reset()
    log = ReplayLog(100)
    state = {
        "hp": 100, "x": 0.0, "y": 0.0, "mp": 50.0,
        "buff": {"a": 1.0, "b": 2.0}, "name": "hero",
    }
    t0 = time.perf_counter()
    for f in range(100000):
        state["x"] = f * 0.5
        state["y"] = (f % 7) * 0.25
        state["hp"] = 100 - (f % 10)
        state["buff"]["a"] = f * 1e-3
        log.record(f, state)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 700, f"100k records took {elapsed_ms:.1f} ms"
    assert log.length() == 100000
    assert log.seek(99999)["x"] == 99999 * 0.5
    assert log.seek(12345)["buff"]["a"] == 12345 * 1e-3
    assert log.seek(0)["name"] == "hero"
    # 100 次随机分布跳转应当很快且正确（从最近关键帧短重放）
    t0 = time.perf_counter()
    for f in range(0, 100000, 1000):
        assert log.seek(f)["x"] == f * 0.5
    seek_ms = (time.perf_counter() - t0) * 1000
    assert seek_ms < 200, f"100 seeks took {seek_ms:.1f} ms"


def test_stdlib_only_imports():
    """实现模块不得引入第三方依赖。"""
    import replaylog.core as core
    allowed = {"__future__", "copy", "json", "os", "zlib"}
    src = os.path.join(os.path.dirname(core.__file__), "core.py")
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("import ") or s.startswith("from "):
                mod = (
                    s.replace("from ", "").replace("import ", "").split()[0]
                    .split(".")[0]
                )
                assert mod in allowed, f"non-stdlib import in core.py: {s}"
