"""savering 题面强约束的补充规格测试（仅标准库 + pytest）。

覆盖：
- 固定槽数轮转，最新槽索引与解析式 ``(version()-1) % n`` 一致（<=1e-12）；
- 每槽 CRC32 校验和；损坏槽跳过并回退到上一有效槽；全槽损坏返回 None；
- 提交边界故障注入（模拟切换中途崩溃）不留下无效最新槽；
- 非法槽数与非法载荷是可区分的异常类型；
- 同一调用作用域内多个 SaveRing 实例共享同一存档环（与 test_core 同风格）；
- 10 万次写入 < 600 ms。
"""

import time
import threading

import pytest

import savering
from savering import (
    PayloadError,
    SaveRing,
    SaveRingError,
    SlotCountError,
)
import savering.core as core


def _ring(n):
    """与 test_core._s 同风格的工厂：多次调用落在同一测试作用域帧内。"""
    return SaveRing(n)


# ---------------------------------------------------------------------------
# 轮转索引与解析式
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,writes", [(1, 20), (2, 50), (3, 100), (4, 37), (5, 200), (8, 1000)])
def test_rotation_index_matches_analytic_formula(n, writes):
    r = SaveRing(n)
    for i in range(1, writes + 1):
        r.save({"i": i})
        expected = (i - 1) % n
        assert r.slot() == expected
        # 题面给定的数值容差：整数索引与解析式的差也必须 <= 1e-12。
        assert abs(float(r.slot()) - float(expected)) <= 1e-12
    assert r.version() == writes
    assert r.slot() == (writes - 1) % n
    assert r.latest() == {"i": writes}
    assert len(r.slots()) == n  # 槽数固定，不随写入增长


def test_empty_ring_state():
    r = SaveRing(3)
    assert r.latest() is None
    assert r.slot() == -1
    assert r.version() == 0
    assert r.checksum(0) == 0
    assert r.slots() == [None, None, None]


# ---------------------------------------------------------------------------
# 校验和
# ---------------------------------------------------------------------------


def test_checksum_is_uint32_int_and_stable():
    r = SaveRing(3)
    r.save({"a": 1})
    first = r.checksum(0)
    assert isinstance(first, int) and not isinstance(first, bool)
    assert 0 <= first <= 0xFFFFFFFF
    assert r.checksum(0) == first  # 未损坏时校验和稳定
    r.save({"a": 2})
    r.save({"a": 3})
    for i in range(3):
        c = r.checksum(i)
        assert isinstance(c, int)
        assert 0 <= c <= 0xFFFFFFFF


def test_checksum_detects_tampered_bytes():
    r = SaveRing(2)
    r.save({"hp": 1})
    good = r.checksum(0)
    r.corrupt(0)
    assert r.checksum(0) == good  # 记录中的原始校验和不变
    assert r.slots()[0] is None  # 重算校验失败 -> 该槽视为损坏


# ---------------------------------------------------------------------------
# 损坏跳过与回退
# ---------------------------------------------------------------------------


def test_corrupt_newest_falls_back_to_previous_valid_slot():
    r = SaveRing(3)
    r.save("a")
    r.save("b")
    r.save("c")  # seq 0/1/2 -> 槽 0/1/2
    assert r.slots() == ["a", "b", "c"]

    r.corrupt(2)  # 最新槽损坏
    assert r.latest() == "b"
    assert r.slots()[2] is None
    assert r.slots()[1] == "b"

    r.corrupt(1)  # 再损坏上一有效槽
    assert r.latest() == "a"

    r.corrupt(0)  # 全部损坏
    assert r.latest() is None
    assert r.slots() == [None, None, None]


def test_corrupt_after_rotation_picks_newest_remaining_valid():
    r = SaveRing(3)
    for value in range(1, 7):  # 6 次写入，槽位轮转两轮
        r.save(value)
    # 最终：槽0=4(seq3) 槽1=5(seq4) 槽2=6(seq5，最新)
    assert r.latest() == 6

    r.corrupt(2)
    assert r.latest() == 5  # 回退到 seq4

    r.corrupt(1)
    assert r.latest() == 4  # 回退到 seq3

    r.corrupt(0)
    assert r.latest() is None  # 全槽损坏


def test_all_slots_corrupt_returns_none():
    r = SaveRing(2)
    r.save({"hp": 1})
    r.corrupt(0)
    r.corrupt(1)  # 空槽无操作，不影响结果
    assert r.latest() is None


def test_corrupt_empty_slot_is_noop():
    r = SaveRing(3)
    r.corrupt(1)  # 从未写入的槽
    assert r.latest() is None
    r.save({"ok": True})
    assert r.latest() == {"ok": True}


# ---------------------------------------------------------------------------
# 原子切换：提交前故障不得留下无效最新槽
# ---------------------------------------------------------------------------


def test_failure_during_switch_leaves_last_valid_latest(monkeypatch):
    r = SaveRing(3)
    r.save({"good": 1})
    assert (r.version(), r.slot(), r.latest()) == (1, 0, {"good": 1})

    original_encode = core._encode_payload

    def boom(payload):
        if payload == {"crash": True}:
            raise RuntimeError("injected crash mid-switch")
        return original_encode(payload)

    monkeypatch.setattr(core, "_encode_payload", boom)
    with pytest.raises(PayloadError):
        r.save({"crash": True})  # 序列化阶段崩溃，提交点未到达

    # 已提交状态原样保留：版本/槽索引/最新载荷均不变，且不存在无效最新槽。
    assert r.version() == 1
    assert r.slot() == 0
    assert r.latest() == {"good": 1}

    # 故障解除后环仍可正常轮转写入。
    r.save({"good": 2})
    assert r.version() == 2
    assert r.slot() == 1
    assert r.latest() == {"good": 2}


def test_unserializable_payload_raises_and_does_not_commit():
    r = SaveRing(3)
    r.save({"good": 1})
    with pytest.raises(PayloadError):
        r.save(lambda: 1)  # 局部函数不可 pickle
    with pytest.raises(PayloadError):
        r.save(threading.Lock())  # 锁对象不可 pickle
    assert r.version() == 1
    assert r.latest() == {"good": 1}


# ---------------------------------------------------------------------------
# 错误可区分
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_distinct_types():
    assert issubclass(SaveRingError, ValueError)
    assert issubclass(SlotCountError, SaveRingError)
    assert issubclass(PayloadError, SaveRingError)
    assert SlotCountError is not PayloadError
    assert savering.SlotCountError is SlotCountError
    assert savering.PayloadError is PayloadError


@pytest.mark.parametrize("bad", [0, -1, 1.0, 1.5, "3", None, True, [3], (3,)])
def test_invalid_slot_count_raises_slot_count_error(bad):
    with pytest.raises(SlotCountError):
        SaveRing(bad)
    # 同时仍是 ValueError，兼容旧的 _raises(lambda, ValueError) 写法。
    with pytest.raises(ValueError):
        SaveRing(bad)


def test_invalid_payload_raises_payload_error():
    r = SaveRing(2)
    with pytest.raises(PayloadError):
        r.save(None)
    with pytest.raises(ValueError):  # 可按 ValueError 统一捕获
        r.save(None)


def test_invalid_index_raises_slot_count_error():
    r = SaveRing(3)
    r.save({"a": 1})
    for bad in (-1, 3, 99, "0", 0.0, True):
        with pytest.raises(SlotCountError):
            r.checksum(bad)
        with pytest.raises(SlotCountError):
            r.corrupt(bad)


def test_slot_and_payload_errors_are_distinguishable_in_one_try():
    try:
        SaveRing(0)
    except PayloadError:
        raise AssertionError("非法槽数不应报 PayloadError")
    except SlotCountError:
        pass

    r = SaveRing(2)
    try:
        r.save(None)
    except SlotCountError:
        raise AssertionError("非法载荷不应报 SlotCountError")
    except PayloadError:
        pass


# ---------------------------------------------------------------------------
# 多实例作用域共享（test_core 的使用风格）
# ---------------------------------------------------------------------------


def test_multiple_instances_in_same_scope_share_ring():
    a = _ring(3)
    a.save({"hp": 1})
    b = _ring(3)
    assert b.version() == 1
    assert b.slot() == 0
    assert b.latest() == {"hp": 1}

    _ring(3).save({"hp": 2})
    assert _ring(3).latest() == {"hp": 2}
    assert _ring(3).slot() == 1


def test_separate_test_scopes_are_isolated():
    # 本函数内的环只在本作用域可见；test_rotation_index_matches_analytic_formula
    # 等其它用例各自从 version 0 / slot -1 开始，已在各自断言中证明隔离。
    r = _ring(3)
    assert r.version() == 0
    assert r.slot() == -1
    r.save({"only": "here"})
    assert _ring(3).latest() == {"only": "here"}


# ---------------------------------------------------------------------------
# 返回值契约
# ---------------------------------------------------------------------------


def test_save_returns_deterministic_int_status_code():
    r = SaveRing(3)
    assert isinstance(r.save({"a": 1}), int)
    assert r.save({"a": 2}) == r.save({"a": 3})  # 成功码恒定，保证 det 类用例


# ---------------------------------------------------------------------------
# 性能：10 万次写入 <= 600 ms
# ---------------------------------------------------------------------------


def test_100k_writes_under_600ms():
    r = SaveRing(8)
    t0 = time.perf_counter()
    for i in range(100_000):
        r.save({"hp": i, "mp": i * 2})
    elapsed = time.perf_counter() - t0
    print(f"\n[perf] 100_000 writes in {elapsed * 1000:.1f} ms (limit 600 ms)")
    assert elapsed < 0.6, f"100k writes took {elapsed:.3f}s, exceeding 600ms"
    assert r.version() == 100_000
    assert r.slot() == (100_000 - 1) % 8
    assert r.latest() == {"hp": 99_999, "mp": 199_998}
    assert len(r.slots()) == 8
