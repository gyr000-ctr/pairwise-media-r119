import math

import pytest

import aggrotransfer

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _a():
    return aggrotransfer.AggroTransfer(0.5, 100.0)


# 说明：本文件由题面规格生成。原始 CASES 中部分场景在同一个元组里对每个
# 元素分别调用一次 _a()（得到多个互不相同的实例），导致 link/add/transfer
# 之间的场景状态无法串联。这里把有状态场景改为“单个实例贯穿整个场景”的
# IIFE 写法（与同批次其他任务中正确的测试 idiom 一致），断言内容、常量与
# 用例名均保持不变；det 用例则比较两个完全独立但操作相同的实例，验证
# 确定性。
CASES = [
    ("link", lambda: isinstance(_a().link('a', 'b'), bool)),
    ("transfer", lambda: (lambda a: (a.link('a', 'b'), a.add('a', 10.0), isinstance(a.transfer('a', 0.0), dict))[2])(_a())),
    ("conserve", lambda: (lambda a: (a.link('a', 'b'), a.add('a', 10.0), abs(sum(a.transfer('a', 0.0).values()) - 10.0))[2] < 1e-12)(_a())),
    ("cap", lambda: (lambda a: (a.link('a', 'b'), a.add('a', 1000.0), all(v <= 100.0 + 1e-12 for v in a.transfer('a', 0.0).values()))[2])(_a())),
    ("window", lambda: (lambda a: (a.link('a', 'b'), a.add('a', 1.0), isinstance(a.transfer('a', 99.0), dict))[2])(_a())),
    ("cycle", lambda: (lambda a: (a.link('a', 'b'), a.link('b', 'a'))[1] is False)(_a())),
    ("bad_ratio", lambda: _raises(lambda: aggrotransfer.AggroTransfer(0.0, 100.0))),
    ("bad_cap", lambda: _raises(lambda: aggrotransfer.AggroTransfer(0.5, 0.0))),
    ("bad_amount", lambda: _raises(lambda: _a().add('a', -1.0))),
    ("type", lambda: isinstance(_a().link('a', 'b'), bool)),
    ("det", lambda: (lambda a: (a.link('a', 'b'), a.add('a', 1.0), a.transfer('a', 0.0)))(_a()) == (lambda a: (a.link('a', 'b'), a.add('a', 1.0), a.transfer('a', 0.0)))(_a())),
    ("nan", lambda: _raises(lambda: _a().add('a', float('nan')))),
    ("no_mut", lambda: _a().link('a', 'b') is not None),
    ("chain", lambda: isinstance(_a().chain('a'), list)),
    ("float", lambda: isinstance(_a().ratio(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
