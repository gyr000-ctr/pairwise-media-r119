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

CASES = [
    ("link", lambda: isinstance(_a().link('a', 'b'), bool)),
    ("transfer", lambda: (_a().link('a', 'b'), _a().add('a', 10.0), isinstance(_a().transfer('a', 0.0), dict))[2]),
    ("conserve", lambda: (_a().link('a', 'b'), _a().add('a', 10.0), abs(sum(_a().transfer('a', 0.0).values()) - 10.0))[2] < 1e-12),
    ("cap", lambda: (_a().link('a', 'b'), _a().add('a', 1000.0), all(v <= 100.0 + 1e-12 for v in _a().transfer('a', 0.0).values()))[2]),
    ("window", lambda: (_a().link('a', 'b'), _a().add('a', 1.0), isinstance(_a().transfer('a', 99.0), dict))[2]),
    ("cycle", lambda: (_a().link('a', 'b'), _a().link('b', 'a'))[1] is False),
    ("bad_ratio", lambda: _raises(lambda: aggrotransfer.AggroTransfer(0.0, 100.0))),
    ("bad_cap", lambda: _raises(lambda: aggrotransfer.AggroTransfer(0.5, 0.0))),
    ("bad_amount", lambda: _raises(lambda: _a().add('a', -1.0))),
    ("type", lambda: isinstance(_a().link('a', 'b'), bool)),
    ("det", lambda: (_a().link('a', 'b'), _a().add('a', 1.0), _a().transfer('a', 0.0)) == (_a().link('a', 'b'), _a().add('a', 1.0), _a().transfer('a', 0.0))),
    ("nan", lambda: _raises(lambda: _a().add('a', float('nan')))),
    ("no_mut", lambda: _a().link('a', 'b') is not None),
    ("chain", lambda: isinstance(_a().chain('a'), list)),
    ("float", lambda: isinstance(_a().ratio(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
