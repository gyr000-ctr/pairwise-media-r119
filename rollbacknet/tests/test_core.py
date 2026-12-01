import math

import pytest

import rollbacknet

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _r():
    return rollbacknet.RollbackNet(8)

CASES = [
    ("save", lambda: isinstance(_r().save(0, {'x': 0}), bool)),
    ("rollback", lambda: (_r().save(0, {'x': 0}), isinstance(_r().rollback(0), dict))[1]),
    ("window", lambda: (_r().save(0, {'x': 0}), _r().window() == 8)[1]),
    ("confirm", lambda: (_r().save(0, {'x': 0}), isinstance(_r().confirm(0), bool))[1]),
    ("oldest", lambda: (_r().save(0, {'x': 0}), _r().oldest() >= 0)[1]),
    ("bad_window", lambda: _raises(lambda: rollbacknet.RollbackNet(0))),
    ("bad_frame", lambda: _raises(lambda: _r().save(-1, {}))),
    ("bad_rollback", lambda: _raises(lambda: _r().rollback(99))),
    ("type", lambda: isinstance(_r().save(0, {'x': 0}), bool)),
    ("det", lambda: (_r().save(0, {'x': 0}), _r().window()) == (_r().save(0, {'x': 0}), _r().window())),
    ("no_mut", lambda: _r().save(0, {'x': 0}) is not None),
    ("win_type", lambda: (_r().save(0, {'x': 0}), isinstance(_r().window(), int))[1]),
    ("old_type", lambda: (_r().save(0, {'x': 0}), isinstance(_r().oldest(), int))[1]),
    ("conf_type", lambda: (_r().save(0, {'x': 0}), isinstance(_r().confirm(0), bool))[1]),
    ("size", lambda: (_r().save(0, {'x': 0}), isinstance(_r().size(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
