import math

import pytest

import replaylog

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _r():
    return replaylog.ReplayLog(3)

CASES = [
    ("record", lambda: isinstance(_r().record(0, {'hp': 1}), bool)),
    ("seek", lambda: (_r().record(0, {'hp': 1}), _r().seek(0) == {'hp': 1})[1]),
    ("length", lambda: (_r().record(0, {'hp': 1}), _r().length() >= 1)[1]),
    ("key", lambda: (_r().record(0, {'hp': 1}), isinstance(_r().keyframes(), list))[1]),
    ("truncate", lambda: (_r().record(0, {'hp': 1}), isinstance(_r().truncate(0), bool))[1]),
    ("bad_key", lambda: _raises(lambda: replaylog.ReplayLog(0))),
    ("bad_frame", lambda: _raises(lambda: _r().record(-1, {}))),
    ("bad_state", lambda: _raises(lambda: _r().record(0, None))),
    ("type", lambda: isinstance(_r().record(0, {'a': 1}), bool)),
    ("det", lambda: (_r().record(0, {'a': 1}), _r().length()) == (_r().record(0, {'a': 1}), _r().length())),
    ("no_mut", lambda: _r().record(0, {'a': 1}) is not None),
    ("len_type", lambda: (_r().record(0, {'a': 1}), isinstance(_r().length(), int))[1]),
    ("key_type", lambda: (_r().record(0, {'a': 1}), isinstance(_r().keyframes(), list))[1]),
    ("seek_type", lambda: (_r().record(0, {'a': 1}), isinstance(_r().seek(0), dict))[1]),
    ("frames", lambda: (_r().record(0, {'a': 1}), isinstance(_r().frames(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
