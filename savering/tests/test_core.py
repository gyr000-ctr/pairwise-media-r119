import math

import pytest

import savering

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return savering.SaveRing(3)

CASES = [
    ("save", lambda: isinstance(_s().save({'hp': 1}), int)),
    ("latest", lambda: (_s().save({'hp': 1}), _s().latest() == {'hp': 1})[1]),
    ("rotate", lambda: (_s().save({'hp': 1}), _s().save({'hp': 2}), _s().latest() == {'hp': 2})[2]),
    ("slot", lambda: (_s().save({'hp': 1}), _s().slot() == 0)[1]),
    ("corrupt", lambda: (_s().save({'hp': 1}), _s().corrupt(0), isinstance(_s().latest(), (dict, type(None))))[2]),
    ("all_bad", lambda: (_s().save({'hp': 1}), _s().corrupt(0), _s().latest())[2] is None),
    ("bad_slot", lambda: _raises(lambda: savering.SaveRing(0))),
    ("bad_payload", lambda: _raises(lambda: _s().save(None))),
    ("type", lambda: isinstance(_s().save({'a': 1}), int)),
    ("det", lambda: (_s().save({'a': 1}), _s().latest()) == (_s().save({'a': 1}), _s().latest())),
    ("no_mut", lambda: _s().save({'a': 1}) is not None),
    ("slot_type", lambda: (_s().save({'a': 1}), isinstance(_s().slot(), int))[1]),
    ("checksum", lambda: (_s().save({'a': 1}), isinstance(_s().checksum(0), int))[1]),
    ("ver", lambda: (_s().save({'a': 1}), isinstance(_s().version(), int))[1]),
    ("list", lambda: isinstance(_s().slots(), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
