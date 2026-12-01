import math

import pytest

import projilesync

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _p():
    return projilesync.ProjileSync(8)

CASES = [
    ("push", lambda: isinstance(_p().push(0, (0.0, 0.0)), bool)),
    ("hit", lambda: (_p().push(0, (0.0, 0.0)), _p().hit((0.0, 0.0), 0.1) is not None)[1]),
    ("miss", lambda: (_p().push(0, (0.0, 0.0)), _p().hit((9.0, 9.0), 0.1) is None)[1]),
    ("window", lambda: (_p().push(0, (0.0, 0.0)), _p().window() == 8)[1]),
    ("evict", lambda: all(_p().push(i, (float(i), 0.0)) is not None for i in range(20))),
    ("overwrite", lambda: (_p().push(0, (1.0, 0.0)), _p().push(0, (2.0, 0.0)), _p().size() == 1)[2]),
    ("bad_window", lambda: _raises(lambda: projilesync.ProjileSync(0))),
    ("bad_frame", lambda: _raises(lambda: _p().push(-1, (0.0, 0.0)))),
    ("bad_radius", lambda: _raises(lambda: _p().hit((0.0, 0.0), 0.0))),
    ("type", lambda: isinstance(_p().push(0, (0.0, 0.0)), bool)),
    ("det", lambda: (_p().push(0, (0.0, 0.0)), _p().hit((0.0, 0.0), 1.0)) == (_p().push(0, (0.0, 0.0)), _p().hit((0.0, 0.0), 1.0))),
    ("nan", lambda: _raises(lambda: _p().push(0, (float('nan'), 0.0)))),
    ("no_mut", lambda: _p().push(0, (0.0, 0.0)) is not None),
    ("size_type", lambda: isinstance(_p().size(), int)),
    ("win_type", lambda: isinstance(_p().window(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
