import math
import os
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rope import RopeTable


def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def _peak(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def _ref(arg):
    vec, positions, base = arg
    n = len(vec)
    out = []
    for pos in positions:
        for i in range(0, n, 2):
            theta = pos / (base ** (i / n))
            c = math.cos(theta)
            s = math.sin(theta)
            a = vec[i]
            b = vec[i + 1] if i + 1 < n else 0.0
            out.append(a * c - b * s)
            out.append(a * s + b * c)
    return out[:n * len(positions)]


CASES = [
    ("shape", lambda: isinstance(RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0)), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0)), _ref(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0))))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RopeTable().run(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0)), _ref(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0))))),
    ("prefix4", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RopeTable().run(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0))[:4], _ref(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0))[:4]))),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RopeTable().run(([1.0, 2.0], [1], 10000.0)), _ref(([1.0, 2.0], [1], 10000.0))))),
    ("empty_raises", lambda: _raises(lambda: RopeTable().run(([], [1], 10000.0)), ValueError)),
    ("type_raises", lambda: _raises(lambda: RopeTable().run('bad'), ValueError)),
    ("cost_small", lambda: (RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0)), RopeTable().cost())[1] <= 6),
    ("cost_med", lambda: (RopeTable().run(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0)), RopeTable().cost())[1] <= 1022),
    ("mem_small", lambda: _peak(lambda: RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0))) <= 524288),
    ("mem_med", lambda: _peak(lambda: RopeTable().run(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0))) <= 524288),
    ("deterministic", lambda: RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0)) == RopeTable().run(([1.0, 2.0, 3.0, 4.0], [1, 2], 10000.0))),
    ("big", lambda: (lambda o: all(abs(a - b) < 1e-9 for a, b in zip(o.run(([float(i % 17) for i in range(2000)], list(range(8)), 10000.0)), _ref(([float(i % 17) for i in range(2000)], list(range(8)), 10000.0)))))(RopeTable())),
    ("fuzz", lambda: (lambda o: all(abs(a - b) < 1e-12 for a, b in zip(o.run(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0)), _ref(([float(i % 9) for i in range(32)], [1, 2, 3, 4], 10000.0)))))(RopeTable())),
    ("invariant", lambda: abs(sum(v * v for v in RopeTable().run(([1.0, 2.0, 3.0, 4.0], [3], 10000.0))) - sum(v * v for v in [1.0, 2.0, 3.0, 4.0])) < 1e-9),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
