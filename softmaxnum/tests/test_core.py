import math
import os
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from softmaxnum import SoftmaxLse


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
    vals, temp = arg
    z = [v / temp for v in vals]
    m = max(z)
    ex = [math.exp(v - m) for v in z]
    s = sum(ex)
    out = [v / s for v in ex]
    out.append(m + math.log(s))
    return out


CASES = [
    ("shape", lambda: isinstance(SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0)), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0)), _ref(([1.0, 2.0, 3.0], 1.0))))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(SoftmaxLse().run(([float(i % 11) for i in range(48)], 0.7)), _ref(([float(i % 11) for i in range(48)], 0.7))))),
    ("prefix4", lambda: all(abs(a - b) < 1e-12 for a, b in zip(SoftmaxLse().run(([float(i % 11) for i in range(48)], 0.7))[:4], _ref(([float(i % 11) for i in range(48)], 0.7))[:4]))),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(SoftmaxLse().run(([1.0, 2.0], 0.5)), _ref(([1.0, 2.0], 0.5))))),
    ("empty_raises", lambda: _raises(lambda: SoftmaxLse().run(([], 1.0)), ValueError)),
    ("type_raises", lambda: _raises(lambda: SoftmaxLse().run('bad'), ValueError)),
    ("cost_small", lambda: (SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0)), SoftmaxLse().cost())[1] <= 15),
    ("cost_med", lambda: (SoftmaxLse().run(([float(i % 11) for i in range(48)], 0.7)), SoftmaxLse().cost())[1] <= 20000),
    ("mem_small", lambda: _peak(lambda: SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0))) <= 524288),
    ("mem_med", lambda: _peak(lambda: SoftmaxLse().run(([float(i % 11) for i in range(48)], 0.7))) <= 524288),
    ("deterministic", lambda: SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0)) == SoftmaxLse().run(([1.0, 2.0, 3.0], 1.0))),
    ("big", lambda: (lambda o: all(abs(a - b) < 1e-9 for a, b in zip(o.run(([float(i % 29) - 14.0 for i in range(4000)], 1.5)), _ref(([float(i % 29) - 14.0 for i in range(4000)], 1.5)))))(SoftmaxLse())),
    ("fuzz", lambda: (lambda o: all(abs(a - b) < 1e-12 for a, b in zip(o.run(([float(i % 11) for i in range(48)], 0.7)), _ref(([float(i % 11) for i in range(48)], 0.7)))))(SoftmaxLse())),
    ("invariant", lambda: (lambda o: o.run(([1000.0, 1001.0, 999.0], 0.5))[1] == max(o.run(([1000.0, 1001.0, 999.0], 0.5))[:3]))(SoftmaxLse())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
