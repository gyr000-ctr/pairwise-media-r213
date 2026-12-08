import math
import os
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geluact import GeluAct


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


def _ref(vals):
    out = []
    k = math.sqrt(2.0 / math.pi)
    for x in vals:
        out.append(0.5 * x * (1.0 + math.tanh(k * (x + 0.044715 * x ** 3))))
    return out


CASES = [
    ("shape", lambda: isinstance(GeluAct().run([-1.0, 0.0, 1.0]), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GeluAct().run([-1.0, 0.0, 1.0]), _ref([-1.0, 0.0, 1.0])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GeluAct().run([float(i % 9) - 4.0 for i in range(48)]), _ref([float(i % 9) - 4.0 for i in range(48)])))),
    ("invariant", lambda: abs(GeluAct().run([0.0])[0]) < 1e-12 and abs(GeluAct().run([20.0])[0] - 20.0) < 1e-6),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GeluAct().run([0.0, 8.0, 20.0]), _ref([0.0, 8.0, 20.0])))),
    ("empty_raises", lambda: _raises(lambda: GeluAct().run([]), ValueError)),
    ("type_raises", lambda: _raises(lambda: GeluAct().run('bad'), ValueError)),
    ("cost_small", lambda: (GeluAct().run([-1.0, 0.0, 1.0]), GeluAct().cost())[1] <= 12),
    ("cost_med", lambda: (GeluAct().run([float(i % 9) - 4.0 for i in range(48)]), GeluAct().cost())[1] <= 12000),
    ("mem_small", lambda: _peak(lambda: GeluAct().run([-1.0, 0.0, 1.0])) <= 512 * 1024),
    ("mem_med", lambda: _peak(lambda: GeluAct().run([float(i % 9) - 4.0 for i in range(48)])) <= 1024 * 1024),
    ("deterministic", lambda: GeluAct().run([-1.0, 0.0, 1.0]) == GeluAct().run([-1.0, 0.0, 1.0])),
    ("big", lambda: (lambda o: all(abs(a - b) < 1e-9 for a, b in zip(o.run([float(i % 41) - 20.0 for i in range(4000)]), _ref([float(i % 41) - 20.0 for i in range(4000)]))))(GeluAct())),
    ("fuzz", lambda: (lambda o: all(abs(a - b) < 1e-12 for a, b in zip(o.run([float(i % 9) - 4.0 for i in range(48)]), _ref([float(i % 9) - 4.0 for i in range(48)]))))(GeluAct())),
    ("tradeoff", lambda: (lambda o: (o.run([float(i % 9) - 4.0 for i in range(48)]), o.cost())[1] <= 12000 and all(abs(a - b) < 1e-12 for a, b in zip(o.run([float(i % 9) - 4.0 for i in range(48)]), _ref([float(i % 9) - 4.0 for i in range(48)]))))(GeluAct())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
