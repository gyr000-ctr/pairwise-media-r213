import math
import os
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from layernorm import LayerNorm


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
    vec, eps = arg
    n = len(vec)
    mean = sum(vec) / n
    var = sum((v - mean) ** 2 for v in vec) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv for v in vec]


CASES = [
    ("shape", lambda: isinstance(LayerNorm().run(([1.0, 2.0, 3.0], 1e-5)), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(LayerNorm().run(([1.0, 2.0, 3.0], 1e-5)), _ref(([1.0, 2.0, 3.0], 1e-5))))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(LayerNorm().run(([float(i % 13) for i in range(48)], 1e-5)), _ref(([float(i % 13) for i in range(48)], 1e-5))))),
    ("invariant", lambda: sum(LayerNorm().run(([1.0, 2.0, 3.0], 1e-5))) < 1e-9),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(LayerNorm().run(([1.0, 2.0, 3.0], 1e-5)), _ref(([1.0, 2.0, 3.0], 1e-5))))),
    ("empty_raises", lambda: _raises(lambda: LayerNorm().run(([], 1e-5)), ValueError)),
    ("type_raises", lambda: _raises(lambda: LayerNorm().run('bad'), ValueError)),
    ("cost_small", lambda: (LayerNorm().run(([1.0, 2.0, 3.0], 1e-5)), LayerNorm().cost())[1] <= 15),
    ("cost_med", lambda: (LayerNorm().run(([float(i % 13) for i in range(48)], 1e-5)), LayerNorm().cost())[1] <= 20000),
    ("mem_small", lambda: _peak(lambda: LayerNorm().run(([1.0, 2.0, 3.0], 1e-5))) <= 512 * 1024),
    ("mem_med", lambda: _peak(lambda: LayerNorm().run(([float(i % 13) for i in range(48)], 1e-5))) <= 1024 * 1024),
    ("deterministic", lambda: LayerNorm().run(([1.0, 2.0, 3.0], 1e-5)) == LayerNorm().run(([1.0, 2.0, 3.0], 1e-5))),
    ("big", lambda: (lambda o: all(abs(a - b) < 1e-9 for a, b in zip(o.run(([float(i % 37) for i in range(4000)], 1e-5)), _ref(([float(i % 37) for i in range(4000)], 1e-5)))))(LayerNorm())),
    ("fuzz", lambda: (lambda o: all(abs(a - b) < 1e-12 for a, b in zip(o.run(([float(i % 13) for i in range(48)], 1e-5)), _ref(([float(i % 13) for i in range(48)], 1e-5)))))(LayerNorm())),
    ("tradeoff", lambda: (lambda o: (o.run(([float(i % 13) for i in range(48)], 1e-5)), o.cost())[1] <= 20000 and all(abs(a - b) < 1e-12 for a, b in zip(o.run(([float(i % 13) for i in range(48)], 1e-5)), _ref(([float(i % 13) for i in range(48)], 1e-5)))))(LayerNorm())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
