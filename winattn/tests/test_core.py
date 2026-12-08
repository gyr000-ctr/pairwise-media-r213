import math
import os
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from winattn import WinAttn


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
    scores, win = arg
    n = len(scores)
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            if j <= i and j > i - win:
                row.append(scores[i][j])
            else:
                row.append(float("-inf"))
        m = max(row)
        ex = [math.exp(v - m) if v != float("-inf") else 0.0 for v in row]
        z = sum(ex)
        out.extend(v / z for v in ex)
    return out


CASES = [
    ("shape", lambda: isinstance(WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2)), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2)), _ref(([[0.0, 1.0], [2.0, 3.0]], 2))))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(WinAttn().run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)), _ref(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3))))),
    ("invariant", lambda: abs(sum(WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2))[:2]) - 1.0) < 1e-12),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2)), _ref(([[0.0, 1.0], [2.0, 3.0]], 2))))),
    ("empty_raises", lambda: _raises(lambda: WinAttn().run(([], 1)), ValueError)),
    ("type_raises", lambda: _raises(lambda: WinAttn().run('bad'), ValueError)),
    ("cost_small", lambda: (WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2)), WinAttn().cost())[1] <= 20),
    ("cost_med", lambda: (WinAttn().run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)), WinAttn().cost())[1] <= 14000),
    ("mem_small", lambda: _peak(lambda: WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2))) <= 512 * 1024),
    ("mem_med", lambda: _peak(lambda: WinAttn().run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3))) <= 1024 * 1024),
    ("deterministic", lambda: WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2)) == WinAttn().run(([[0.0, 1.0], [2.0, 3.0]], 2))),
    ("big", lambda: (lambda o: all(abs(a - b) < 1e-9 for a, b in zip(o.run(([[float((i + j) % 11) for j in range(64)] for i in range(64)], 8)), _ref(([[float((i + j) % 11) for j in range(64)] for i in range(64)], 8)))))(WinAttn())),
    ("fuzz", lambda: (lambda o: all(abs(a - b) < 1e-12 for a, b in zip(o.run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)), _ref(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)))))(WinAttn())),
    ("tradeoff", lambda: (lambda o: (o.run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)), o.cost())[1] <= 14000 and all(abs(a - b) < 1e-12 for a, b in zip(o.run(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)), _ref(([[float((i + j) % 7) for j in range(8)] for i in range(8)], 3)))))(WinAttn())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
