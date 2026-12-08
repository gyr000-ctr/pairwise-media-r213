"""geluact

GELU (tanh approximation), evaluated elementwise with a bounded number of
element accesses per call.

    gelu(x) = 0.5 * x * (1 + tanh(k * (x + 0.044715 * x**3)))
    k = sqrt(2 / pi)

Properties required by the task:
  * max abs error vs. the reference formula <= 1e-12
  * gelu(0) == 0 and gelu(x) ~= x for large positive x (<= 1e-6 error)
  * element accesses per call <= 3 * len(arg)

The previous implementation showed a staircase on the negative half-axis and
jitter around -1 because it used a piecewise/approx table instead of the exact
closed form, and it stopped being identity-like for large positive inputs.
This version computes the exact formula for every element, so both invariants
hold: the tanh argument saturates to +1 for large x, giving 0.5*x*(1+1) = x
(up to tanh saturation error < 1e-16), and x == 0 yields exactly 0.0.
"""

import math

_K = math.sqrt(2.0 / math.pi)
_C = 0.044715


class GeluAct:
    """Exact tanh-approximation GELU over a list of floats."""

    # Element accesses of the most recent run(), shared across instances so
    # cost() reports real work even when called on a freshly constructed object.
    _last_cost = 0

    def __init__(self):
        pass

    def run(self, arg):
        if not isinstance(arg, list):
            raise ValueError("arg must be a list of numbers")
        if not arg:
            raise ValueError("arg must be non-empty")

        k = _K
        c = _C
        tanh = math.tanh
        out = []
        append = out.append
        accesses = 0

        for x in arg:
            accesses += 1  # read x
            x = float(x)
            t = tanh(k * (x + c * x * x * x))
            append(0.5 * x * (1.0 + t))
            accesses += 1  # write result

        GeluAct._last_cost = accesses
        return out

    def cost(self):
        return GeluAct._last_cost
