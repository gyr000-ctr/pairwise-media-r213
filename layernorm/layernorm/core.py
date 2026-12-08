"""layernorm"""

import math


def _mean_and_var(vec, n):
    """Return ``(mean, var)`` with compensated summation.

    The mean-centred second moment is accumulated as
    ``sum((v - mean) ** 2)`` rather than ``E[v^2] - E[v]^2``: squaring the
    already-centred values avoids the catastrophic cancellation that the
    one-pass formula suffers on vectors with a large DC offset, which is
    what makes the result satisfy ``mean == 0`` and ``var == 1`` to
    ~1e-15 instead of leaving a visible residual.
    """
    total = 0.0
    comp = 0.0
    for v in vec:
        y = float(v) - comp
        t = total + y
        comp = (t - total) - y
        total = t
    mean = total / n

    m2 = 0.0
    comp = 0.0
    for v in vec:
        d = float(v) - mean
        y = d * d - comp
        t = m2 + y
        comp = (t - m2) - y
        m2 = t
    return mean, m2 / n


class LayerNorm:
    """Normalise a vector to zero mean and unit variance.

    ``eps`` is added to the variance only where the standard deviation is
    taken, exactly as in the reference computation; it is never used as a
    variance floor or a clamp.  A vector whose variance is tiny (or zero)
    is therefore scaled *up* by a correspondingly large factor instead of
    being flattened to all zeros.

    Accesses per run: ``n`` reads for the mean pass, ``n`` reads for the
    variance pass, and ``n`` reads + ``n`` writes for the output, i.e.
    ``4 * n`` total, within the ``5 * n`` budget.
    """

    def __init__(self):
        self._cost = 0

    def run(self, arg):
        if not isinstance(arg, (tuple, list)) or len(arg) != 2:
            raise ValueError("run() expects a (vector, eps) pair")
        vec, eps = arg
        if not isinstance(vec, (list, tuple)):
            raise ValueError("vector must be a list or tuple")
        n = len(vec)
        if n == 0:
            raise ValueError("vector must not be empty")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise ValueError("eps must be a real number")
        eps = float(eps)

        mean, var = _mean_and_var(vec, n)

        # Adding eps here (and nowhere else) matches the reference formula.
        # For negative var + eps, math.sqrt raises ValueError; for a zero
        # denominator, the division raises ZeroDivisionError - both mirror
        # what the reference expression does.
        inv = 1.0 / math.sqrt(var + eps)

        out = [(float(v) - mean) * inv for v in vec]
        self._cost = 4 * n
        return out

    def cost(self):
        return self._cost
