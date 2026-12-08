"""softmaxnum — numerically stable softmax with temperature and log-partition.

``SoftmaxLse().run((values, temperature))`` returns

    [p_0, ..., p_{n-1}, logsumexp]

where ``p_i = exp(v_i / T - m) / sum_j exp(v_j / T - m)`` and
``logsumexp = m + log(sum_j exp(v_j / T - m))`` with
``m = max_i(v_i / T)``.  Subtracting the maximum keeps every exponent
argument at or below 0, so no intermediate ever overflows and the result
stays finite even for inputs such as 1000.0.

The calculation is shift-invariant and temperature only rescales the
inputs, so the largest probability always sits at the largest ``v_i``.

``cost()`` reports how many element reads the most recent call performed
(at most ``4 * len(values)``, i.e. below the 5x bound).
"""

import math

__all__ = ["SoftmaxLse"]

_exp = math.exp
_fsum = math.fsum
_log = math.log
_isfinite = math.isfinite
_inf = math.inf


class SoftmaxLse:
    __slots__ = ("_accesses",)

    def __init__(self):
        self._accesses = 0

    def run(self, arg):
        # ---- argument validation -------------------------------------
        if not isinstance(arg, (tuple, list)) or len(arg) != 2:
            raise ValueError("expected a (values, temperature) pair")
        vals, temp = arg
        if not isinstance(vals, (list, tuple)):
            raise ValueError("values must be a list or tuple")
        n = len(vals)
        if n == 0:
            raise ValueError("values must be non-empty")
        try:
            temp = float(temp)
        except (TypeError, ValueError):
            raise ValueError("temperature must be a real number") from None
        if not _isfinite(temp) or temp <= 0.0:
            raise ValueError("temperature must be positive and finite")

        accesses = 0

        # ---- pass 1: maximum of the scaled inputs --------------------
        m = -_inf
        try:
            for v in vals:
                accesses += 1
                z = v / temp
                if z > m:
                    m = z
        except TypeError:
            raise ValueError("values must be real numbers") from None
        except OverflowError:
            raise ValueError("values must be finite") from None
        if not _isfinite(m):
            raise ValueError("values must be finite")

        # ---- pass 2: exp(z - m), all arguments <= 0 ------------------
        exps = []
        append = exps.append
        for v in vals:
            accesses += 1
            append(_exp(v / temp - m))

        # ---- pass 3: accurately summed normaliser --------------------
        s = _fsum(exps)
        accesses += n
        inv = 1.0 / s

        # ---- pass 4: probabilities -----------------------------------
        out = []
        append = out.append
        for e in exps:
            accesses += 1
            append(e * inv)

        # last element: log-partition of the (scaled) distribution
        append(m + _log(s))

        self._accesses = accesses
        return out

    def cost(self):
        return self._accesses
