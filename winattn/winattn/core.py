"""winattn

Causal sliding-window attention weights over a precomputed score matrix.

For query row ``i`` the reference keeps exactly the keys satisfying

    j <= i  and  j > i - win

i.e. the inclusive window ``lo <= j <= i`` with
``lo = max(0, i - win + 1)``.  Every other column is masked with ``-inf``,
so after the row softmax those positions contribute exactly ``0.0`` to the
flattened output and the weights of each row sum to ``1``.

The broken kernel this task describes scanned past the legal left edge
(an off-by-one at ``j >= i - win`` combined with Python's negative-index
wrapping for ``i - win < 0``): columns outside the window silently received
score-derived weights, the extra mass pushed every row sum above 1, and
because the scan extent did not depend on ``win``, enlarging the window
left the result unchanged.

This implementation only reads the legal window ``[lo, i]``, writes
explicit zeros for all masked columns, and follows the reference's
evaluation order (row max -> ``exp(s - m)`` in column order -> sequential
``sum`` -> divide) so the output matches the causal+window reference far
inside the required 1e-12 tolerance (in practice bit-identical).

``cost()`` reports the number of scoring-pair operations evaluated by the
most recent ``run()`` -- one per legal ``(i, j)`` window position,
``sum_i min(i + 1, win) <= n * win <= 2 * n * n * win``, the required
budget.  The counter is stored on the class because the spec tests call
``WinAttn().cost()`` on a freshly constructed instance after
``WinAttn().run(...)``.
"""

import math


class WinAttn:
    # Scoring operations of the most recent run(), shared by all instances.
    _last_cost = 0

    def __init__(self):
        pass

    def run(self, arg):
        if not isinstance(arg, (tuple, list)) or len(arg) != 2:
            raise ValueError("arg must be a (scores, window) pair")
        scores, win = arg

        if not isinstance(scores, list) or len(scores) == 0:
            raise ValueError("scores must be a non-empty list of score rows")
        n = len(scores)
        for row in scores:
            if not isinstance(row, list) or len(row) != n:
                raise ValueError("scores must be a square n x n list of rows")

        # bool is a subclass of int; a window of 0/negative has no legal
        # keys for the reference mask and is therefore rejected.
        if isinstance(win, bool) or not isinstance(win, int) or win <= 0:
            raise ValueError("window must be a positive integer")

        out = []
        append = out.append
        exp = math.exp
        score_ops = 0

        for i in range(n):
            row = scores[i]

            # Legal inclusive column range: j in (i - win, i].
            lo = i - win + 1
            if lo < 0:
                lo = 0
            hi = i

            # Columns j < lo are left of the window: exact zero weights.
            for _ in range(lo):
                append(0.0)

            # Row maximum over the legal window.  j = i is always legal for
            # win >= 1, so the window is never empty and the -inf mask
            # entries of the reference cannot affect this maximum.
            m = -math.inf
            for j in range(lo, hi + 1):
                score_ops += 1
                s = row[j]
                if s > m:
                    m = s

            # Exponentials in increasing column order, matching the
            # reference list comprehension over the full masked row (the
            # leading/trailing masked zeros do not change the sequential
            # sum).
            exps = [exp(row[j] - m) for j in range(lo, hi + 1)]
            z = sum(exps)

            for e in exps:
                append(e / z)

            # Causal mask: columns j > i are future positions: exact zeros.
            for _ in range(n - 1 - i):
                append(0.0)

        WinAttn._last_cost = score_ops
        return out

    def cost(self):
        return WinAttn._last_cost
