"""Dense Sudoku block operations. Only the numerical loops need JIT acceleration."""

import numpy as np
from numba import njit


@njit(cache=True)
def internal_costs(left, right):
    """Count matching pairs in the block and again in a shared row or column."""
    costs = np.empty((len(left), len(right)), dtype=np.uint8)
    for i in range(len(left)):
        for j in range(len(right)):
            score = 0
            for a in range(9):
                digit = left[i, a] + right[j, a]
                for b in range(a):
                    if digit == left[i, b] + right[j, b]:
                        score += 1 + (a // 3 == b // 3) + (a % 3 == b % 3)
            costs[i, j] = score
    return costs


@njit(cache=True, fastmath=False)
def boltzmann(cost, probabilities, u, v, temperature):
    """Normalize the full joint table in place and return its two marginals.

    H[i,j] = cost[i,j] + u[i] + v[j]. Store no extra dense floating table.
    Use separate factors when safe, otherwise shift by the joint minimum.
    """
    n, m = cost.shape
    rows = np.zeros(n)
    cols = np.zeros(m)
    offset = 0.0
    # A feasible (i,j) with u=v=0 always exists after the shifts in Block.update.
    # Internal energy is at most 54. Below 0.1 use a joint shift for stability.
    direct = temperature < 0.1
    if direct:
        offset = np.inf
        for i in range(n):
            for j in range(m):
                offset = min(offset, u[i] + v[j] + cost[i, j])
    penalty = np.exp(-np.arange(55) / temperature)
    left = np.exp(-u / temperature)
    right = np.exp(-v / temperature)
    total = internal = 0.0
    for i in range(n):
        mass = local = 0.0
        for j in range(m):
            k = cost[i, j]
            if direct:
                w = np.exp(-(u[i] + v[j] + k - offset) / temperature)
            else:
                w = left[i] * right[j] * penalty[k]
            probabilities[i, j] = w
            mass += w
            local += k * w
            cols[j] += w
        rows[i] = mass
        total += mass
        internal += local
    inv = 1.0 / total
    for i in range(n):
        for j in range(m):
            probabilities[i, j] *= inv
    return rows * inv, cols * inv, internal * inv, np.log(total) - offset / temperature
