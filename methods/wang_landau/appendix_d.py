"""Reproduce the Tazuku 01 experiments in Appendix D. All logs are natural."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax, xlogy

import sampling as wl

N = 9**51
MEAN = 841 / 9
SEEDS = range(7301, 7309)


def restricted_walk(seed):
    logs, _, first, count = wl.experiment(seed, restricted=True)
    return np.r_[seed, first, count, logs[-1, 4:]]


def restricted_runs(workers=4):
    with ThreadPoolExecutor(workers) as pool:
        return np.array(list(pool.map(restricted_walk, SEEDS)))


def histogram_stats(trace):
    """Columns are step, increment used, reset flag, and 95 pre-reset counts."""
    assert np.all(trace[:, 4] == 0)  # energy one
    counts = np.delete(trace[:, 3:], 1, axis=1)
    p = counts / counts.sum(axis=1, keepdims=True)
    gap = xlogy(p, p * p.shape[1]).sum(axis=1)
    return counts, p, gap


def fit(log_bins, tail, fixed=(), match_mean=False):
    """Fit log multiplicities. Supply one row per walk or a single row.

    Rows cover bins 0..94, or 2..94 when zero was excluded. 'fixed' contains
    consecutive exact counts starting at zero. Bin 1 is always impossible.
    """
    u = np.atleast_2d(log_bins).mean(axis=0)
    start = 95 - len(u)
    if start not in (0, 2) or (start == 2 and len(fixed) < 2):
        raise ValueError("Check bin coverage and the restricted ground count")
    bins = np.arange(start, 94)
    keep = (bins >= len(fixed)) & (bins != 1)
    high, freq = tail[tail[:, 0] >= 94].T
    k = np.r_[bins[keep], high].astype(int)
    u = np.r_[u[:-1][keep], u[-1] + np.log(freq / freq.sum())]
    fixed = np.asarray(fixed, dtype=np.int64)
    mass = N - int(fixed.sum())
    if match_mean:
        target = (N * MEAN - np.arange(len(fixed)) @ fixed) / mass
        b = brentq(lambda b: k @ softmax(u + b*k) - target, -1, 1, xtol=1e-15)
        u = u + b*k
    logs = u - logsumexp(u) + np.log(float(mass))
    idx = np.flatnonzero(fixed)
    return np.r_[idx, k], np.r_[np.log(fixed[idx]), logs]


def uniform_mean(model):
    k, logs = model
    return k @ softmax(logs)


def front(model, grid):
    """Invert S(T) on the positive-temperature branch. No extrapolation."""
    k, logs = model
    def point(T):
        v = logs - k / T
        energy = k @ softmax(v)
        return logsumexp(v) + energy / T, energy

    def energy_at(s):
        if abs(s - logs[0]) < 1e-10:
            return float(k[0])
        if abs(s - logsumexp(logs)) < 1e-10:
            return uniform_mean(model)
        if not logs[0] < s < logsumexp(logs):
            return np.nan
        T = brentq(lambda T: point(T)[0] - s, 0.001, 1e7)
        return point(T)[1]
    return np.array([energy_at(s) for s in grid])
