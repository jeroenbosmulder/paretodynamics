"""Wang–Landau, exact low-energy counts and uniform tail sampling for Tazuku 01."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent
PUZZLE = ROOT / "../../data/tazuku-01.txt"
BINS = 95  # 0..93 individually, then one pooled bin for 94 and above
CHECK = 100_000
SAVE = 10_000_000
STEPS = 220_000_000
UINT32 = 4294967296


def read_grid(filename=PUZZLE):
    raw = np.loadtxt(filename, dtype=str)
    grid = np.where(raw == ".", "0", raw).astype(np.int64)
    if grid.shape != (9, 9) or np.any((grid < 0) | (grid > 9)):
        raise ValueError("Expected a 9 by 9 grid of digits or blanks")
    return grid.ravel()


@njit(cache=True)
def _setup(grid):
    units = np.empty((81, 3), np.int64)
    counts = np.zeros((27, 10), np.int64)
    for i in range(81):
        units[i, 0] = i // 9
        units[i, 1] = 9 + i % 9
        units[i, 2] = 18 + i // 27 * 3 + (i % 9) // 3
        if grid[i]:
            for u in units[i]:
                if counts[u, grid[i]]:
                    raise ValueError("Conflicting clues")
                counts[u, grid[i]] += 1
    return units, counts


@njit(cache=True, inline="always")
def _matches(i, d, units, counts):
    return counts[units[i, 0], d] + counts[units[i, 1], d] + counts[units[i, 2], d]


@njit(cache=True)
def _enumerate(grid, units, counts, budget):
    """Count boards with at most budget conflicts, branching on fewest options."""
    cell = -1
    mask = 0
    fewest = 10
    for i in range(81):
        if grid[i]:
            continue
        options = bits = 0
        for d in range(1, 10):
            if _matches(i, d, units, counts) <= budget:
                options += 1
                bits |= 1 << d
        if not options:
            return 0
        if options < fewest:
            cell, mask, fewest = i, bits, options
    if cell < 0:
        return 1
    result = 0
    for d in range(1, 10):
        if mask & (1 << d):
            cost = _matches(cell, d, units, counts)
            grid[cell] = d
            for u in units[cell]:
                counts[u, d] += 1
            result += _enumerate(grid, units, counts, budget - cost)
            for u in units[cell]:
                counts[u, d] -= 1
            grid[cell] = 0
    return result


def low_counts(max_budget=3):
    grid = read_grid()
    units, counts = _setup(grid)
    return np.array([[b, _enumerate(grid, units, counts, b)] for b in range(max_budget + 1)])


@njit(cache=True, inline="always")
def _word():
    # One MT19937 word per draw, including in the acceptance calculation.
    return np.random.randint(0, UINT32)


@njit(cache=True, inline="always")
def _pick(size):
    return (_word() * size) >> 32


@njit(cache=True)
def _tail(grid, draws, seed):
    np.random.seed(seed)
    units, counts = _setup(grid)
    hist = np.zeros(973, np.int64)
    for _ in range(draws):
        counts.fill(0)
        energy = 0
        for i in range(81):
            d = grid[i]
            if not d:
                # Match the rejection rule used by the original uniform sampler.
                word = _word() * 9
                while (word & 0xFFFFFFFF) < (UINT32 % 9):
                    word = _word() * 9
                d = 1 + (word >> 32)
            for u in units[i]:
                energy += counts[u, d]
                counts[u, d] += 1
        hist[energy] += 1
    return hist


def tail_counts(draws=5_000_000, seed=2026):
    if draws < 1:
        raise ValueError("draws must be positive")
    hist = _tail(read_grid(), draws, seed)
    k = np.flatnonzero(hist)
    return np.column_stack((k, hist[k]))


@njit(cache=True, nogil=True)
def _walk(grid, seed, steps, restricted, trace):
    np.random.seed(seed)
    units, counts = _setup(grid)
    free = np.flatnonzero(grid == 0)
    energy = 0
    for i in free:
        d = 1 + _pick(9)
        grid[i] = d
        energy += _matches(i, d, units, counts)
        for u in units[i]:
            counts[u, d] += 1
    if restricted and energy == 0:
        raise ValueError("Restricted walk needs a nonsolution start")
    first_zero = zero_proposals = 0
    denominator = BINS - 2 if restricted else BINS
    log_g = np.zeros(BINS)
    hist = np.zeros(BINS, np.int64)
    records = np.empty(((steps + SAVE - 1) // SAVE, BINS + 2))
    inc = 0.02
    level = min(BINS - 1, energy)
    for step in range(1, steps + 1):
        i = free[_pick(len(free))]
        old = grid[i]
        d = 1 + (old + _pick(8)) % 9
        # The old digit matches itself once in each of its three units.
        trial = (
            energy + _matches(i, d, units, counts) - _matches(i, old, units, counts) + 3
        )
        target = min(BINS - 1, trial)
        diff = log_g[level] - log_g[target]
        if trial == 0:
            zero_proposals += 1
            if first_zero == 0:
                first_zero = step
        if restricted and trial == 0:
            pass  # Stay in the current bin and update it below.
        elif diff >= 0 or (_word() + 0.5) / UINT32 < math.exp(diff):
            for u in units[i]:
                counts[u, old] -= 1
                counts[u, d] += 1
            grid[i] = d
            energy = trial
            level = target
        hist[level] += 1
        log_g[level] += inc
        if step % CHECK == 0:
            # One conflict is impossible. Retain the published denominator 95.
            assert hist[1] == 0
            lowest = hist[2:].min()
            if restricted:
                assert hist[0] == 0
            else:
                lowest = min(hist[0], lowest)
            reset = inc > 0.0001 and lowest > 0.78 * hist.sum() / denominator
            if len(trace):
                # Before zeroing counters or changing the increment.
                row = trace[step // CHECK - 1]
                row[0], row[1], row[2] = step, inc, reset
                row[3:] = hist
            if reset:
                inc *= 0.5
                hist.fill(0)
            if inc <= 0.0001:
                inc = denominator / step
            # Recount independently from all 27 unit histograms.
            assert energy == np.sum(counts * (counts - 1)) // 2
        if step % SAVE == 0 or step == steps:
            row = records[(step - 1) // SAVE]
            row[0] = step
            row[1] = inc
            row[2:] = log_g - log_g[2 if restricted else 0]
            row[3] = -1000.0  # placeholder for the empty energy-one bin
            if restricted:
                row[2] = -1000.0
    return records, first_zero, zero_proposals


def experiment(seed=0, steps=STEPS, restricted=False, record=False):
    """Return log checkpoints, pre-reset histograms, first zero trial and trial count."""
    if steps < 1:
        raise ValueError("steps must be positive")
    trace = np.empty((steps // CHECK if record else 0, BINS + 3))
    records, first, count = _walk(read_grid(), seed, steps, restricted, trace)
    return records, trace, first, count


def walk(seed=0, steps=STEPS):
    """Return checkpoints. Short runs are diagnostics, not calibrated densities."""
    if steps < 1:
        raise ValueError("steps must be positive")
    return experiment(seed, steps)[0]


def sample(directory=ROOT, workers=4):
    """Refresh all ten raw inputs, only after all calculations succeed."""
    directory = Path(directory)
    low = low_counts()
    np.testing.assert_array_equal(low[:, 1], [1, 1, 154, 1088])
    tail = tail_counts()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        logs = list(pool.map(walk, range(8)))
    directory.mkdir(exist_ok=True, parents=True)
    np.savetxt(directory / "low.txt", low, fmt="%d")
    np.savetxt(directory / "tail.txt", tail, fmt="%d")
    for seed, records in enumerate(logs):
        np.savetxt(directory / f"run{seed}.txt", records, fmt="%.14g")
    return logs


if __name__ == "__main__":
    sample()
