"""Mean field annealing over the nine complete Sudoku block distributions."""

from pathlib import Path
import numpy as np

if __package__:
    from .kernels import internal_costs, boltzmann
else:
    from kernels import internal_costs, boltzmann

root = Path(__file__).resolve().parent
cells = np.arange(81).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
x = cells.ravel()
external = ((x[:, None] // 9 == x // 9) | (x[:, None] % 9 == x % 9)) & (
    np.arange(81)[:, None] // 9 != np.arange(81) // 9
)
external = external.astype(float)


def read_grid(filename):
    a = np.loadtxt(filename, dtype=str)
    return np.where(a == ".", "0", a).astype(int)


class Block:
    def __init__(self, g):
        self.g = g
        free = np.flatnonzero(g == 0)
        self.parts = (free[: len(free) // 2], free[len(free) // 2 :])
        self.codes = []
        for part in self.parts:
            ids = np.arange(9 ** len(part))
            self.codes.append(
                ((ids[:, None] // (9 ** np.arange(len(part)))) % 9).astype(np.int32)
            )
        self.shape = tuple(map(len, self.codes))
        left, right = [np.zeros((n, 9), np.int32) for n in self.shape]
        left[:] = np.maximum(g - 1, 0)
        for h, idx, d in zip((left, right), self.parts, self.codes):
            h[:, idx] = d
        self.cost = internal_costs(left, right)
        self.p = np.full(self.shape, 1.0 / self.cost.size)
        self.S = np.log(self.cost.size)
        self.E = self.cost.mean()
        self.marg = np.eye(9)[g - 1]
        self.marg[free] = 1 / 9

    def update(self, field, T):
        uv = []
        for idx, codes in zip(self.parts, self.codes):
            h = field[idx, codes].sum(1)
            uv.append(h - h.min())
        a, b, self.E, logz = boltzmann(self.cost, self.p, uv[0], uv[1], T)
        self.S = max(0.0, logz + (self.E + a @ uv[0] + b @ uv[1]) / T)
        for idx, codes, prob in zip(self.parts, self.codes, (a, b)):
            for j, i in enumerate(idx):
                self.marg[i] = np.bincount(codes[:, j], weights=prob, minlength=9)


def solve(
    grid, T=10.0, factor=0.9, Tmin=0.05, tol=1e-6, max_sweeps=200, seed=0, verbose=False
):
    if not (0 < Tmin <= T and 0 < factor < 1 and max_sweeps > 0 and tol > 0):
        raise ValueError("Bad schedule")
    if isinstance(grid, dict):
        idx = np.asarray(grid["fixed"], dtype=int)
        clues = np.asarray(grid["values"])[idx]
        if not (np.isin(clues, [0, 1]).all() and (clues.sum(1) == 1).all()):
            raise ValueError("Fixed cells must be one-hot")
        grid = np.zeros(81, dtype=int)
        grid[idx] = 1 + clues.argmax(1)
        grid = grid.reshape(9, 9)
    g = np.asarray(grid)
    if g.shape != (9, 9) or not np.isin(g, np.arange(10)).all():
        raise ValueError("Invalid grid")
    for group in np.vstack((g, g.T, g.ravel()[cells])):
        clues = group[group != 0]
        if len(np.unique(clues)) != len(clues):
            raise ValueError("Conflicting clues")
    blocks = [Block(row) for row in g.astype(int).ravel()[cells]]
    p = np.vstack([b.marg for b in blocks])

    def state():
        return sum(b.S for b in blocks), sum(b.E for b in blocks) + np.sum(
            p * (external @ p)
        ) / 2

    trace = [[0, 0, 0, np.inf, *state()]]
    rng = np.random.default_rng(seed)
    stage = 0
    while True:
        stage += 1
        for sweep in range(1, max_sweeps + 1):
            old = p.copy()
            for i in rng.permutation(9):
                sl = slice(9 * i, 9 * i + 9)
                blocks[i].update(external[sl] @ p, T)
                p[sl] = blocks[i].marg
                s, e = state()
                last = trace[-1]
                assert e - last[5] - T * (s - last[4]) < 1e-8
                trace.append([stage, sweep, i + 1, T, s, e])
            diff = np.abs(p - old).max()
            if diff < tol:
                break
        if diff >= tol:
            raise RuntimeError(f"Sweep cap reached at {T}")
        if verbose:
            print(stage, sweep, T, s, e, diff, flush=True)
        if T <= Tmin:
            break
        T = max(Tmin, T * factor)
    return blocks, np.array(trace), p[x.argsort()]


def save_results(tr, p, directory=root):
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        root / "trajectory.csv",
        tr,
        delimiter=",",
        header="stage,sweep,block,T,S,E",
        comments="",
        fmt="%.16g",
    )
    np.savetxt(root / "marginals.csv", p, delimiter=",")
    np.savetxt(
        root / "stages.csv",
        tr[np.r_[np.diff(tr[:, 0]) != 0, True]],
        delimiter=",",
        header="stage,sweep,block,T,S,E",
        comments="",
        fmt="%.16g",
    )
    np.savetxt(
        root / "solution.csv", (p.argmax(1) + 1).reshape(9, 9), fmt="%i", delimiter=","
    )


if __name__ == "__main__":
    grid = read_grid(root / "../../data/tazuku-01.txt")
    blocks, tr, p = solve(grid, verbose=True)
    save_results(tr, p)
    print((p.argmax(1) + 1).reshape(9, 9), p.max(1).min())
