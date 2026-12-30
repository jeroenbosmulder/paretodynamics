# Block mean field annealing for Tazuku 01

Open [BMFA.ipynb](BMFA.ipynb) in Jupyter. Run all cells to inspect the saved trajectory and test a small joint distribution. Set `rerun = True` to solve the full puzzle and save a separate copy in `results/`. The solver also accepts a dictionary returned by the original `read_sudoku` function.

From `methods/bmfa` with Python 3.12 or a compatible environment:

    python -m pip install -r ../requirements.txt
    python check.py
    python plot.py

To replace the four recorded CSVs with a new run, execute `python bmfa.py` before the checks. NumPy stores the distributions and Numba accelerates the numerical loops in kernels.py on first use. Allow at least 1 GB of available memory for Tazuku 01. A block with nine blanks alone needs 387,420,489 entries and several GB. The small final residual reflects a finite temperature and double precision. Extremely small weights can underflow.

## Inspect the probability vectors

    from bmfa import solve, read_grid
    blocks, trace, marginals = solve(read_grid('../../data/tazuku-01.txt'))
    print(blocks[8].p.shape, blocks[8].p.sum())

Blocks are in reading order. Block.p is a dense matrix representing the full probability vector reshaped along two groups of empty cells. For row i and column j, insert codes[0][i]+1 and codes[1][j]+1 into positions parts[0] and parts[1] of a copy of g. Other digits are fixed. To persist, use numpy.save for each block.p in memory. The archive omits these large arrays. The final marginal probabilities are saved in marginals.csv with 81 rows in puzzle order, one column per digit.

## Dynamics

Start at the uniform product of all nine block distributions. With other blocks fixed, set each filling's weight proportional to exp(-H/T), where H is the sum of duplicate pairs internal to the block and its expected conflicts across blocks. A pair counts once per shared constraint. External terms for fixed cells are constant and omitted in the update. The dense kernel precomputes internal costs and sums over both axes to recover the marginals. Energy counts external pairs once and entropy sums the nine joint block entropies in nats.

A seeded random permutation (seed 0) orders each sweep. Cool from 10 to 0.05 by a factor of 0.9 once the largest marginal probability change over a sweep is below 1e-6. A safety limit of 200 sweeps per stage raises an error if exceeded. Stage 0 is the analytical uniform reference. trajectory.csv records every subsequent block update (one-based block ID). stages.csv contains stage endpoints. check.py independently validates small blocks at three temperatures, free-energy descent within numerical tolerance, the initial point and the final modal grid.

## Comparison

reference.npz key M contains the archived MFA series from jeroenbosmulder/paretodynamics, data/resultaten/results-900.pkl, first run. b50000-0.npz contains the earlier sampled block SA experiment (seed 0). The comparisons use linear interpolation at the first downward crossing of each entropy, with NaN outside the sampled range. The curves have different schedules and are observed paths, not guaranteed optimal boundaries. The archived cell run starts with a small random perturbation and ends before rounding. 

