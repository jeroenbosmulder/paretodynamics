# Block mean field annealing for Tazuku 01

From this directory on Linux with Python 3, NumPy, Matplotlib, and GCC with OpenMP:

    g++ -O3 -march=native -ffast-math -fopenmp -fPIC -shared dense.cpp -o dense.so
    OPENBLAS_NUM_THREADS=1 python bmfa.py
    python check.py
    python plot.py

Allow at least 1 GB of available memory for this puzzle. The compiled library is built locally. The code targets a 9 by 9 grid and needs exponentially more memory as blocks contain more blanks. The C++ kernel assumes the validated dimensions and data types passed by the Python wrapper. The code stores no random sample of fillings. Every filling is included, subject to double precision and negligible Boltzmann tails underflowing at low temperatures.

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

## Replaying this repository

Run commands in `methods/bmfa` with Python 3, NumPy, Matplotlib, GNU Make and g++ with OpenMP. The puzzle is read from `../../data/tazuku-01.txt`. Use `make plots` to plot the recorded trajectory without compiling, `make check` to compile and validate it, or `make run` to replace it with a new run and check and plot it. The two compressed inputs contain the historical comparison curves. The 50,000-sample Block SA trajectory is a comparison input, not a component of BMFA.

The first row of trajectory.csv uses infinite temperature for the analytical uniform point. Every other row records one update. The stage and sweep numbers start at one. With OpenMP the order of floating-point reductions can vary slightly across machines. The test allows numerical error. Do not extrapolate memory requirements to blank puzzles. A single block with nine blanks has 387,420,489 entries.
