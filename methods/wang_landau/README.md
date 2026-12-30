# Tazuku 01 — density of states and the positive-temperature Pareto front

Run python estimate.py then python bound.py in this directory (NumPy, SciPy, Matplotlib). Raw counts and logs are included. To regenerate them first, use GNU C++ with OpenMP in the same directory:

    g++ -O3 low.cpp -o low && ./low > low.txt
    g++ -O3 tail.cpp -o tail && ./tail > tail.txt
    g++ -O3 -fopenmp dos.cpp -o dos && ./dos

These programs are specific to the supplied puzzle. Every filled board preserves the clues. Cost counts each equal unordered pair once per shared row, column or block. The DFS enumerates boards within conflict budgets 0 to 3, giving cumulative counts. Energy 1 is impossible and is skipped in the histogram flatness test. The pilot run including this empty bin was discarded. Each production Wang–Landau style walk uses 220 million symmetric one-digit proposals, initially adding 0.02 to the log weight of the visited bin. The increment halves on histogram flatness, then switches to 95 divided by iteration number. Logs contain iteration, increment, then estimated log multiplicities relative to energy zero. A sentinel of -1000 denotes the empty bin. Energies 94 and higher share a bin, split by conditional frequencies from five million independent uniform boards. Unobserved tail levels are omitted.

The central estimate averages the eight final log histograms before calibration. The first four counts are replaced by exact ones. A shared intercept and linear tilt in log multiplicities for remaining energies enforce total count 9^51 and uniform mean energy 841/9. These endpoint constraints are inputs. Individual runs undergo the same calibration. The run range excludes common systematic errors such as incomplete mixing, shared tail data and calibration bias. It is not a confidence interval. The estimate is intended for nonnegative inverse temperatures only.

For log partition function L(beta)=log sum_k g(k) exp(-beta k), E=-L', S=L+beta E. Given S, solve for beta by root finding. The two heuristic curves are used only for comparison, interpolating at the first downward crossing of each entropy. reference.npz key M comes from the original MFA 0.9 experiment and trajectory.csv from the previous dense Block MFA run. Empty comparisons indicate no crossing.

Independent check in bound.py: split f into row, column and block costs. For each family j, log Z_j is computable by counting within each of nine disjoint units and multiplying their partition functions. For every distribution of entropy s and every b>0, nonnegative KL divergence to that family's Gibbs law gives E_j >= (s - log Z_j(b))/b. Optimize each family separately and sum the three bounds. This is loose because different families need not have compatible minimizers. lower_bound.csv reports numerical evaluations, not interval arithmetic certificates. No sampled counts enter the bound.

## Replaying this repository

Work in `methods/wang_landau`. Install Python 3 with NumPy, SciPy, pandas and Matplotlib. Use GNU Make and g++ with OpenMP for the optional full sampling run.

- `make plots` reads the saved logs, calibrates the density, checks the lower bound and plots the front, temperature and capacities.
- `make compare` also reruns the original cell MFA procedure (seed 0, cooling factor 0.999) and overlays its results. It uses the initialization and weights in `../original-sudoku-module.py`, with vectorized cell updates. It is a reconstruction of Figure 5, not the historical random trace.
- `make all` replaces the sampling logs and recomputes all results. Run in a clean checkout if preserving local changes matters.
- `python3 check.py` checks the saved counts, calibration, slope identity and peak ordering.

The input comes from `../../data/tazuku-01.txt`. Comparison traces are read from `../bmfa`. The two relative paths keep the model inputs separate from the figure overlays. The solver uses no heuristic trace to fit the density. Cell MFA uses temperature-group averages. Block MFA uses the last state per stage. Differences are divided by the actual temperature interval and assigned to its higher endpoint. For Block MFA the peak spans 0.581–0.646. The reported equilibrium peaks use the variance of the conflict count computed directly from the estimated density. Log counts exclude the empty bin k=1. The fitted high-energy tail is inadequate for a negative-temperature study.
