# Wang–Landau sampling for Tazuku 01

Open [Wang-Landau.ipynb](Wang-Landau.ipynb) from this directory in Jupyter. The notebook follows Appendix D.1–D.7 for Tazuku 01. Install the dependencies below in the kernel environment. Run all cells in order. Numba compiles the sampling loops on first use.

| Notebook setting | What runs |
| --- | --- |
| Defaults | Replay the first 10 million proposals, then use archived data for plots and all four fits. |
| `REPLAY = True` | Replay seed 0 for 220 million proposals. Check all 22 log checkpoints, 2,200 flatness measurements and three histogram snapshots. |
| `ENUMERATE = True` | Count completions up to four conflicts by backtracking. |
| `FULL = True` | Enable both options, regenerate the uniform sample and run both eight-walk ensembles (3.52 billion proposals). Adjust `WORKERS` to limit parallelism. |

The notebook writes figures, counts and equal-entropy comparisons to `results/`. Repeated runs replace generated files there. The repository inputs stay unchanged. The MFA and BMFA trajectories are overlays from `Sudoku-front.csv`.

- D.2 uses `flatness.csv` and `snapshots.txt` recorded before resets. KL uses 94 attainable bins. The original flatness rule retains the denominator 95.
- D.3–D.4 reconstruct the original estimate from eight final log ratios, exact counts through three conflicts, and the uniform tail. The fourth count is withheld.
- D.5–D.6 use `restricted.txt` (seeds 7301–7308, first zero trial, number of zero trials, final log ratios relative to bin 2). The sampler rejects proposed solutions. The estimator restores one solution and fits the other counts with or without a mean constraint.
- D.7 returns to the original unrestricted walks and uses only the total number of fillings to normalize the ratios. Bin 1 is structurally impossible. A zero log ratio for bin 0 sets the reference, leaving its absolute count unknown. The positive-temperature front is undefined below its fitted limiting entropy.

## Original command-line workflow

From `methods/wang_landau` with Python 3.12 or a compatible environment:

    python -m pip install -r ../requirements.txt
    python run_analysis.py

The default uses the saved sampling logs and refreshes the derived tables and figures. Add `--compare` for the cell MFA replay and temperature overlay. Add `--resample` to rerun all 1.76 billion proposals and replace the ten raw count files first. Both options can be combined. For a separate copy call `sampling.sample("results")`. Use `python check.py` to validate the fitted density.

## Counting and calibration

These programs are specific to the supplied puzzle. Every filled board preserves the clues. Cost counts each equal unordered pair once per shared row, column or block. The DFS enumerates boards within conflict budgets 0 to 3, giving cumulative counts. Energy 1 is impossible and is skipped in the histogram flatness test. The pilot run including this empty bin was discarded. Each production Wang–Landau style walk uses 220 million symmetric one-digit proposals, initially adding 0.02 to the log weight of the visited bin. The increment halves on histogram flatness, then switches to 95 divided by iteration number. Logs contain iteration, increment, then estimated log multiplicities relative to energy zero. A sentinel of -1000 denotes the empty bin. Energies 94 and higher share a bin, split by conditional frequencies from five million independent uniform boards. Unobserved tail levels are omitted.

The central estimate averages the eight final log histograms before calibration. The first four counts are replaced by exact ones. A shared intercept and linear tilt in log multiplicities for remaining energies enforce total count 9^51 and uniform mean energy 841/9. These endpoint constraints are inputs. Individual runs undergo the same calibration. The run range excludes common systematic errors such as incomplete mixing, shared tail data and calibration bias. It is not a confidence interval. The estimate is intended for nonnegative inverse temperatures only.

For log partition function L(beta)=log sum_k g(k) exp(-beta k), E=-L', S=L+beta E. Given S, solve for beta by root finding. The two heuristic curves are used only for comparison, interpolating at the first downward crossing of each entropy. reference.npz key M comes from the original MFA 0.9 experiment and trajectory.csv from the previous dense Block MFA run. Empty comparisons indicate no crossing.

Independent check in bound.py: split f into row, column and block costs. For each family j, log Z_j is computable by counting within each of nine disjoint units and multiplying their partition functions. For every distribution of entropy s and every b>0, nonnegative KL divergence to that family's Gibbs law gives E_j >= (s - log Z_j(b))/b. Optimize each family separately and sum the three bounds. This is loose because different families need not have compatible minimizers. lower_bound.csv reports numerical evaluations, not interval arithmetic certificates. No sampled counts enter the bound.

## Comparisons

The cell MFA replay uses seed 0, cooling factor 0.999, initialization and weights from the original module, and vectorized cell updates. It reconstructs the Figure 5 experiment. The historical random trace is not required.

The input comes from `../../data/tazuku-01.txt`. Comparison traces are read from `../bmfa`. The two relative paths keep the model inputs separate from the figure overlays. The solver uses no heuristic trace to fit the density. Cell MFA uses temperature-group averages. Block MFA uses the last state per stage. Differences are divided by the actual temperature interval and assigned to its higher endpoint. For Block MFA the peak spans 0.581–0.646. The reported equilibrium peaks use the variance of the conflict count computed directly from the estimated density. Log counts exclude the empty bin k=1. The fitted high-energy tail is inadequate for a negative-temperature study.
