# Paretodynamics in GitHub Codespaces

On the GitHub branch containing this guide, select **Code → Codespaces → Create codespace**. If the codespace already existed before the configuration was added, switch to this branch, save your work and run **Codespaces: Rebuild Container** from the Command Palette.

Wait for the environment to finish installing. Open a notebook and choose **Python (Paretodynamics)** in the kernel picker if prompted. The Python interpreter is `/opt/paretodynamics/bin/python`. The setup installs JupyterLab and the packages from [methods/requirements.txt](methods/requirements.txt). It starts no experiments.

## First run

- [Wang–Landau](methods/wang_landau/Wang-Landau.ipynb) follows Appendix D. Select **Run All** with the defaults for the archived comparison and a short replay. Set `REPLAY = True` for the detailed first walk or `FULL = True` for all 3.52 billion proposals. On a two-core machine, change `WORKERS` to 2 for the full run.
- [Block mean field annealing](methods/bmfa/BMFA.ipynb) uses saved trajectories by default. Set `rerun = True` for a fresh solve.
- For the cell MFA replay, run the following in a terminal from the repository root. It writes `replay.npy` in the Wang–Landau directory.

```bash
(cd methods/wang_landau && python replay.py)
```

Open each notebook in its original folder so relative paths resolve. For the JupyterLab interface, open [Your codespaces](https://github.com/codespaces) and choose **Open in JupyterLab** from the codespace menu.

If setup was interrupted, run `bash .devcontainer/setup.sh` from the repository root. Stop the codespace when finished to end compute usage.
