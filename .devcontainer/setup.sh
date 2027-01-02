#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${VIRTUAL_ENV:?Expected the Paretodynamics virtual environment}/bin:$PATH"

python -m pip install --disable-pip-version-check -r methods/requirements.txt 'jupyterlab>=4,<5'
python -m ipykernel install --user --name paretodynamics --display-name "Python (Paretodynamics)"
python - <<'PY'
import ipykernel, jupyterlab, matplotlib, numba, numpy, pandas, scipy
from jupyter_client.kernelspec import KernelSpecManager

kernel = KernelSpecManager().get_kernel_spec("paretodynamics")
print("Paretodynamics ready:", kernel.argv[0])
PY
