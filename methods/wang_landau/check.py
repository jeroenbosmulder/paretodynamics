"""Numerical checks on the saved Tazuku 01 density and front."""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

root = Path(__file__).resolve().parent
k, log_g = np.loadtxt(root / "log_counts.csv", delimiter=",", skiprows=1).T
assert np.array_equal(k[:3], [0, 2, 3]) and np.all(np.diff(k) > 0)
np.testing.assert_allclose(np.exp(log_g[:3]), [1, 153, 934])
np.testing.assert_allclose(logsumexp(log_g), 51*np.log(9), atol=1e-9, rtol=0)
np.testing.assert_allclose(np.exp(log_g-logsumexp(log_g)) @ k, 841/9, atol=1e-7, rtol=0)
t = np.linspace(.28, .9, 4001)
weights = log_g[None, :] - k[None, :]/t[:, None]
lz = logsumexp(weights, axis=1)
p = np.exp(weights-lz[:, None])
e = p @ k
s = lz + e/t
var = np.sum(p * (k[None, :]-e[:, None])**2, axis=1)
np.testing.assert_allclose(np.gradient(e, s)[1:-1], t[1:-1], rtol=1e-5)
ts, te = [t[np.argmax(var/t**j)] for j in (3, 2)]
assert .4 < ts < te < .45
print("Calibration and dE/dS checked. Peak temperatures", ts, te)

# Compare the actual sampler with a fixed checkpoint from the original run.
from sampling import low_counts, walk, SAVE
np.testing.assert_array_equal(low_counts(),np.loadtxt(root/"low.txt"))
np.testing.assert_allclose(walk(0,SAVE)[0],np.loadtxt(root/"run0.txt")[0],atol=1e-8,rtol=1e-10)
print("Exact counts and first ten million proposals checked")
