"""Limit profile of the walk from m ones, Phi_m(s) = d_TV(N, N + exp(-s)/(2 Gamma_m)), for small m.
Writes out/phim.json and prints the gap between two samples of W and the k=3 limit."""
import json
import math
import os

import numpy as np
from scipy.special import gammaln, ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "out")
SVALS = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]


def tv(c, m, nq=6000, nz=4001):
    """max over z of E[Phi(z) - Phi(z - c/G)], G ~ Gamma(m, 1), quadrature in log G."""
    u = np.linspace(-32.0, math.log(m + 40 + 10 * math.sqrt(m)), nq)
    g = np.exp(u)
    wt = np.exp(m * u - g - gammaln(m)) * (u[1] - u[0])
    wt /= wt.sum()
    z = np.linspace(-4.0, 8.0, nz)
    vals = np.array([float(np.dot(wt, ndtr(x) - ndtr(x - c / g))) for x in z])
    return float(vals.max())


out = {"svals": SVALS}
for m in (1, 2, 4, 8, 64):
    out["m%d" % m] = [tv(math.exp(-s) / 2, m) for s in SVALS]
    print(m, " ".join("%.4f" % v for v in out["m%d" % m]))
with open(os.path.join(RES, "phim.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)

with open(os.path.join(RES, "k3law.json"), encoding="utf-8") as f:
    K = json.load(f)
for key in ("sample1", "sample2"):
    d = max(abs(a - b) for a, b in zip(K[key]["profile"], K["M1200"]["profile"]))
    print(key, "max gap to M1200 %.5f" % d)
print("M600 vs M1200 %.5f" % max(abs(a - b) for a, b in zip(K["M600"]["profile"], K["M1200"]["profile"])))
print("C3", K["C"])
