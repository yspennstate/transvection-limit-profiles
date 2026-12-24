"""Limit profile for three-qubit gates with the small values of W resolved.
W has the law of exp(-r T)(W_1+...+W_J), T exponential of rate kappa, J >= 2 with the law of the number of
non-identity outputs. The sum S is sampled by population dynamics and the factor exp(-r T) is integrated exactly:
W^(-alpha) = S^(-alpha)/U with U uniform. Writes out/k3tail.json."""
import json
import math
import os

import numpy as np
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
SVALS = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
R, KAP = 27 / 7, 18 / 7
ALPHA, SIGMA, C3 = KAP / R, math.sqrt(3 / 16), 0.5408435761986
P3 = 27 / 54                      # P(J=3 | J>=2); P(J=2) is the rest


def sums(W, rng, n):
    N = len(W)
    S = W[rng.integers(0, N, n)] + W[rng.integers(0, N, n)]
    three = rng.random(n) < P3
    S[three] += W[rng.integers(0, N, int(three.sum()))]
    return S


def profile(S):
    la = np.linspace(math.log(1e-10), math.log(1e4), 6000)
    a = np.exp(la)
    zs = np.linspace(-1, 9, 401)
    tab = []
    for z in zs:
        h = ndtr(z - a) / a
        seg = 0.5 * (h[1:] + h[:-1]) * np.diff(la)
        tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        tab.append(ndtr(z) - a * tail)     # E Phi(z - a/U)
    tab = np.array(tab)
    out = []
    for s in SVALS:
        x = math.log(C3 / SIGMA) - KAP * s - ALPHA * np.log(S)
        pos = np.clip((x - la[0]) / (la[1] - la[0]), 0, len(la) - 1.000001)
        i = pos.astype(int)
        f = pos - i
        wt = (np.bincount(i, 1 - f, len(la)) + np.bincount(i + 1, f, len(la))) / len(S)
        out.append(float((tab @ wt).max()))
    return out


res = {"svals": SVALS}
for seed in (1, 2):
    rng = np.random.default_rng(seed)
    pool = np.ones(1_000_000)
    for _ in range(60):
        pool = np.exp(-R * rng.exponential(1 / KAP, len(pool))) * sums(pool, rng, len(pool))
        pool /= pool.mean()
    res["run%d" % seed] = profile(sums(pool, rng, 4_000_000))
    print(seed, " ".join("%.5f" % v for v in res["run%d" % seed]), flush=True)
with open(os.path.join(HERE, "out", "k3tail.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
