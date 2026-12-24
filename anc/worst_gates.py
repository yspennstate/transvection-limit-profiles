"""Two-qubit gate model: exact distance of the law of the support from equilibrium, for every initial size m.

State (a, b) = occupied sites inside and outside the initial support S0. By permutation symmetry the distance of
the (a, b) law from its stationary value is the distance of the law of the whole support vector. One step picks
an unordered pair; if it is not empty, its new occupation is (1,0), (0,1), (1,1) with probability 1/5, 1/5, 3/5.
Times are floor(n (5/4 log n + s)).
Usage: python worst_gates.py [n ...]; the saved output is out/worst_gates.json.
 Output: worst m and the distances at m = 1 for n = 64, 128, 256."""
import json
import math
import sys

import numpy as np
from scipy.special import gammaln

SVALS = [-1.0, 0.0, 2.0]


def kernel(n, m):
    """Transition weights of the (a, b) chain: {(da, db): array of probabilities over the grid} for the moves."""
    a = np.arange(m + 1, dtype=float)[:, None] * np.ones((1, n - m + 1))
    b = np.ones((m + 1, 1)) * np.arange(n - m + 1, dtype=float)[None, :]
    cnt = (a, m - a, b, (n - m) - b)
    inside = (1, 1, 0, 0)
    occ = (1, 0, 1, 0)
    tot = n * (n - 1) / 2.0
    moves = {}
    for s in range(4):
        for t in range(s, 4):
            if occ[s] == 0 and occ[t] == 0:
                continue
            num = cnt[s] * (cnt[s] - 1) / 2.0 if s == t else cnt[s] * cnt[t]
            pr = np.maximum(num, 0.0) / tot
            for o1, o2, w in ((1, 0, 0.2), (0, 1, 0.2), (1, 1, 0.6)):
                da = db = 0
                for cls, new in ((s, o1), (t, o2)):
                    if inside[cls]:
                        da += new - occ[cls]
                    else:
                        db += new - occ[cls]
                if (da, db) != (0, 0):
                    moves[(da, db)] = moves.get((da, db), 0.0) + w * pr
    stay = 1.0 - sum(moves.values())
    return moves, stay


def step(p, moves, stay):
    q = p * stay
    na, nb = p.shape
    for (da, db), w in moves.items():
        flow = p * w
        q[max(da, 0):na + min(da, 0), max(db, 0):nb + min(db, 0)] += \
            flow[max(-da, 0):na + min(-da, 0), max(-db, 0):nb + min(-db, 0)]
    return q


def stationary(n, m, x):
    def binom(k):
        j = np.arange(k + 1)
        return np.exp(gammaln(k + 1) - gammaln(j + 1) - gammaln(k - j + 1)
                      + j * math.log(x) + (k - j) * math.log(1 - x))
    pi = np.outer(binom(m), binom(n - m))
    pi[0, 0] = 0
    return pi / pi.sum()


def distances(n, m):
    times = [int(math.floor(n * (1.25 * math.log(n) + s))) for s in SVALS]
    p = np.zeros((m + 1, n - m + 1))
    p[m, 0] = 1.0
    moves, stay = kernel(n, m)
    pi = stationary(n, m, 0.75)
    t, out = 0, []
    for T in times:
        while t < T:
            p = step(p, moves, stay)
            t += 1
        out.append(float(0.5 * np.abs(p - pi).sum()))
    return out


if __name__ == "__main__":
    res = {"svals": SVALS}
    for n in [int(a) for a in sys.argv[1:]] or [64, 128, 256]:
        rows = [distances(n, m) for m in range(1, n + 1)]
        worst = [1 + max(range(n), key=lambda i: rows[i][j]) for j in range(len(SVALS))]
        res["n%d" % n] = {"worst": worst, "m1": rows[0], "m2": rows[1]}
        print("n", n, "worst m", worst, "m=1", ["%.4f" % v for v in rows[0]], "m=2", ["%.4f" % v for v in rows[1]],
              flush=True)
    print("JSON " + json.dumps(res))
