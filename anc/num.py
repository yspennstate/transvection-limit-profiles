"""Numerics for the paper on limit profiles. 

Usage:  python num.py <part>    parts: checks  limit  k3law  chains  density  starts  circuits
Results go to out/<part>.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, ndtr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SVALS = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)


# ------------------------------------------------------------------ models

def binom(n, k):
    return math.comb(n, k)


def gate_data(k, D=4):
    nu = [0.0] + [binom(k, i) * (D - 1) ** i / (D ** k - 1) for i in range(1, k + 1)]
    xs = 1 - 1 / D
    q = xs / (1 - D ** (-k))
    r = k * (k * q - 1)
    kap = k * (1 - nu[1])
    return dict(nu=nu, xs=xs, r=r, kap=kap, gam=1 / r + 1 / (2 * kap), q=q)


MODELS = {
    "walk": dict(xs=0.5, r=1.0, kap=1.0, gam=1.5),
    "gate2": gate_data(2),
    "gate3": gate_data(3),
    "brown": dict(xs=0.75, r=6.0, kap=6.0, gam=0.25),
}


def rates(model, n):
    """jump size d -> array of rates on states w = 1..n (time unit: n steps, or t for Brownian)."""
    w = np.arange(1, n + 1, dtype=float)
    if model == "walk":
        return {1: w * (n - w) / (n - 1), -1: w * (w - 1) / (n - 1)}
    if model == "brown":
        return {1: 6 * w * (n - w) / n, -1: 2 * w * (w - 1) / n}
    k = int(model[-1])
    nu = MODELS[model]["nu"]
    out = {d: np.zeros(n) for d in range(-(k - 1), k)}
    wi = np.arange(1, n + 1)
    lC = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    for j in range(1, k + 1):
        ok = (wi >= j) & (n - wi >= k - j)
        h = np.zeros(n)
        x = wi[ok].astype(float)
        h[ok] = np.exp(gammaln(x + 1) - gammaln(j + 1) - gammaln(x - j + 1)
                       + gammaln(n - x + 1) - gammaln(k - j + 1) - gammaln(n - x - (k - j) + 1) - lC)
        for i in range(1, k + 1):
            if i != j:
                out[i - j] += n * h * nu[i]
    return out


def stationary(n, xs):
    w = np.arange(1, n + 1)
    lp = (gammaln(n + 1) - gammaln(w + 1) - gammaln(n - w + 1)
          + w * math.log(xs) + (n - w) * math.log(1 - xs))
    p = np.exp(lp)
    return p / p.sum()


class Chain:
    """Forward equations p' = p Q with Crank-Nicolson and a short implicit-Euler start."""

    def __init__(self, n, rr):
        self.n = n
        K = max(abs(d) for d in rr)
        self.K = K
        # A = Q^T in banded storage: ab[K + row - col, col]
        ab = np.zeros((2 * K + 1, n))
        for d, a in rr.items():
            col = np.arange(n)
            row = col + d
            ok = (row >= 0) & (row < n)
            ab[K + d, col[ok]] += a[ok]
            ab[K, col] -= np.where(ok, a, 0.0)
        self.ab = ab

    def mul(self, p):
        K, ab = self.K, self.ab
        out = ab[K] * p
        for d in range(1, K + 1):
            out[d:] += ab[K + d, :-d] * p[:-d]
            out[:-d] += ab[K - d, d:] * p[d:]
        return out

    def step(self, p, dt, euler=False):
        th = 1.0 if euler else 0.5
        M = -th * dt * self.ab
        M[self.K] += 1.0
        rhs = p if euler else p + 0.5 * dt * self.mul(p)
        return solve_banded((self.K, self.K), M, rhs, check_finite=False)

    def run(self, p, times, dt):
        """yield the law at each of the increasing times."""
        t = 0.0
        first = True
        for T in times:
            if first:
                for _ in range(8):
                    p = self.step(p, dt / 16, euler=True)
                t += dt / 2
                first = False
            m = max(1, int(math.ceil((T - t) / dt)))
            h = (T - t) / m
            for _ in range(m):
                p = self.step(p, h)
            t = T
            yield p


# ------------------------------------------------------------------ limit profiles

def tv_mixture(a, V, weights):
    """d_TV(N, N + a V), V given by nodes and weights: max over z of E[Phi(z) - Phi(z - aV)]."""
    def neg(z):
        return -float(np.sum(weights * (ndtr(z) - ndtr(z - a * V))))
    zs = np.linspace(-6, 14, 801)
    vals = [neg(z) for z in zs]
    i = int(np.argmin(vals))
    res = minimize_scalar(neg, bounds=(zs[max(i - 1, 0)], zs[min(i + 1, len(zs) - 1)]), method="bounded",
                          options=dict(xatol=1e-10))
    return -res.fun


def exp_nodes(N=6000):
    """quadrature for W ~ Exp(1): substitution w = exp(u)."""
    u = np.linspace(-32, 4.2, N)
    w = np.exp(u)
    wt = np.exp(-w) * w * (u[1] - u[0])
    wt[0] += 1 - math.exp(-w[0])
    return w, wt / wt.sum()


def Cconst(model):
    """x* - x(u) ~ C exp(-kappa u) for the solution of x' = F(x), x(u) ~ exp(r u)."""
    md = MODELS[model]
    xs, r, kap = md["xs"], md["r"], md["kap"]
    if model in ("walk", "gate2", "brown"):
        return xs ** 2
    k, q = 3, md["q"]
    F = lambda x: k * (q * (1 - (1 - x) ** k) - x)
    u0 = math.log(1e-7) / r
    # second order term of x(u) = X + c2 X^2, X = exp(r u)
    F2 = -k * q * 3
    c2 = F2 / r
    x0 = 1e-7 + c2 * 1e-14
    u1 = 16.0 / kap
    sol = solve_ivp(lambda u, x: [F(x[0])], (u0, u1), [x0], rtol=1e-13, atol=1e-15, method="DOP853")
    x1 = sol.y[0, -1]
    return (xs - x1) * math.exp(kap * u1)


def limit_profile(model, svals, W, wt):
    md = MODELS[model]
    sig = math.sqrt(md["xs"] * (1 - md["xs"]))
    V = Cconst(model) * W ** (-md["kap"] / md["r"])
    return [tv_mixture(math.exp(-md["kap"] * s) / sig, V, wt) for s in svals]


# ------------------------------------------------------------------ law of W for three-site gates

def law_Z(M=600, nsteps=4000):
    """law of the branching population for k=3 qubit gates at the time t with exp(r t) = M."""
    md = MODELS["gate3"]
    r, nu = md["r"], md["nu"]
    t1 = math.log(M) / r
    Zmax = int(30 * M)
    z = np.arange(1, Zmax + 1, dtype=float)
    rr = {1: 3 * z * nu[2], 2: 3 * z * nu[3]}
    ch = Chain(Zmax, rr)
    p = np.zeros(Zmax)
    p[0] = 1.0
    out = next(ch.run(p, [t1], t1 / nsteps))
    return z, out, math.exp(-r * t1)


def compress(W, wt, nb=2500):
    """merge quadrature nodes into narrow bins of log W, keeping the weighted mean of each bin."""
    lw = np.log(np.maximum(W, 1e-14))
    edges = np.linspace(lw.min(), lw.max() + 1e-9, nb + 1)
    i = np.clip(np.searchsorted(edges, lw, side="right") - 1, 0, nb - 1)
    m = np.bincount(i, wt, nb)
    f = np.bincount(i, wt * W, nb)
    ok = m > 0
    return f[ok] / m[ok], m[ok] / m[ok].sum()


def k3_nodes(M, nsteps):
    """nodes for W = exp(-r t)(W_1+...+W_{Z_t}); given Z_t = z the sum is replaced by a gamma variable
    with the same mean z and variance (5/3) z (its density at zero then has exponent near the true 2/3)."""
    from scipy.special import roots_genlaguerre
    z, p, sc = law_Z(M, nsteps)
    var = 8.0 / 3.0 - 1.0
    Ws, wts = [], []
    for i in range(40):
        x, w = roots_genlaguerre(24, (i + 1) / var - 1)
        Ws.append(sc * var * x)
        wts.append(p[i] * w / w.sum())
    gh, gw = np.polynomial.hermite_e.hermegauss(9)
    gw = gw / gw.sum()
    keep = (p > 1e-13) & (z > 40)
    z, p = z[keep], p[keep]
    Ws.append((sc * (z[:, None] + np.sqrt(z * var)[:, None] * gh[None, :])).ravel())
    wts.append((p[:, None] * gw[None, :]).ravel())
    W = np.concatenate(Ws)
    wt = np.concatenate(wts)
    return compress(W, wt / wt.sum())


def k3_sample_nodes(N, seed):
    """independent check: population dynamics for W = exp(-r T) (W_1 + ... + W_J)."""
    rng = np.random.default_rng(seed)
    pool = np.ones(N)
    md = MODELS["gate3"]
    r, kap = md["r"], md["kap"]
    for _ in range(80):
        J = rng.integers(2, 4, size=N)
        S = pool[rng.integers(0, N, size=N)] + pool[rng.integers(0, N, size=N)]
        S += np.where(J == 3, pool[rng.integers(0, N, size=N)], 0.0)
        pool = np.exp(-r * rng.exponential(1 / kap, size=N)) * S
        pool /= pool.mean()
    return compress(pool, np.full(N, 1.0 / N))


def part_k3law():
    out = {}
    out["C"] = Cconst("gate3")
    for M, ns in ((300, 3000), (600, 4000), (1200, 6000)):
        W, wt = k3_nodes(M, ns)
        out["M%d" % M] = dict(meanW=float(np.sum(wt * W)), EW2=float(np.sum(wt * W * W)),
                              profile=limit_profile("gate3", SVALS, W, wt))
        print(M, out["M%d" % M], flush=True)
    for seed in (1, 2):
        W, wt = k3_sample_nodes(400000, seed)
        out["sample%d" % seed] = dict(EW2=float(np.sum(wt * W * W)), profile=limit_profile("gate3", SVALS, W, wt))
        print(seed, out["sample%d" % seed], flush=True)
    save("k3law", out)


def part_limit():
    W, wt = exp_nodes()
    out = {m: limit_profile(m, SVALS, W, wt) for m in ("walk", "gate2")}
    out["brown"] = limit_profile("brown", [s / 6 for s in SVALS], W, wt)
    W2, wt2 = exp_nodes(12000)
    out["walk_check"] = limit_profile("walk", SVALS, W2, wt2)
    grid = [round(-2.5 + 0.1 * i, 2) for i in range(61)]
    out["grid"] = grid
    for m in ("walk", "gate2", "brown"):
        out[m + "_grid"] = limit_profile(m, [s / 6 for s in grid] if m == "brown" else grid, W, wt)
    W3, wt3 = k3_nodes(600, 4000)
    out["gate3"] = limit_profile("gate3", SVALS, W3, wt3)
    out["gate3_grid"] = limit_profile("gate3", grid, W3, wt3)
    for k, v in out.items():
        if not k.endswith("grid"):
            print(k, ["%.4f" % x for x in v])
    save("limit", out)


# ------------------------------------------------------------------ finite n

def dist_series(model, n, svals, dt, m0=1):
    md = MODELS[model]
    rr = rates(model, n)
    pi = stationary(n, md["xs"])
    p = np.zeros(n)
    p[m0 - 1] = 1.0
    if model == "brown":
        ch = Chain(n, rr)
        # for the Brownian model s is kappa (t - gamma log n)
        times = [max(0.0, md["gam"] * math.log(n) + s / md["kap"]) for s in svals]
        return [0.5 * float(np.abs(q - pi).sum()) for q in ch.run(p, times, dt)]
    # discrete steps, exactly: p <- p P with one step = 1/n time unit
    moves = [(d, a / n) for d, a in rr.items() if a.any()]
    stay = 1.0 - sum(a for _, a in moves)
    out, t = [], 0
    for s in svals:
        T = int(math.floor(n * (md["gam"] * math.log(n) + s)))
        while t < T:
            q = p * stay
            for d, a in moves:
                if d > 0:
                    q[d:] += p[:-d] * a[:-d]
                else:
                    q[:d] += p[-d:] * a[-d:]
            p = q
            t += 1
        out.append(0.5 * float(np.abs(p - pi).sum()))
    return out


def part_chains():
    out = {"svals": SVALS}
    grid = [round(-2.5 + 0.25 * i, 2) for i in range(25)]
    out["grid"] = grid
    for model in ("walk", "gate2", "gate3", "brown"):
        for n in (100, 1000, 4000, 16000):
            vals = dist_series(model, n, SVALS, 1e-3)
            out["%s_%d" % (model, n)] = vals
            print(model, n, ["%.4f" % v for v in vals], flush=True)
        for n in (100, 1000, 10000):
            out["%s_%d_grid" % (model, n)] = dist_series(model, n, grid, 2e-3)
        print(model, "grid done", flush=True)
    half = dist_series("brown", 4000, SVALS, 5e-4)
    out["brown_4000_halfdt"] = half
    print("brown dt check", max(abs(a - b) for a, b in zip(half, out["brown_4000"])), flush=True)
    save("chains", out)


def part_density():
    """law of sqrt n (x* - |A|/n) at time gamma log n + s from the exact chain, and its limit."""
    out = {}
    y = np.linspace(-2.5, 6.0, 341)
    W, wt = exp_nodes(3000)
    for model in ("walk", "gate2"):
        md = MODELS[model]
        xs, sig = md["xs"], math.sqrt(md["xs"] * (1 - md["xs"]))
        n = 4000
        rr = rates(model, n)
        moves = [(d, a / n) for d, a in rr.items() if a.any()]
        stay = 1.0 - sum(a for _, a in moves)
        p = np.zeros(n)
        p[0] = 1.0
        t = 0
        yw = math.sqrt(n) * (xs - np.arange(1, n + 1) / n)
        rec = {"y": y.tolist()}
        for s in (-1.0, 0.0, 1.0):
            T = int(math.floor(n * (md["gam"] * math.log(n) + s)))
            while t < T:
                q = p * stay
                for d, a in moves:
                    if d > 0:
                        q[d:] += p[:-d] * a[:-d]
                    else:
                        q[:d] += p[-d:] * a[-d:]
                p = q
                t += 1
            order = np.argsort(yw)
            dens = np.interp(y, yw[order], p[order] * math.sqrt(n), left=0, right=0)
            a = Cconst(model) * W ** (-md["kap"] / md["r"]) * math.exp(-md["kap"] * s)
            lim = [float(np.sum(wt * np.exp(-0.5 * ((v - a) / sig) ** 2))) / (sig * math.sqrt(2 * math.pi)) for v in y]
            rec["n_s%g" % s] = dens.tolist()
            rec["lim_s%g" % s] = lim
        rec["stationary"] = (np.exp(-0.5 * (y / sig) ** 2) / (sig * math.sqrt(2 * math.pi))).tolist()
        out[model] = rec
    save("density", out)


# ------------------------------------------------------------------ full state of the walk, general start

def walk_full(n, m, times_steps):
    """exact discrete-time chain of (ones inside the initial support, ones outside), start a=m, b=0."""
    a = np.arange(m + 1, dtype=float)[:, None]
    b = np.arange(n - m + 1, dtype=float)[None, :]
    w = a + b
    c = 1.0 / (n * (n - 1.0))
    upa = w * (m - a) * c
    upb = w * (n - m - b) * c
    dna = a * np.maximum(w - 1, 0) * c
    dnb = b * np.maximum(w - 1, 0) * c
    stay = 1 - upa - upb - dna - dnb
    lC = lambda N, k: gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1)
    pi = np.exp(lC(m, a) + lC(n - m, b) - n * math.log(2))
    pi[0, 0] = 0.0
    pi /= pi.sum()
    p = np.zeros((m + 1, n - m + 1))
    p[m, 0] = 1.0
    out, t = [], 0
    for T in times_steps:
        for _ in range(T - t):
            q = p * stay
            q[1:, :] += (p * upa)[:-1, :]
            q[:, 1:] += (p * upb)[:, :-1]
            q[:-1, :] += (p * dna)[1:, :]
            q[:, :-1] += (p * dnb)[:, 1:]
            p = q
        t = T
        out.append(0.5 * float(np.abs(p - pi).sum()))
    return out


def part_starts():
    out = {"svals": [-2 + 0.25 * i for i in range(21)]}
    for n in (64, 256):
        steps = [int(math.floor(n * (1.5 * math.log(n) + s))) for s in out["svals"]]
        for m in (1, 2, 4, 8, n // 4, n // 2, n - 1, n):
            out["n%d_m%d" % (n, m)] = walk_full(n, m, steps)
            print(n, m, ["%.3f" % v for v in out["n%d_m%d" % (n, m)][::4]], flush=True)
    for n in (64, 128):
        t0 = int(math.floor(n * 1.5 * math.log(n)))
        out["allm_%d" % n] = [walk_full(n, m, [t0])[0] for m in range(1, n + 1)]
        v = out["allm_%d" % n]
        print("worst m at s=0, n=%d:" % n, 1 + int(np.argmax(v)), max(v), flush=True)
    save("starts", out)


# ------------------------------------------------------------------ identities and single circuits

def part_checks():
    out = {}
    rng = np.random.default_rng(3)
    worst_U = 0.0
    worst_q = -1e9
    for _ in range(20000):
        n = int(rng.integers(3, 400))
        m = int(rng.integers(1, n + 1))
        a = int(rng.integers(0, m + 1))
        b = int(rng.integers(0, n - m + 1))
        w = a + b
        if w == 0:
            continue
        jumps = [((m - a) * w, 1, 1), ((n - m - b) * w, 0, 1), (a * (w - 1), -1, -1), ((w - a) * (w - 1) - 0, 0, -1)]
        jumps[3] = (b * (w - 1), 0, -1)
        drift = sum(c * (da - m / n * dw) for c, da, dw in jumps) / (n * (n - 1))
        second = sum(c * (da - m / n * dw) ** 2 for c, da, dw in jumps) / (n * (n - 1))
        U = a - m * w / n
        worst_U = max(worst_U, abs(drift + U * (2 * w - 1) / (n * (n - 1))))
        k = min(m, n - m)
        worst_q = max(worst_q, second * n - 2 * k)
    out["imbalance_drift_error"] = worst_U
    out["imbalance_second_moment_excess"] = worst_q
    for k in (2, 3, 4):
        for D in (4, 9, 25):
            md = gate_data(k, D)
            nu, xs = md["nu"], md["xs"]
            # a(x*) = sum D^2 l_D(x*) against 2 kappa x*(1-x*)
            ax = 0.0
            for j in range(1, k + 1):
                h = binom(k, j) * xs ** j * (1 - xs) ** (k - j)
                ax += sum(h * nu[i] * (i - j) ** 2 for i in range(1, k + 1))
            out["a_k%d_D%d" % (k, D)] = ax - 2 * md["kap"] * xs * (1 - xs)
    out["brown_a"] = (6 * .75 * .25 + 2 * .75 ** 2) - 2 * 6 * 3 / 16
    print(out)
    save("checks", out)


def part_circuits():
    """two-qubit Clifford gates on random pairs: the support size of one evolved Pauli string is one
    trajectory of the weight chain (the Clifford group moves a non-identity two-site Pauli uniformly)."""
    md = MODELS["gate2"]
    n, ncirc = 4000, 2000
    r = md["r"]
    rng = np.random.default_rng(11)
    svals = np.round(np.arange(-4.0, 5.01, 0.25), 2)
    steps = [int(math.floor(n * (math.log(n) / r + s))) for s in svals]
    w = np.ones(ncirc, dtype=np.int64)
    rows = np.zeros((len(svals), ncirc))
    t = 0
    pairs = n * (n - 1) / 2
    for i, T in enumerate(steps):
        while t < T:
            u = rng.random(ncirc)
            p1 = w * (n - w) / pairs          # one site of the pair occupied
            p2 = w * (w - 1) / 2 / pairs      # both occupied
            # one occupied -> both with probability 9/15, stays one otherwise
            up = p1 * 0.6
            down = p2 * 0.4                   # both occupied -> exactly one: 6/15
            w = w + (u < up) - ((u >= up) & (u < up + down))
            t += 1
        rows[i] = w / n
    xs = md["xs"]
    a = xs * np.exp(-r * svals)
    Wn, wt = exp_nodes()
    mean_th = [float(np.sum(wt * (xs * Wn / (xs * np.exp(-r * s) + Wn)))) / xs for s in svals]
    ks = {}
    for s in (0.0, 1.5):
        i = int(np.argmin(np.abs(svals - s)))
        v = np.sort(rows[i])
        cdf = 1 - np.exp(-(v * xs * np.exp(-r * s) / np.maximum(xs - v, 1e-12)))
        cdf[v >= xs] = 1.0
        ecdf = np.arange(1, ncirc + 1) / ncirc
        ks["s=%g" % s] = float(np.max(np.maximum(np.abs(ecdf - cdf), np.abs(ecdf - 1 / ncirc - cdf))))
    out = dict(n=n, ncirc=ncirc, svals=svals.tolist(), sample=rows[:, :40].tolist(),
               mean=(rows.mean(axis=1) / xs).tolist(), mean_limit=mean_th, ks=ks,
               ks_5pct=1.358 / math.sqrt(ncirc))
    print("mean diff", max(abs(x - y) for x, y in zip(out["mean"], out["mean_limit"])), ks, out["ks_5pct"])
    save("circuits", out)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        globals()["part_" + part]()
