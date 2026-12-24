"""Two further figures: the profiles Phi_m by quadrature, and one run of the walk with the coupling of the
large-weight section. Both are small computations."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
RES = os.path.join(HERE, "out")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COLS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#777777"]


def tv(c, m, nq=1200, nz=601):
    """max over z of E[Phi(z) - Phi(z - c/G)], G ~ Gamma(m, 1)."""
    u = np.linspace(-32.0, math.log(m + 40 + 10 * math.sqrt(m)), nq)
    g = np.exp(u)
    wt = np.exp(m * u - g - gammaln(m))
    wt /= wt.sum()
    z = np.linspace(-4.0, 8.0, nz)
    return float((ndtr(z) - ndtr(z[:, None] - c / g) @ wt).max())


def profiles():
    s = np.linspace(-3.0, 3.0, 61)
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    with open(os.path.join(RES, "phim.json"), encoding="utf-8") as f:
        ref = json.load(f)
    worst = 0.0
    for m, col in zip((1, 2, 4, 8, 64), COLS):
        v = [tv(math.exp(-x) / 2, m) for x in s]
        ax.plot(s, v, color=col, label=r"$m=%d$" % m)
        for sv, val in zip(ref["svals"], ref["m%d" % m]):
            worst = max(worst, abs(tv(math.exp(-sv) / 2, m) - val))
    print("largest difference from phim.json %.2e" % worst)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$\Phi_m(s)$")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.savefig(os.path.join(FIG, "profiles.pdf"))
    plt.close(fig)


def coupling(n=10000, m=1000, L=3, runs=5, seed=1224):
    t_end = int(math.floor(1.5 * n * math.log(n)))
    v0 = t_end - (L + 1) * n
    v1 = v0 + L * n
    chi = 1.0 / (n * (n - 1))
    rng = np.random.default_rng(seed)
    base_w, base_u, lams = None, None, []
    for run in range(runs):
        u, w = m, m
        path_t, path_w, path_u = [], [], []
        coin = rng.random((v0, 2)).tolist()
        for t in range(v0):
            if t % 200 == 0:
                path_t.append(t / n)
                path_w.append(w / n)
                path_u.append(u / m)
            a, b = coin[t]
            up = chi * w * (n - w)
            if a < up:
                u += b < (m - u) / (n - w)
                w += 1
            elif a < up + chi * w * (w - 1):
                u -= b < u / w
                w -= 1
        up_, wp = int(rng.hypergeometric(m, n - m, w)), w
        lam_t, lam = [], []
        coin = rng.random((t_end - v0, 3)).tolist()
        for k, t in enumerate(range(v0, t_end)):
            if t % 100 == 0:
                path_t.append(t / n)
                path_w.append(w / n)
                path_u.append(u / m)
                lam_t.append(t / n)
                lam.append(abs(u - up_))
            a, b, c = coin[k]
            if t < v1 or u == up_:
                c = b
            up = chi * w * (n - w)
            if a < up:
                u += b < (m - u) / (n - w)
                up_ += c < (m - up_) / (n - wp)
                w += 1
                wp += 1
            elif a < up + chi * w * (w - 1):
                u -= b < u / w
                up_ -= c < up_ / wp
                w -= 1
                wp -= 1
        lam_t.append(t_end / n)
        lam.append(abs(u - up_))
        lams.append((lam_t, lam))
        if run == 0:
            base_w, base_u = (path_t, path_w), path_u
        print("run", run, "Lambda at v0", lam[0], "at end", lam[-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.4))
    a1.plot(base_w[0], base_w[1], color=COLS[0], label=r"$w_t/n$")
    a1.plot(base_w[0], base_u, color=COLS[1], label=r"$u_t/m$")
    a1.axhline(0.5, color=COLS[4], lw=0.6, ls="--")
    a1.set_xlabel(r"$t/n$")
    a1.set_ylim(0, 1.02)
    a1.legend(loc="lower right")
    for (lt, lv), col in zip(lams, COLS):
        a2.step(lt, lv, where="post", color=col, lw=0.9)
    a2.axvline(v1 / n, color=COLS[4], lw=0.6, ls="--")
    a2.set_xlabel(r"$t/n$")
    a2.set_ylabel(r"$|\Lambda_t|$")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "coupling.pdf"))
    plt.close(fig)
    print("v0/n %.3f v1/n %.3f t/n %.3f" % (v0 / n, v1 / n, t_end / n))


if __name__ == "__main__":
    profiles()
    coupling()
