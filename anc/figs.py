"""Draws the figures of the paper from out/*.json into ../figures/."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

BLUE, RED, GREEN, GREY, GOLD = "#0072B2", "#D55E00", "#009E73", "#777777", "#E69F00"


def load(name):
    with open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


L, C = load("limit"), load("chains")
MARKS = [(100, "o", RED), (1000, "s", GREEN), (10000, "^", GOLD)]


def finite(ax, model, every=1):
    g = np.array(C["grid"])
    for n, mk, col in MARKS:
        v = np.array(C["%s_%d_grid" % (model, n)])
        ax.plot(g[::every], v[::every], mk, ms=3.2, mfc="none", mew=0.8, color=col, label=r"$n=%d$" % n)


def fig_walk():
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.plot(L["grid"], L["walk_grid"], color=BLUE, label=r"limit $\Phi(s)$")
    finite(ax, "walk")
    ax.set_xlabel(r"$s$, where $t=\lfloor\frac{3}{2}n\log n+sn\rfloor$")
    ax.set_ylabel("distance from equilibrium")
    ax.set_xlim(-2.6, 3.5)
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.savefig(os.path.join(FIG, "walk.pdf"))
    plt.close(fig)


def fig_circuits_profiles():
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.2), sharey=True)
    for ax, model, title, xl in ((axes[0], "gate2", r"two-qubit gates", r"$s$"),
                                 (axes[1], "gate3", r"three-qubit gates", r"$s$"),
                                 (axes[2], "brown", r"Brownian model", r"$6(t-\frac{1}{4}\log n)$")):
        ax.plot(L["grid"], L[model + "_grid"], color=BLUE, label="limit")
        finite(ax, model, every=2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xl)
        ax.set_xlim(-2.6, 3.5)
        ax.set_ylim(-0.02, 1.04)
    axes[0].set_ylabel("distance of the size law")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "circuit_profiles.pdf"))
    plt.close(fig)


def fig_density():
    D = load("density")["gate2"]
    y = np.array(D["y"])
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.0), sharey=True)
    for ax, s in zip(axes, ("-1", "0", "1")):
        ax.plot(y, D["stationary"], color=GREY, ls="--", label="equilibrium")
        ax.plot(y, D["lim_s" + s], color=BLUE, label="limit law")
        ax.plot(y[::6], np.array(D["n_s" + s])[::6], "o", ms=2.6, mfc="none", mew=0.7, color=RED, label=r"$n=4000$")
        ax.set_title(r"$s=%s$" % s, fontsize=9)
        ax.set_xlabel(r"$\sqrt{n}\,(x_*-|A|/n)$")
        ax.set_xlim(-2, 5.5)
    axes[0].set_ylabel("density")
    axes[2].legend(fontsize=7)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "density.pdf"))
    plt.close(fig)


def fig_circuits():
    Q = load("circuits")
    s = np.array(Q["svals"])
    sample = np.array(Q["sample"])
    xs, r = 0.75, 1.2
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    ax = axes[0]
    for j in range(25):
        ax.plot(s, sample[:, j] / xs, color=BLUE, lw=0.5, alpha=0.55)
    ax.plot(s, 1 / (1 + xs * np.exp(-r * s)), color="black", lw=1.4, ls="--", label=r"$x(s)/x_*$, no delay")
    ax.set_title("25 single Clifford circuits", fontsize=9)
    ax.set_xlabel(r"$s=\tau-(\log n)/r$")
    ax.set_ylabel(r"$|A|/(x_*n)$")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    ax.plot(s, Q["mean_limit"], color=BLUE, label=r"$1-\lambda e^{\lambda}E_1(\lambda)$")
    ax.plot(s[::2], np.array(Q["mean"])[::2], "o", ms=3, mfc="none", mew=0.8, color=RED, label="mean of 2000 circuits")
    ax.plot(s, 1 / (1 + xs * np.exp(-r * s)), color="black", lw=1.0, ls="--", label=r"$x(s)/x_*$")
    ax.set_title("average over circuits", fontsize=9)
    ax.set_xlabel(r"$s=\tau-(\log n)/r$")
    ax.legend(fontsize=7.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "circuits.pdf"))
    plt.close(fig)


def fig_starts():
    S = load("starts")
    s = np.array(S["svals"])
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    g = np.array(L["grid"])
    keep = (g >= -2) & (g <= 3)
    ax.plot(g[keep], np.array(L["walk_grid"])[keep], color="black", lw=1.0, ls="--", label=r"limit $\Phi(s)$")
    for m, col, mk in ((1, BLUE, "o"), (2, RED, "s"), (4, GREEN, "^"), (8, GOLD, "v"), (64, GREY, "d")):
        ax.semilogy(s, S["n256_m%d" % m], mk + "-", ms=2.8, mfc="none", mew=0.7, lw=0.8, color=col,
                    label=r"$|x|=%d$" % m)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("distance from equilibrium")
    ax.set_ylim(1e-3, 1.3)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(FIG, "starts.pdf"))
    plt.close(fig)


def fig_error():
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ns = [100, 1000, 4000, 16000]
    for model, lab, col, mk in (("walk", "transvection walk", BLUE, "o"), ("gate2", "two-qubit gates", RED, "s"),
                                ("gate3", "three-qubit gates", GREEN, "^"), ("brown", "Brownian model", GOLD, "v")):
        err = [max(abs(a - b) for a, b in zip(C["%s_%d" % (model, n)], L[model])) for n in ns]
        ax.loglog(ns, err, mk + "-", ms=3.5, mfc="none", color=col, lw=0.9, label=lab)
        print(model, ["%.5f" % e for e in err])
    ref = np.array([100.0, 16000.0])
    ax.loglog(ref, 0.5 * ref ** -0.5, color="black", ls=":", lw=1.0, label=r"slope $-1/2$")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel("largest gap to the limit")
    ax.legend(fontsize=7.5)
    fig.savefig(os.path.join(FIG, "error.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_walk()
    fig_circuits_profiles()
    fig_density()
    fig_circuits()
    fig_starts()
    fig_error()
    for name in ("walk", "gate2", "gate3", "brown"):
        print(name, "limit", " ".join("%.4f" % v for v in L[name]))
        for n in (100, 1000, 4000, 16000):
            print(name, n, " ".join("%.4f" % v for v in C["%s_%d" % (name, n)]))
