"""Figures and numbers that are new in the two-document version (main paper).

Usage (from the paper folder):
    python analysis/make_paper_figures.py  RESULTS_DIR

Writes
    figures/paper_fig1_overview.pdf   the one-figure summary of the whole study
    figures/paper_fig2_dynamics.pdf   stability, period asymptotics, stiffness, cost
    analysis/paper_numbers.json       every new number quoted in the main paper

Inputs: the V05 full-run results folder and analysis/numbers.json (written by
make_figures.py). The dynamics panels use small illustrative Radau solves of the
uncoupled modified oscillator (seconds of CPU time); no experimental result is
recomputed.
"""

import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.stats import spearmanr

RESULTS = os.path.abspath(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
NUM = json.load(open(os.path.join(HERE, "numbers.json")))
OUT = {}

# ---------------- style (identical to make_figures.py) ----------------
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a897f", "axes.linewidth": 0.8,
    "xtick.color": "#4a4a45", "ytick.color": "#4a4a45",
    "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "none",
    "legend.facecolor": "white",
})
INK, MUTED, GRID = "#1f1f1c", "#6b6a63", "#e1e0d9"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8ad"
FULL = 6.8
DELAYS = np.arange(120.0, 201.0, 5.0)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def headline(ax, letter, text):
    ax.set_title(r"$\mathbf{" + letter + "}$  " + text, loc="left", fontsize=9)


# =============================================================================
# Part 1. Dynamics of the uncoupled modified oscillator
#   x'' + alpha (x - v1)(x - v2) x' + g(x) = 0,  g(x) = x (x + d)(x + e)/(d e)
# =============================================================================
V, D, E = 0.2, 1.0, 3.0                      # v2 = -v1 = V
g = lambda x: x * (x + D) * (x + E) / (D * E)
gprime = lambda x: ((x + D) * (x + E) + x * (x + E) + x * (x + D)) / (D * E)
G = lambda x: (x**4 / 4 + (D + E) * x**3 / 3 + D * E * x**2 / 2) / (D * E)   # potential
F = lambda x: x**3 / 3 - V * V * x                                            # Lienard function
Fp = lambda x: x * x - V * V

# ---- equilibria and their linear type ---------------------------------------
eq = []
for x0 in (0.0, -D, -E):
    damping = (x0 + V) * (x0 - V)            # coefficient of alpha in the linearized damping
    eq.append({"x": x0, "g_prime": gprime(x0), "damping_coeff": damping})
OUT["equilibria"] = eq

# ---- weak damping: Pontryagin energy balance --------------------------------
def turning_point(A):
    Ea = G(A)
    return Ea, brentq(lambda x: G(x) - Ea, -0.999, -1e-12)


def balance(A):
    Ea, xm = turning_point(A)
    return quad(lambda x: Fp(x) * math.sqrt(max(2 * (Ea - G(x)), 0.0)), xm, A, limit=400)[0]


def conservative_period(A):
    Ea, xm = turning_point(A)
    f = lambda x: 1.0 / math.sqrt(max(2 * (Ea - G(x)), 1e-300))
    return 2 * (quad(f, xm, 0, limit=400)[0] + quad(f, 0, A, limit=400)[0])


A_star = brentq(balance, 0.2, 0.4)
T0 = conservative_period(A_star)
OUT["weak_damping"] = {"amplitude_max": A_star, "amplitude_min": turning_point(A_star)[1],
                       "period_units": T0, "period_ms": 100 * T0}

# ---- strong damping: relaxation limit ---------------------------------------
xR = brentq(lambda x: F(x) - F(-V), V + 1e-9, 2.0)
xL = brentq(lambda x: F(x) - F(V), -2.0, -V - 1e-9)
c_right = quad(lambda x: Fp(x) / g(x), V, xR)[0]
c_left = quad(lambda x: abs(Fp(x) / g(x)), xL, -V)[0]
c_relax = c_right + c_left
OUT["relaxation"] = {"x_jump_right": xR, "x_jump_left": xL, "c_units_per_alpha": c_relax,
                     "c_right": c_right, "c_left": c_left}

# ---- numerical limit cycles: period, amplitude, Jacobian eigenvalues --------
def cycle(alpha):
    rhs = lambda t, y: [y[1], -alpha * Fp(y[0]) * y[1] - g(y[0])]
    up = lambda t, y: y[0]
    up.direction = 1
    t_end = max(400.0, 2500.0 / max(alpha, 0.2)) + 6 * (7 + 0.08 * alpha)
    s = solve_ivp(rhs, (0, t_end), [0.1, 0.1], method="Radau", rtol=1e-9, atol=1e-11,
                  events=up, dense_output=True)
    tc = s.t_events[0]
    T = float(np.mean(np.diff(tc[-4:])))
    t = np.linspace(tc[-3], tc[-1], 20000)
    x, y = s.sol(t)
    lam = np.array([np.linalg.eigvals(np.array([[0.0, 1.0],
                                                [-gprime(a) - 2 * alpha * a * b, -alpha * Fp(a)]]))
                    for a, b in zip(x[::10], y[::10])])
    lam_max = float(np.abs(lam).max())
    return {"alpha": alpha, "period_units": T, "period_ms": 100 * T, "x_max": float(x.max()),
            "x_min": float(x.min()), "lambda_max": lam_max, "stiffness_index": T * lam_max,
            "x": x[::20].tolist(), "y": y[::20].tolist()}


ALPHAS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500]
cyc = {a: cycle(a) for a in ALPHAS}
OUT["cycles"] = [{k: v for k, v in c.items() if k not in ("x", "y")} for c in cyc.values()]

# second-order weak-damping coefficient: T = T0 (1 + kappa alpha^2), fitted on alpha <= 10
small = [a for a in ALPHAS if 1 <= a <= 10]
kappa = np.polyfit([a**2 for a in small], [cyc[a]["period_units"] / T0 - 1 for a in small], 1)[0]
# relaxation correction: T - c alpha = C alpha^(-1/3), fitted on alpha >= 100
big = [a for a in ALPHAS if a >= 100]
C13 = float(np.mean([(cyc[a]["period_units"] - c_relax * a) * a ** (1 / 3) for a in big]))
OUT["fits"] = {"kappa": float(kappa), "C_minus_third": C13,
               "relax_check": [{"alpha": a, "numerical": cyc[a]["period_units"],
                                "asymptotic": c_relax * a + C13 * a ** (-1 / 3)} for a in big]}
# detuning of the uncoupled ventricle relative to the atrium (alpha_A = 2)
TA = cyc[2]["period_units"]
OUT["detuning"] = {str(a): cyc[a]["period_units"] / TA - 1 for a in (3, 30, 100, 500)}

# =============================================================================
# Part 2. What stiffness does to cost and to surrogate/decision fidelity (saved data)
# =============================================================================
ev = json.load(open(os.path.join(RESULTS, "evaluation_hearts.json")))["accepted"]
hearts = pd.DataFrame([{"heart": i + 1, "alpha_v": h["alpha_v"], "runtime": h["runtime_seconds"],
                        "rhs": h["rhs_evaluations"]} for i, h in enumerate(ev)])
AVs = np.array([h["intervals_ms"] for h in ev])
edges = [3.0, 3.0 * 10 ** (1 / 3), 3.0 * 10 ** (2 / 3), 30.0001]
labels = ["3-6.5", "6.5-14", "14-30"]
hearts["band"] = pd.cut(hearts.alpha_v, edges, labels=labels)
rho_rt = spearmanr(hearts.alpha_v, hearts.runtime)[0]
cases = pd.concat([pd.read_csv(f, usecols=["repetition", "training_size", "heart", "alpha_v",
                                            "mae_ms", "consequential", "category",
                                            "fom_preferred_ms", "gp_preferred_ms"])
                   for f in sorted(glob.glob(os.path.join(RESULTS, "cases_*.csv.gz")))],
                  ignore_index=True)
cases["band"] = pd.cut(cases.alpha_v, edges, labels=labels)
mid = cases[cases.training_size.isin([16, 24, 32])]
acc = cases[cases.mae_ms < 1]
OUT["stiffness_impact"] = {
    "spearman_runtime_alpha": float(rho_rt),
    "bands": [{"band": b,
               "hearts": int((hearts.band == b).sum()),
               "runtime_median_s": float(hearts[hearts.band == b].runtime.median()),
               "rhs_median": float(hearts[hearts.band == b].rhs.median()),
               "mae_median_16_32": float(mid[mid.band == b].mae_ms.median()),
               "consequential_pct_16_32": float(100 * mid[mid.band == b].consequential.mean()),
               "consequential_pct_mae_lt_1": float(100 * acc[acc.band == b].consequential.mean()),
               "comparisons_mae_lt_1": int((acc.band == b).sum())} for b in labels]}

# =============================================================================
# Figure 3. Stability of the simulations under parameter changes (saved FOM output only)
#   (a) heart-mean AV interval, (b) within-patient range of the AV interval, both over the
#   1,000 evaluation patients; (c) the 200-beat sequences of three neighbouring patients.
# =============================================================================
Kc = np.array([h["coupling"] for h in ev])
av_mean = AVs.mean(axis=1)
av_range = AVs.max(axis=1) - AVs.min(axis=1)
fig = plt.figure(figsize=(FULL, 2.5))
# panel (a), gap, panel (b), gap, colour bar, gap, panel (c): the gaps hold the axis labels
gs3 = fig.add_gridspec(1, 7, width_ratios=[1, 0.42, 1, 0.07, 0.05, 0.66, 1.2], wspace=0, left=0.07, right=0.995)
axs = [fig.add_subplot(gs3[0, 0]), fig.add_subplot(gs3[0, 2]), fig.add_subplot(gs3[0, 6])]
cax = fig.add_subplot(gs3[0, 4])
for ax, yv, ylab, letter, title in [(axs[0], av_mean, "mean AV interval (ms)", "a", "Mean AV interval"),
                                     (axs[1], av_range, "beat-to-beat range (ms)", "b", "Beat-to-beat range")]:
    sc = ax.scatter(hearts.alpha_v, yv, c=Kc, cmap="viridis", s=5, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"ventricular damping $\alpha_V$")
    ax.set_ylabel(ylab)
    ax.set_axisbelow(True)
    ax.grid(True)
    headline(ax, letter, title)
cb = fig.colorbar(sc, cax=cax)
cb.set_label("coupling $K$", fontsize=8)
cb.ax.tick_params(labelsize=7)
# three neighbouring patients near the centre of the parameter range
z = np.column_stack([(np.log(hearts.alpha_v) - np.log(hearts.alpha_v).mean()) / np.log(hearts.alpha_v).std(),
                     (Kc - Kc.mean()) / Kc.std()])
centre = np.array([0.0, 0.0])
idx = np.argsort(((z - centre) ** 2).sum(axis=1))[:3]
ax = axs[2]
for j, col in zip(idx, [BLUE, ORANGE, AQUA]):
    ax.plot(np.arange(1, 201), AVs[j], color=col, lw=1.0,
            label=rf"$\alpha_V={hearts.alpha_v.iloc[j]:.2f}$, $K={Kc[j]:.3f}$")
ax.set_xlabel("beat")
ax.set_ylabel("AV interval (ms)")
ax.legend(loc="upper left", fontsize=6.5, ncol=1)
lo, hi = AVs[idx].min(), AVs[idx].max()
ax.set_ylim(lo - 2, hi + 0.55 * (hi - lo))
ax.grid(True)
headline(ax, "c", "Neighbouring patients")
save(fig, "paper_fig3_stability")
OUT["stability_neighbours"] = [{"heart": int(j) + 1, "alpha_v": float(hearts.alpha_v.iloc[j]), "coupling": float(Kc[j]),
                                "mean_av": float(av_mean[j]), "range_av": float(av_range[j])} for j in idx]

# =============================================================================
# Figure 2. Dynamics: phase plane, period asymptotics, stiffness index, cost
# =============================================================================
fig, axs = plt.subplots(2, 2, figsize=(FULL, 5.0))
ax = axs[0, 0]
for a, col, lab in [(2, BLUE, r"$\alpha=2$ (atrium)"), (30, AQUA, r"$\alpha=30$"), (200, ORANGE, r"$\alpha=200$")]:
    c = cyc[a]
    ax.plot(c["x"], c["y"], color=col, lw=1.3, label=lab)
ax.plot([0], [0], "o", mfc="white", mec=INK, ms=5)
ax.plot([-1], [0], "x", color=INK, ms=6, mew=1.4)
ax.annotate("source (origin)", (0, 0), (-0.42, 1.55), fontsize=7.5, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.annotate("saddle", (-1, 0), (-1.08, 0.25), fontsize=7.5, color=MUTED)
ax.set_xlim(-1.15, 0.6)
ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$\dot x$")
ax.legend(loc="lower left", fontsize=7)
ax.grid(True)
headline(ax, "a", "Limit cycles around the unstable origin")

ax = axs[0, 1]
al = np.array(ALPHAS); Tn = np.array([cyc[a]["period_ms"] for a in ALPHAS])
ax.axvspan(3, 30, color=GRAY, alpha=0.25, lw=0)
ax.text(9.5, 1450, "studied\nrange", ha="center", fontsize=7, color=MUTED)
aa = np.logspace(np.log10(0.5), np.log10(500), 200)
ax.plot(aa[aa <= 40], 100 * T0 * (1 + kappa * aa[aa <= 40]**2), color=BLUE, lw=1.0, ls="--",
        label=r"weak damping: $T_0(1+\kappa\alpha^2)$")
ax.plot(aa[aa > 20], 100 * (c_relax * aa[aa > 20] + C13 * aa[aa > 20] ** (-1 / 3)), color=ORANGE,
        lw=1.0, ls="--", label=r"relaxation: $c\,\alpha + C\alpha^{-1/3}$")
ax.plot(al, Tn, "o", color=INK, ms=3.5, label="numerical period")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(500, 6000)
ax.set_xlabel(r"damping $\alpha$"); ax.set_ylabel("period (ms)")
ax.legend(loc="upper left", fontsize=7)
ax.grid(True, which="major")
headline(ax, "b", "Period: two asymptotic regimes")

ax = axs[1, 0]
S = np.array([cyc[a]["stiffness_index"] for a in ALPHAS])
ax.axvspan(3, 30, color=GRAY, alpha=0.25, lw=0)
ax.plot(aa[aa > 20], 100 * 0 + c_relax * aa[aa > 20] * 0.12 * aa[aa > 20], color=ORANGE, lw=1.0, ls="--",
        label=r"relaxation limit $0.12\,c\,\alpha^2$")
ax.plot(al, S, "o", color=INK, ms=3.5, label=r"$S=T\,\max|\lambda|$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"damping $\alpha$"); ax.set_ylabel(r"stiffness index $S$")
ax.legend(loc="upper left", fontsize=7)
ax.grid(True, which="major")
headline(ax, "c", "Stiffness grows like $\\alpha^2$")

ax = axs[1, 1]
ax.scatter(hearts.alpha_v, hearts.runtime, s=5, color=BLUE, alpha=0.55, lw=0)
ax.set_xscale("log")
ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"ventricular damping $\alpha_V$"); ax.set_ylabel("CPU time per heart (s)")
ax.grid(True)
headline(ax, "d", "Cost of one FOM solve rises with $\\alpha_V$")
fig.tight_layout(h_pad=1.2, w_pad=1.6)
save(fig, "paper_fig2_dynamics")

# =============================================================================
# Figure 1. The whole study in one figure
# =============================================================================
by = pd.DataFrame(NUM["by_size"])
fits = pd.read_csv(os.path.join(RESULTS, "fit_summary.csv"))
robust = pd.read_csv(os.path.join(RESULTS, "robust_all.csv"))
strata = NUM["strata"]
pred = np.load(os.path.join(RESULTS, "gp_predictions_01.npz"))
ex = cases[(cases.repetition == 1) & (cases.consequential == 1) & (cases.mae_ms < 1)].sort_values("mae_ms").iloc[0]
h = int(ex.heart) - 1
gp = pred[f"size_{int(ex.training_size)}"][h]
OUT["overview_example"] = {"heart": int(ex.heart), "size": int(ex.training_size), "mae": float(ex.mae_ms),
                           "fom": float(ex.fom_preferred_ms), "gp": float(ex.gp_preferred_ms),
                           "fom_peak": float(AVs[h].max()), "gp_peak": float(gp.max())}

fig = plt.figure(figsize=(FULL, 5.2))
gsp = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.30)

ax = fig.add_subplot(gsp[0, 0])
beats = np.arange(1, 201)
ax.plot(beats, AVs[h], color="#9a998f", lw=2.6, label="full model (FOM)")
ax.plot(beats, gp, color=ORANGE, lw=0.9, label="GP surrogate")
top = AVs[h].max()
for dd in DELAYS:
    if abs(dd - top) < 10:
        ax.axhline(dd, color=GRID, lw=0.8)
ax.axhline(ex.fom_preferred_ms, color=INK, lw=1.0, ls=":")
ax.axhline(ex.gp_preferred_ms, color=ORANGE, lw=1.0, ls=":")
ax.text(4, ex.fom_preferred_ms + 0.4, f"FOM chooses {ex.fom_preferred_ms:.0f} ms", va="bottom", fontsize=7, color=INK)
ax.text(4, ex.gp_preferred_ms + 0.4, f"GP chooses {ex.gp_preferred_ms:.0f} ms (one beat now paced)", va="bottom", fontsize=7, color=ORANGE)
ax.set_xlim(0, 200)
ax.set_ylim(top - 13, top + 7.5)
ax.set_xlabel("beat"); ax.set_ylabel("AV interval (ms)")
ax.legend(loc="lower right", fontsize=7, ncol=2)
headline(ax, "a", f"One patient: error {ex.mae_ms:.3f} ms, different decision")

ax = fig.add_subplot(gsp[0, 1])
for s in sorted(fits.training_size.unique()):
    y = fits[fits.training_size == s].mean_mae_ms
    ax.scatter(np.full(len(y), s), y, s=9, color=BLUE, alpha=0.45, lw=0)
ax.plot(by["size"], by["mae_mean"], color=BLUE, lw=1.4, marker="o", ms=3.5, label="mean of 10 fits")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(by["size"], [str(s) for s in by["size"]])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.axhline(1.0, color=MUTED, lw=0.8, ls="--")
ax.text(90, 1.25, "1 ms", fontsize=7, color=MUTED)
ax.set_xlabel("training patients"); ax.set_ylabel("MAE (ms), log scale")
ax.legend(loc="upper right", fontsize=7)
ax.grid(True, which="major")
headline(ax, "b", "The surrogate becomes very accurate")

ax = fig.add_subplot(gsp[1, 0])
labs = ["0-1", "1-2", "2-5", "5-10", "10-20", r"$>$20"]
xs = np.arange(len(strata))
cons = np.array([100 * s["consequential"][0] for s in strata])
clo = np.array([100 * s["consequential"][1] for s in strata]); chi = np.array([100 * s["consequential"][2] for s in strata])
anyd = np.array([100 * s["any"][0] for s in strata])
ax.bar(xs, anyd, width=0.62, color=GRAY, label="any change of preferred delay")
ax.bar(xs, cons, width=0.62, color=ORANGE, label="harmful change (consequential)")
ax.errorbar(xs, cons, yerr=[cons - clo, chi - cons], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
for x_, c_, h_ in zip(xs, cons, anyd):
    ax.text(x_, h_ + 2.5, f"{c_:.1f}%", ha="center", fontsize=6.8, color=ORANGE)
ax.set_xticks(xs, labs)
ax.set_xlabel("prediction error for that patient, MAE (ms)")
ax.set_ylabel("% of predictions")
ax.set_ylim(0, 112)
ax.legend(loc="upper left", fontsize=7)
headline(ax, "c", "Decisions change even below 1 ms of error")

ax = fig.add_subplot(gsp[1, 1])
w = 0.38
sz = by["size"].tolist()
xi = np.arange(len(sz))
d2 = 100 * by["consequential_mean"].to_numpy()
reg = [100 * robust[robust.training_size == s].probability_regret.max() for s in sz]
ax.bar(xi - w / 2, d2, width=w, color=ORANGE, label="individual decision (D2): patients harmed")
ax.bar(xi + w / 2, reg, width=w, color=BLUE, label="population decision (D3): regret")
ax.text(xi[-1] + 0.2, 12, "D3 regret $\\leq 0.1\\%$\nat every size", ha="right", fontsize=7, color=BLUE)
ax.set_ylim(0, 40)
ax.set_xticks(xi, [str(s) for s in sz])
ax.set_xlabel("training patients")
ax.set_ylabel("% of patients")
ax.legend(loc="upper right", fontsize=7)
headline(ax, "d", "Individual decision fragile, population decision robust")
save(fig, "paper_fig1_overview")

json.dump(OUT, open(os.path.join(HERE, "paper_numbers.json"), "w"), indent=1, default=float)
print(json.dumps({k: OUT[k] for k in ["weak_damping", "relaxation", "fits", "detuning", "stiffness_impact",
                                      "overview_example"]}, indent=1, default=float))
print([(c["alpha"], round(c["period_ms"], 1), round(c["lambda_max"], 2), round(c["stiffness_index"], 1),
        round(c["x_min"], 3), round(c["x_max"], 3)) for c in OUT["cycles"]])
