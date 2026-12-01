"""Make every figure and every quoted number for the Paper 1 manuscript.

Usage (from the paper folder):
    python analysis/make_figures.py  RESULTS_DIR  PILOT_DIR  V05_CODE_DIR

RESULTS_DIR   paper1_v05_full_results   (V05 full run output)
PILOT_DIR     pilot_results             (p18 pilot output: period check)
V05_CODE_DIR  paper1_v05                (V05 modules; used only for the
              illustrative single-trajectory figures 3 and 4 and the
              decision-function illustration)

Writes figures/*.pdf and analysis/numbers.json. Everything here is computed
from saved outputs, except three small illustrative simulations (one classical
Van der Pol family, one uncoupled modified oscillator, one coupled heart) used
only to draw explanatory pictures. No experimental result depends on them.
"""

import glob
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

RESULTS, PILOT, CODE = (os.path.abspath(p) for p in sys.argv[1:4])
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, CODE)
from p14_pacing_policies import evaluate_nominal          # noqa: E402

# ----------------------------------------------------------------------------
# Style: Computer Modern to match the LaTeX text; validated palette (light).
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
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
RAMP4 = ["#6da7ec", "#2a78d6", "#184f95", "#0d366b"]          # validated ordinal
CAT_COLOURS = {"unacceptable": BLUE, "suboptimal": ORANGE,
               "missed_option": AQUA, "different_equal_cost": GRAY}
CAT_LABELS = {"unacceptable": "unacceptable delay", "suboptimal": "suboptimal delay",
              "missed_option": "missed acceptable option",
              "different_equal_cost": "different delay, equal cost"}
FULL, HALF = 6.8, 3.3
DELAYS = np.arange(120.0, 201.0, 5.0)
POLICY = dict(maximum_pacing_fraction=0.25, maximum_mean_activation_ms=175.0,
              pacing_weight=0.5, activation_reference_ms=200.0)
STRATA = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, np.inf)]
STRATUM_LABELS = ["0-1", "1-2", "2-5", "5-10", "10-20", "$>$20"]
N = {}                                  # every number quoted in the paper


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def panel_label(ax, text):
    """Prefix the axis title with a bold panel letter, left-aligned."""
    title = ax.get_title()
    ax.set_title("")
    ax.set_title(r"$\mathbf{" + text + "}$  " + title, loc="left")


def log_alpha_axis(ax):
    """Plain tick labels on a log-scaled alpha_V axis (no 4x10^0 minors)."""
    from matplotlib.ticker import NullFormatter
    ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.xaxis.set_minor_formatter(NullFormatter())


# ----------------------------------------------------------------------------
# Load the V05 results
# ----------------------------------------------------------------------------
cols = ["repetition", "training_size", "heart", "alpha_v", "coupling", "mae_ms",
        "rmse_ms", "max_abs_error_ms", "mean_error_ms", "category", "consequential",
        "decision_disagreement", "cost_regret", "pacing_change_pct",
        "activation_change_ms", "pacing_excess_pct", "activation_excess_ms",
        "fom_preferred_ms", "gp_preferred_ms", "acceptability_mismatches",
        "fom_acceptable_count", "delay_difference_ms"]
cases = pd.concat([pd.read_csv(f, usecols=cols)
                   for f in sorted(glob.glob(os.path.join(RESULTS, "cases_*.csv.gz")))],
                  ignore_index=True)
cases["stratum"] = pd.cut(cases.mae_ms, [s[0] for s in STRATA] + [np.inf],
                          right=False, labels=False)
evaluation = json.load(open(os.path.join(RESULTS, "evaluation_hearts.json")))
hearts = evaluation["accepted"]
AV = np.array([h["intervals_ms"] for h in hearts])
robust = pd.read_csv(os.path.join(RESULTS, "robust_all.csv"))
fits = pd.read_csv(os.path.join(RESULTS, "fit_summary.csv"))
gpfits = pd.read_csv(os.path.join(RESULTS, "gp_fits_all.csv"))
settings = json.load(open(os.path.join(RESULTS, "settings.json")))
sizes = sorted(cases.training_size.unique())
reps = sorted(cases.repetition.unique())
N["sizes"] = [int(s) for s in sizes]
N["repetitions"] = len(reps)
N["evaluation_hearts"] = len(hearts)
N["comparisons_total"] = int(len(cases))


# ----------------------------------------------------------------------------
# Crossed bootstrap over GP repetitions and evaluation hearts
# ----------------------------------------------------------------------------
def crossed_bootstrap(frame, group, value, B=2000, seed=1):
    """Ratio estimate sum(value)/count within each group, with a 95% interval
    from resampling repetitions and hearts independently (both with
    replacement). Returns {group: (estimate, low, high, n)}."""
    R = sorted(frame.repetition.unique()); H = sorted(frame.heart.unique())
    G = sorted(frame[group].dropna().unique())
    ri = {r: i for i, r in enumerate(R)}; hi = {h: i for i, h in enumerate(H)}
    gi = {g: i for i, g in enumerate(G)}
    n = np.zeros((len(R), len(H), len(G))); k = np.zeros_like(n)
    agg = frame.dropna(subset=[group]).groupby(["repetition", "heart", group])[value].agg(["size", "sum"])
    for (r, h, g), row in agg.iterrows():
        n[ri[r], hi[h], gi[g]] = row["size"]; k[ri[r], hi[h], gi[g]] = row["sum"]
    rng = np.random.default_rng(seed)
    boot = np.empty((B, len(G)))
    for b in range(B):
        rr = rng.integers(0, len(R), len(R)); hh = rng.integers(0, len(H), len(H))
        nn = n[rr][:, hh].sum((0, 1)); kk = k[rr][:, hh].sum((0, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot[b] = kk / nn
    est = k.sum((0, 1)) / n.sum((0, 1))
    out = {}
    for g, j in gi.items():
        lo, hi_ = np.nanquantile(boot[:, j], [0.025, 0.975])
        out[g] = (float(est[j]), float(lo), float(hi_), int(n[:, :, j].sum()))
    return out


# ----------------------------------------------------------------------------
# Numbers: population, accuracy, decisions, strata, magnitudes, mechanism
# ----------------------------------------------------------------------------
first = cases[(cases.repetition == reps[0]) & (cases.training_size == sizes[0])]
n_h = len(first)
infeasible = first.fom_preferred_ms.isna().sum()
all_ok = (first.fom_acceptable_count == len(DELAYS)).sum()
N["population"] = {
    "no_acceptable": float(infeasible / n_h), "all_acceptable": float(all_ok / n_h),
    "restricted": float((n_h - infeasible - all_ok) / n_h),
    "median_mean_av": float(np.median(AV.mean(1))),
    "p5_mean_av": float(np.percentile(AV.mean(1), 5)),
    "p95_mean_av": float(np.percentile(AV.mean(1), 95)),
    "median_sd_av": float(np.median(AV.std(1))),
    "median_range_av": float(np.median(AV.max(1) - AV.min(1))),
    "min_av": float(AV.min()), "max_av": float(AV.max()),
}
attempts = evaluation["attempted"]
N["population"]["candidates"] = len(attempts)
N["population"]["rejected"] = int(sum(a["status"] != "accepted" for a in attempts))
rt = np.array([h["runtime_seconds"] for h in hearts])
N["cost"] = {"fom_median_s": float(np.median(rt)), "fom_min_s": float(rt.min()),
             "fom_max_s": float(rt.max()), "fom_total_cpu_h": float(rt.sum() / 3600),
             "fom_rhs_median": float(np.median([h["rhs_evaluations"] for h in hearts]))}
pref = first.fom_preferred_ms.dropna()
N["population"]["preferred_delay_counts"] = {str(int(k)): int(v) for k, v in pref.value_counts().sort_index().items()}

# accuracy and decisions by training size (fit level, then across repetitions)
by_size = []
for s in sizes:
    f = fits[fits.training_size == s]
    g = gpfits[gpfits.training_size == s]
    c = cases[cases.training_size == s]
    row = {"size": int(s), "mae_mean": float(f.mean_mae_ms.mean()),
           "mae_min": float(f.mean_mae_ms.min()), "mae_max": float(f.mean_mae_ms.max()),
           "rmse_mean": float(f.mean_rmse_ms.mean()),
           "maxerr_median": float(c.max_abs_error_ms.median()),
           "heart_mae_median": float(c.mae_ms.median()),
           "heart_mae_p90": float(c.mae_ms.quantile(0.9)),
           "disagree_mean": float(f.fraction_disagreement.mean()),
           "disagree_min": float(f.fraction_disagreement.min()),
           "disagree_max": float(f.fraction_disagreement.max()),
           "consequential_mean": float(f.fraction_consequential.mean()),
           "consequential_min": float(f.fraction_consequential.min()),
           "consequential_max": float(f.fraction_consequential.max()),
           "ls_alpha_median": float(g.length_scale_log_alpha.median()),
           "ls_k_median": float(g.length_scale_coupling.median()),
           "fit_seconds_median": float(g.fit_seconds.median())}
    for cat in CAT_COLOURS:
        row[cat] = float(f["fraction_" + cat].mean())
    sd = f.fraction_consequential.std(ddof=1)
    half = 2.262 * sd / math.sqrt(len(f))          # t(0.975, 9)
    row["consequential_t_low"] = float(max(0.0, row["consequential_mean"] - half))
    row["consequential_t_high"] = float(row["consequential_mean"] + half)
    by_size.append(row)
N["by_size"] = by_size
N["gp_fits"] = {"count": int(len(gpfits)), "at_bound": int(gpfits.hyperparameter_at_bound.sum()),
                "with_warnings": int((gpfits.warning_count > 0).sum()),
                "lower_bound_collapse": int(((gpfits.length_scale_log_alpha <= 1.01e-3) |
                                             (gpfits.length_scale_coupling <= 1.01e-3)).sum())}

# strata with crossed-bootstrap CIs
cases["any"] = cases.decision_disagreement
cases["acc_mismatch"] = (cases.acceptability_mismatches > 0).astype(int)
for cat in CAT_COLOURS:
    cases["is_" + cat] = (cases.category == cat).astype(int)
strata = {}
for col in ["any", "consequential", "acc_mismatch"] + ["is_" + c for c in CAT_COLOURS]:
    strata[col] = crossed_bootstrap(cases, "stratum", col)
N["strata"] = []
for j, lab in enumerate(STRATUM_LABELS):
    row = {"stratum": lab, "cases": strata["any"][j][3],
           "fits": int(cases[cases.stratum == j].groupby(["repetition", "training_size"]).ngroups),
           "hearts": int(cases[cases.stratum == j].heart.nunique())}
    for col, res in strata.items():
        row[col] = res[j][:3]
    N["strata"].append(row)

# magnitude of consequences by stratum
mag = []
for j, lab in enumerate(STRATUM_LABELS):
    q = cases[(cases.stratum == j) & (cases.consequential == 1)]
    sub = q[q.category == "suboptimal"]; un = q[q.category == "unacceptable"]
    mag.append({"stratum": lab, "n_consequential": int(len(q)),
                "n_suboptimal": int(len(sub)), "n_unacceptable": int(len(un)),
                "n_missed": int((q.category == "missed_option").sum()),
                "sub_one_step": int((sub.delay_difference_ms == 5).sum()),
                "sub_pacing_median": float(sub.pacing_change_pct.median()) if len(sub) else None,
                "sub_pacing_q1": float(sub.pacing_change_pct.quantile(.25)) if len(sub) else None,
                "sub_pacing_q3": float(sub.pacing_change_pct.quantile(.75)) if len(sub) else None,
                "sub_pacing_max": float(sub.pacing_change_pct.max()) if len(sub) else None,
                "sub_activation_median": float(sub.activation_change_ms.median()) if len(sub) else None,
                "sub_regret_median": float(sub.cost_regret.median()) if len(sub) else None,
                "un_pacing_excess_median": float(un.pacing_excess_pct.median()) if len(un) else None,
                "un_pacing_excess_q1": float(un.pacing_excess_pct.quantile(.25)) if len(un) else None,
                "un_pacing_excess_q3": float(un.pacing_excess_pct.quantile(.75)) if len(un) else None,
                "un_activation_excess_max": float(un.activation_excess_ms.max()) if len(un) else None,
                "un_activation_only": int(((un.pacing_excess_pct.fillna(0) == 0)).sum()) if len(un) else 0})
N["magnitude"] = mag
acc2 = cases[cases.mae_ms < 2]
q2 = acc2[acc2.consequential == 1]
N["accurate"] = {"cases": int(len(acc2)), "consequential": int(len(q2)),
                 "hearts_with_consequential": int(q2.heart.nunique()),
                 "suboptimal": int((q2.category == "suboptimal").sum()),
                 "suboptimal_one_step": int(((q2.category == "suboptimal") & (q2.delay_difference_ms == 5)).sum()),
                 "unacceptable": int((q2.category == "unacceptable").sum()),
                 "missed": int((q2.category == "missed_option").sum()),
                 "pacing_change_median": float(q2[q2.category == "suboptimal"].pacing_change_pct.median()),
                 "activation_excess_max": float(q2[q2.category == "unacceptable"].activation_excess_ms.max())}
acc1 = cases[cases.mae_ms < 1]
N["accurate1"] = {"cases": int(len(acc1)), "share_of_all": float(len(acc1) / len(cases))}

# direction of disagreement for accurate predictions (asymmetry)
d2 = acc2[(acc2.decision_disagreement == 1) & acc2.fom_preferred_ms.notna() & acc2.gp_preferred_ms.notna()]
shorter = d2[d2.gp_preferred_ms < d2.fom_preferred_ms]; longer = d2[d2.gp_preferred_ms > d2.fom_preferred_ms]
N["asymmetry"] = {"gp_shorter": int(len(shorter)), "gp_longer": int(len(longer)),
                  "shorter_consequential": float(shorter.consequential.mean()) if len(shorter) else None,
                  "longer_consequential": float(longer.consequential.mean()) if len(longer) else None}

# mechanism: distance from each heart's highest beat to the nearest candidate delay
peak = AV.max(1)
margin = np.min(np.abs(peak[:, None] - DELAYS[None, :]), axis=1)
cases["margin"] = margin[cases.heart.values - 1]
MB = [0, 0.25, 0.5, 1.0, 2.5]
MB_LABELS = ["$<$0.25", "0.25-0.5", "0.5-1", "1-2.5"]
acc1 = cases[cases.mae_ms < 1].copy()
acc1["mbin"] = pd.cut(acc1.margin, MB, right=False, labels=False)
mech = crossed_bootstrap(acc1, "mbin", "consequential")
mech_any = crossed_bootstrap(acc1, "mbin", "decision_disagreement")
N["mechanism"] = [{"bin": MB_LABELS[int(j)], "estimate": mech[j][0], "low": mech[j][1],
                   "high": mech[j][2], "cases": mech[j][3],
                   "hearts": int(acc1[acc1.mbin == j].heart.nunique()),
                   "any": mech_any[j][:3]} for j in sorted(mech)]
N["margin_distribution"] = {"median": float(np.median(margin)),
                            "share_below_0_25": float((margin < 0.25).mean())}

# where errors fall in the sequence: max error vs MAE
N["maxerr_ratio_median"] = float((cases.max_abs_error_ms / cases.mae_ms).median())

# robust decision
rob = []
for s in sizes:
    r = robust[robust.training_size == s]
    rob.append({"size": int(s), "disagree": int(r.robust_disagreement.sum()), "fits": int(len(r)),
                "regret_mean": float(r.probability_regret.mean()),
                "regret_max": float(r.probability_regret.max()),
                "distinguishable": int(r.regret_distinguishable_from_zero.sum()),
                "overstatement_mean": float(r.gp_overstatement.mean()),
                "max_abs_prob_error_mean": float(r.max_abs_probability_error.mean()),
                "gp_choices": sorted({int(x) for x in r.gp_robust_ms})})
N["robust"] = rob
N["robust_fom_choice"] = sorted({float(x) for x in robust.fom_robust_ms})
N["robust_fom_prob"] = float(robust.fom_probability_at_fom_choice.iloc[0])
N["robust_fom_ci"] = [float(robust.fom_probability_ci_low.iloc[0]), float(robust.fom_probability_ci_high.iloc[0])]

# cost
gp16 = gpfits[gpfits.training_size == 16].fit_seconds.median()
N["cost"]["gp16_fit_s"] = float(gp16)
N["cost"]["gp128_fit_s"] = float(gpfits[gpfits.training_size == 128].fit_seconds.median())

# ----------------------------------------------------------------------------
# Figure 2: classical Van der Pol (reference computation, not the FOM)
# ----------------------------------------------------------------------------
def vdp(t, y, mu):
    return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]


fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={"width_ratios": [1, 1.6]})
mus = [0.12, 1.2, 10.0]
for mu, col in zip(mus, RAMP4[1:]):
    T = 60 + 20 * mu
    s = solve_ivp(vdp, (0, T), [2.0, 0.0], args=(mu,), method="Radau", rtol=1e-9,
                  atol=1e-11, max_step=0.05, dense_output=True)
    keep = s.t > T - 3 * (2 * np.pi if mu < 1 else 1.614 * mu + 7.0)
    axs[0].plot(s.y[0, keep], s.y[1, keep], color=col, lw=1.3, label=rf"$\mu={mu:g}$")
    tt = np.linspace(T - 30, T, 1500)
    axs[1].plot(tt - (T - 30), s.sol(tt)[0], color=col, lw=1.3, label=rf"$\mu={mu:g}$")
axs[0].set(xlabel="$x$", ylabel=r"$y=\dot x$", title="Limit cycles in the phase plane")
axs[0].set_ylim(-16, 16)
axs[1].set(xlabel="time (dimensionless)", ylabel="$x(t)$", title="Slow drift and fast jumps as $\\mu$ grows")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7)
for a in axs: a.grid(True)
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig02_classical_vdp")

# classical period table (used in Section 2 and the verification table)
def classical_period(mu):
    ev = lambda t, y, mu: y[0]; ev.direction = 1
    s = solve_ivp(vdp, (0, 80 + 40 * mu), [2, 0], args=(mu,), method="Radau",
                  events=ev, rtol=1e-10, atol=1e-12)
    t = s.t_events[0]; return float(np.diff(t[len(t) // 2:]).mean())


N["classical_period"] = {str(m): classical_period(m) for m in [0.04, 0.12, 0.4, 1.2, 2.0, 4.0, 8.0, 20.0]}

# ----------------------------------------------------------------------------
# Figure 3: the modified (Grudzinski-Zebrowski) oscillator, uncoupled
# ----------------------------------------------------------------------------
v1, v2, d, e = -0.2, 0.2, 1.0, 3.0
g = lambda x: x * (x + d) * (x + e) / (d * e)
f = lambda x, a: a * (x - v1) * (x - v2)
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.7))
x = np.linspace(-3.4, 1.2, 600)
axs[0].plot(x, g(x), color=BLUE, label=r"restoring term $g(x)$")
axs[0].plot(x, f(x, 1.0), color=ORANGE, label=r"damping factor $f(x)/\alpha$")
axs[0].axhline(0, color=MUTED, lw=0.8)
for xe, lab in [(0, "unstable\nfocus"), (-1, "saddle"), (-3, "stable\nequilibrium")]:
    axs[0].plot([xe], [0], "o", color=INK, ms=4)
    axs[0].annotate(lab, (xe, 0), xytext=(0, -30), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK)
axs[0].set(xlabel="$x$", ylabel="value", title="Terms and equilibria ($d=1$, $e=3$)", ylim=(-2.2, 3))
axs[0].legend(loc="upper left"); axs[0].grid(True)


def modified(t, y, a):
    return [y[1], -f(y[0], a) * y[1] - g(y[0])]


for a_, col in [(2.0, BLUE), (20.0, RAMP4[3])]:
    s = solve_ivp(modified, (0, 400), [0.1, 0.1], args=(a_,), method="Radau",
                  rtol=1e-9, atol=1e-11, max_step=0.04)
    keep = s.t > 300
    axs[1].plot(s.y[0, keep], s.y[1, keep], color=col, lw=1.3, label=rf"$\alpha={a_:g}$")
axs[1].plot([0, -1, -3], [0, 0, 0], "o", color=INK, ms=4)
axs[1].set(xlabel="$x$", ylabel=r"$\dot x$", title="Limit cycles around the unstable focus")
axs[1].legend(loc="upper left"); axs[1].grid(True)
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig03_modified_vdp")

# ----------------------------------------------------------------------------
# Figure 4: one coupled heart, events and AV intervals (illustration)
# ----------------------------------------------------------------------------
from p19_rate_variability import RateVaryingParameters, RateWobble, rate_varying_derivatives  # noqa
from p03_av_events import atrial_upward_crossing, ventricular_upward_crossing  # noqa
par = RateVaryingParameters(alpha_v=10.0, coupling=0.25, wobble=RateWobble())
s = solve_ivp(rate_varying_derivatives, (0, 120), [0.1, 0.1, -0.1, 0.1], args=(par,),
              events=[atrial_upward_crossing, ventricular_upward_crossing],
              method="BDF", rtol=1e-8, atol=1e-10, max_step=0.04)
ta, tv = s.t_events[0], s.t_events[1]
w0, w1 = 95.0, 118.0
keep = (s.t >= w0) & (s.t <= w1)
fig, ax = plt.subplots(figsize=(FULL, 2.6))
ax.plot((s.t[keep] - w0) * 100, s.y[0, keep], color=BLUE, label="atrial oscillator $x_A$")
ax.plot((s.t[keep] - w0) * 100, s.y[2, keep], color=ORANGE, label="ventricular oscillator $x_V$")
ax.axhline(0, color=MUTED, lw=0.8)
for t0 in ta[(ta > w0) & (ta < w1)]:
    nxt = tv[tv > t0][0]
    if nxt < w1:
        xa, xv = (t0 - w0) * 100, (nxt - w0) * 100
        ax.plot([xa], [0], "o", color=BLUE, ms=4); ax.plot([xv], [0], "s", color=ORANGE, ms=4)
        ax.annotate("", xy=(xv, 0.55), xytext=(xa, 0.55),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
        ax.text((xa + xv) / 2, 0.62, f"{xv - xa:.0f} ms", ha="center", fontsize=7.5, color=INK)
ax.set(xlabel="time (ms, from the start of the window)", ylabel="activation (dimensionless)",
       title=r"One synthetic heart ($\alpha_V=10$, $K=0.25$): AV interval = ventricular minus atrial upward crossing",
       ylim=(-0.75, 0.85))
ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.42)); ax.grid(True)
save(fig, "fig04_coupled_events")

# ----------------------------------------------------------------------------
# Figure 5: atrial-rate variation and resulting AV sequences
# ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.6))
cl = np.array(hearts[0]["cycle_lengths_ms"])
axs[0].plot(np.arange(1, len(cl) + 1), 60000 / cl, color=INK, lw=1.2)
axs[0].set(xlabel="beat", ylabel="atrial rate (beats/min)",
           title="Shared atrial-rate pattern (0.5% RMS)")
axs[0].grid(True)
means = AV.mean(1)
picks = [int(np.argmin(np.abs(means - q))) for q in (105, 140, 172)]
for idx, col in zip(picks, RAMP4[1:]):
    h = hearts[idx]
    axs[1].plot(np.arange(1, 201), AV[idx], color=col, lw=1.1,
                label=rf"$\alpha_V={h['alpha_v']:.1f}$, $K={h['coupling']:.3f}$")
for y in (120, 175):
    axs[1].axhline(y, color=MUTED, lw=0.8, ls="--")
axs[1].text(4, 121.5, "shortest candidate delay (120 ms)", fontsize=6.8, color=MUTED)
axs[1].text(4, 176.5, "activation limit $A_{\\max}$ (175 ms)", fontsize=6.8, color=MUTED)
axs[1].set(xlabel="beat", ylabel="intrinsic AV interval (ms)", title="AV sequences of three hearts")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.8); axs[1].grid(True)
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig05_rate_and_av")
N["atrial_rate"] = {"min_bpm": float((60000 / cl).min()), "max_bpm": float((60000 / cl).max()),
                    "mean_cycle_ms": float(cl.mean())}

# ----------------------------------------------------------------------------
# Figure 6: decision functions for one heart
# ----------------------------------------------------------------------------
idx = int(np.argmin(np.abs(means - 140)))
res = evaluate_nominal(AV[idx], DELAYS, **POLICY)
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.4))
ok = res["acceptable"]
for ax in axs:
    for dd, o in zip(DELAYS, ok):
        if o:
            ax.axvspan(dd - 2.5, dd + 2.5, color="#eaf2fc", lw=0)
axs[0].plot(DELAYS, 100 * res["paced_fractions"], "o-", color=BLUE, ms=3)
axs[0].axhline(25, color=MUTED, ls="--", lw=0.8); axs[0].text(121, 27, "$P_{\\max}=25\\%$", fontsize=7, color=MUTED)
axs[0].set(xlabel="programmed delay $d$ (ms)", ylabel="pacing burden $P(d)$ (%)", title="Pacing burden")
axs[1].plot(DELAYS, res["mean_activation_ms"], "o-", color=ORANGE, ms=3)
axs[1].axhline(175, color=MUTED, ls="--", lw=0.8)
axs[1].set(xlabel="programmed delay $d$ (ms)", ylabel="mean activation $A(d)$ (ms)", title="Activation delay")
axs[2].plot(DELAYS, res["costs"], "o-", color=INK, ms=3)
best = res["selected_delay_ms"]
axs[2].plot([best], [res["costs"][list(DELAYS).index(best)]], "o", color=ORANGE, ms=7, mfc="none", mew=1.5)
axs[2].annotate(f"preferred: {best:.0f} ms", (best, res["costs"][list(DELAYS).index(best)]),
                xytext=(8, 14), textcoords="offset points", fontsize=7.5)
axs[2].set(xlabel="programmed delay $d$ (ms)", ylabel="weighted cost $J(d)$", title="Weighted cost")
for a in axs: a.grid(True)
for a, l in zip(axs, "abc"): panel_label(a, f"({l})")
save(fig, "fig06_decision_functions")
N["example_heart"] = {"alpha_v": hearts[idx]["alpha_v"], "coupling": hearts[idx]["coupling"],
                      "av_min": float(AV[idx].min()), "av_max": float(AV[idx].max()),
                      "av_mean": float(AV[idx].mean()), "preferred": best,
                      "acceptable": [float(x) for x in DELAYS[ok]]}

# ----------------------------------------------------------------------------
# Figure 7: the synthetic population
# ----------------------------------------------------------------------------
alpha = np.array([h["alpha_v"] for h in hearts]); kk = np.array([h["coupling"] for h in hearts])
nacc = first.sort_values("heart").fom_acceptable_count.values
cat = np.where(first.sort_values("heart").fom_preferred_ms.isna().values, 0,
               np.where(nacc == len(DELAYS), 2, 1))
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.8))
for c_, lab, col in [(1, "restricted acceptable set", BLUE), (2, "all 17 delays acceptable", AQUA),
                     (0, "no acceptable delay", ORANGE)]:
    m = cat == c_
    axs[0].scatter(alpha[m], kk[m], s=7, color=col, label=f"{lab} ({m.mean():.0%})", lw=0)
axs[0].set(xscale="log", xlabel=r"ventricular damping $\alpha_V$ (log scale)", ylabel="coupling $K$",
           title="Decision situation (FOM)")
log_alpha_axis(axs[0])
axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, markerscale=2)
sc = axs[1].scatter(alpha, means, c=kk, s=7, cmap="Blues", vmin=0.12, vmax=0.34, lw=0)
for y in (120, 175):
    axs[1].axhline(y, color=MUTED, ls="--", lw=0.8)
axs[1].set(xscale="log", xlabel=r"ventricular damping $\alpha_V$ (log scale)",
           ylabel="heart-mean AV interval (ms)", title="Heart-mean AV interval")
log_alpha_axis(axs[1])
cb = fig.colorbar(sc, ax=axs[1], pad=0.02); cb.set_label("coupling $K$")
for a in axs: a.grid(True)
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig07_population")

# ----------------------------------------------------------------------------
# Figure 8: GP accuracy by training size
# ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.7))
pos = np.arange(len(sizes))
for i, s_ in enumerate(sizes):
    v = fits[fits.training_size == s_].mean_mae_ms.values
    axs[0].scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color=BLUE, alpha=0.6, lw=0)
axs[0].plot(pos, [r["mae_mean"] for r in by_size], "-", color=INK, lw=1.2, marker="o", ms=3, label="mean of 10 GPs")
axs[0].set(yscale="log", xticks=pos, xticklabels=[str(s_) for s_ in sizes], xlabel="GP training hearts",
           ylabel="MAE over 1,000 hearts (ms)", title="Each dot: one trained GP")
axs[0].legend(loc="upper right")
data = [np.clip(cases[cases.training_size == s_].mae_ms.values, 1e-4, None) for s_ in sizes]
bp = axs[1].boxplot(data, positions=pos, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True)
for b in bp["boxes"]:
    b.set(facecolor="#eaf2fc", edgecolor=BLUE, lw=0.9)
for k_ in ("whiskers", "caps", "medians"):
    for l_ in bp[k_]:
        l_.set(color=BLUE if k_ != "medians" else INK, lw=0.9)
axs[1].axhspan(1e-4, 1, color="#f5f5f2", zorder=0)
axs[1].text(len(sizes) - 0.6, 0.3, "accurate:\nMAE $<$ 1 ms", fontsize=7, ha="right", color=MUTED)
axs[1].set(yscale="log", xticks=pos, xticklabels=[str(s_) for s_ in sizes], xlabel="GP training hearts",
           ylabel="per-heart MAE (ms)", title="Per-heart error: box 25-75%, whiskers 5-95%")
for a in axs: a.grid(True, axis="y")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig08_accuracy")

# ----------------------------------------------------------------------------
# Figure 9: decision outcomes by training size
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(FULL, 2.8))
bottom = np.zeros(len(sizes))
for catname in ["unacceptable", "suboptimal", "missed_option", "different_equal_cost"]:
    vals = np.array([100 * r[catname] for r in by_size])
    ax.bar(pos, vals, bottom=bottom, color=CAT_COLOURS[catname], width=0.62,
           label=CAT_LABELS[catname], edgecolor="white", lw=0.8)
    bottom += vals
for i, r in enumerate(by_size):
    ax.text(i, bottom[i] + 1, f"{100 * r['disagree_mean']:.1f}%", ha="center", fontsize=7.5, color=INK)
ax.set(xticks=pos, xticklabels=[str(s_) for s_ in sizes], xlabel="GP training hearts (mean MAE in brackets)",
       ylabel="hearts with a different\npreferred delay (%)", title="Preferred-delay disagreement by training size (mean over 10 GPs)")
ax.set_xticklabels([f"{s_}\n({r['mae_mean']:.2g} ms)" for s_, r in zip(sizes, by_size)])
ax.legend(loc="upper right"); ax.grid(True, axis="y")
save(fig, "fig09_outcomes_by_size")

# ----------------------------------------------------------------------------
# Figure 10: central result - outcomes within accuracy strata
# ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
xs = np.arange(len(STRATA))
for col, lab, colour, off in [("any", "any different decision", GRAY, -0.1),
                              ("consequential", "consequential difference", BLUE, 0.1)]:
    est = np.array([100 * r[col][0] for r in N["strata"]])
    lo = np.array([100 * r[col][1] for r in N["strata"]]); hi_ = np.array([100 * r[col][2] for r in N["strata"]])
    axs[0].errorbar(xs + off, est, yerr=[est - lo, hi_ - est], fmt="o", color=colour, ms=4,
                    capsize=2.5, lw=1.1, label=lab)
axs[0].set(xticks=xs, xticklabels=STRATUM_LABELS, xlabel="GP MAE for the heart (ms)",
           ylabel="share of comparisons (%)", title="Rates, 95% crossed-bootstrap intervals")
axs[0].legend(loc="upper left"); axs[0].grid(True, axis="y")
bottom = np.zeros(len(STRATA))
for catname in ["unacceptable", "suboptimal", "missed_option", "different_equal_cost"]:
    vals = np.array([100 * r["is_" + catname][0] for r in N["strata"]])
    axs[1].bar(xs, vals, bottom=bottom, color=CAT_COLOURS[catname], width=0.65,
               label=CAT_LABELS[catname], edgecolor="white", lw=0.8)
    bottom += vals
axs[1].set(xticks=xs, xticklabels=[f"{l}\n{r['cases']:,}" for l, r in zip(STRATUM_LABELS, N["strata"])],
           xlabel="GP MAE for the heart (ms) / number of comparisons",
           ylabel="share of comparisons (%)", title="What kind of disagreement", ylim=(0, 100))
axs[1].legend(loc="upper left", fontsize=6.8); axs[1].grid(True, axis="y")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig10_strata")

# ----------------------------------------------------------------------------
# Figure 11: how large are the consequences?
# ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.7))
for j, lab in enumerate(STRATUM_LABELS):
    q = cases[(cases.stratum == j) & (cases.category == "suboptimal")].pacing_change_pct.dropna()
    u = cases[(cases.stratum == j) & (cases.category == "unacceptable")].pacing_excess_pct.dropna()
    for ax, v, col in [(axs[0], q, ORANGE), (axs[1], u, BLUE)]:
        if len(v) >= 5:
            q1, med, q3 = np.percentile(v, [25, 50, 75]); lo_, hi_ = np.percentile(v, [5, 95])
            ax.vlines(j, lo_, hi_, color=col, lw=0.9)
            ax.add_patch(plt.Rectangle((j - 0.2, q1), 0.4, max(q3 - q1, 0.15), facecolor="white", edgecolor=col, lw=1.1))
            ax.hlines(med, j - 0.2, j + 0.2, color=INK, lw=1.4)
            ax.text(j, hi_ + 1.5, f"n={len(v)}", ha="center", fontsize=6.5, color=MUTED)
axs[0].set_ylim(0, 28)
axs[1].set_ylim(0, 82)
axs[0].set(xticks=xs, xticklabels=STRATUM_LABELS, xlabel="GP MAE for the heart (ms)",
           ylabel="extra paced beats (percentage points)", title="Suboptimal: extra pacing at the GP's delay")
axs[1].set(xticks=xs, xticklabels=STRATUM_LABELS, xlabel="GP MAE for the heart (ms)",
           ylabel="pacing above the 25% limit (points)", title="Unacceptable: how far past the pacing limit")
for a in axs: a.grid(True, axis="y")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig11_magnitude")

# ----------------------------------------------------------------------------
# Figure 12: mechanism - distance of the highest beat to a candidate delay
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(HALF + 0.4, 2.6))
mx = np.arange(len(N["mechanism"]))
est = np.array([100 * r["estimate"] for r in N["mechanism"]])
lo = np.array([100 * r["low"] for r in N["mechanism"]]); hi_ = np.array([100 * r["high"] for r in N["mechanism"]])
ax.bar(mx, est, color=BLUE, width=0.6)
ax.errorbar(mx, est, yerr=[est - lo, hi_ - est], fmt="none", color=INK, capsize=3, lw=1)
for x_, r in zip(mx, N["mechanism"]):
    ax.text(x_, 100 * r["high"] + 0.3, f"{100 * r['estimate']:.2f}%\n({r['hearts']} hearts)",
            ha="center", fontsize=6.8, color=INK)
ax.set(xticks=mx, xticklabels=[r["bin"] for r in N["mechanism"]],
       xlabel="distance from the heart's highest AV beat\nto the nearest candidate delay (ms)",
       ylabel="consequential disagreement (%)", title="Accurate GPs only (MAE $<$ 1 ms)",
       ylim=(0, max(hi_) * 1.35))
ax.grid(True, axis="y")
save(fig, "fig12_mechanism")

# ----------------------------------------------------------------------------
# Figure 13: accurate but consequential examples
# ----------------------------------------------------------------------------
c1 = cases[(cases.repetition == 1) & (cases.consequential == 1) & (cases.mae_ms < 1)].sort_values("mae_ms")
chosen, seen = [], set()
for _, r in c1.iterrows():
    if r.category not in seen or len(chosen) >= 2:
        chosen.append(r); seen.add(r.category)
    if len(chosen) == 3:
        break
pred = np.load(os.path.join(RESULTS, "gp_predictions_01.npz"))
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.9))
for ax, r in zip(axs, chosen):
    h = int(r.heart) - 1
    gp = pred[f"size_{int(r.training_size)}"][h]
    ax.plot(np.arange(1, 201), AV[h], color="#9a998f", lw=2.4, label="FOM")
    ax.plot(np.arange(1, 201), gp, color=ORANGE, lw=0.9, label="GP")
    top = AV[h].max()
    for dd in DELAYS:
        if abs(dd - top) < 12:
            ax.axhline(dd, color=GRID, lw=0.8)
    if not math.isnan(r.fom_preferred_ms):
        ax.axhline(r.fom_preferred_ms, color=INK, lw=0.9, ls=":")
    if not math.isnan(r.gp_preferred_ms):
        ax.axhline(r.gp_preferred_ms, color=ORANGE, lw=0.9, ls=":")
    ax.set_ylim(top - 12, top + 4)
    fomtxt = "none" if math.isnan(r.fom_preferred_ms) else f"{r.fom_preferred_ms:.0f} ms"
    ax.set_title(f"{int(r.training_size)} training hearts, MAE {r.mae_ms:.2f} ms\n"
                 f"FOM {fomtxt}, GP {r.gp_preferred_ms:.0f} ms: {r.category.split('_')[0]}", fontsize=7.5)
    ax.set_xlabel("beat")
axs[0].set_ylabel("AV interval (ms), top of range")
axs[0].legend(loc="lower left", fontsize=7)
for a, l in zip(axs, "abc"):
    a.text(0.02, 0.97, f"({l})", transform=a.transAxes, va="top", fontsize=9, color=INK)
save(fig, "fig13_examples")
N["examples"] = [{"size": int(r.training_size), "mae": float(r.mae_ms), "max_err": float(r.max_abs_error_ms),
                  "fom": None if math.isnan(r.fom_preferred_ms) else float(r.fom_preferred_ms), "gp": float(r.gp_preferred_ms), "category": r.category,
                  "fom_peak": float(AV[int(r.heart) - 1].max()),
                  "pacing_change": None if math.isnan(r.pacing_change_pct) else float(r.pacing_change_pct)}
                 for r in chosen]

# ----------------------------------------------------------------------------
# Figure 14: where consequential disagreement occurs in parameter space
# ----------------------------------------------------------------------------
sub = cases[cases.training_size.isin([16, 24, 32])]
rate = sub.groupby("heart").consequential.mean()
fig, ax = plt.subplots(figsize=(FULL * 0.62, 2.9))
r_all = rate.reindex(range(1, len(hearts) + 1)).values
zero = r_all == 0
ax.scatter(alpha[zero], kk[zero], s=6, color="#dcdbd3", lw=0, label="never consequential")
sc = ax.scatter(alpha[~zero], kk[~zero], s=12, c=100 * r_all[~zero], cmap="Blues", vmin=0, vmax=60, lw=0.3,
                edgecolor="#5a5a55", label="consequential in some fits")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("consequential in % of 30 GP fits")
ax.set(xscale="log", xlabel=r"ventricular damping $\alpha_V$ (log scale)", ylabel="coupling $K$",
       title="Training sizes 16-32 (mean MAE 0.3-0.9 ms)")
log_alpha_axis(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
save(fig, "fig14_parameter_map")
N["map"] = {"hearts_ever_consequential": int((~zero).sum()),
            "corr_rate_margin": float(pd.Series(r_all).corr(pd.Series(margin), method="spearman"))}

# ----------------------------------------------------------------------------
# Figure 15: robust decision curves
# ----------------------------------------------------------------------------
curves = pd.read_csv(os.path.join(RESULTS, "robust_curves_01.csv"))
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.7))
fc = curves[curves.training_size == sizes[0]]
from p24_statistics import wilson_interval  # noqa
wl = [wilson_interval(int(round(p * len(hearts))), len(hearts)) for p in fc.fom_probability]
axs[0].fill_between(fc.delay_ms, [w[0] for w in wl], [w[1] for w in wl], color="#ecebe6", lw=0)
axs[0].plot(fc.delay_ms, fc.fom_probability, color=INK, lw=2.2, label="FOM (band: 95% Wilson)")
for s_, col in zip([8, 16, 32, 128], RAMP4):
    gc = curves[curves.training_size == s_]
    axs[0].plot(gc.delay_ms, gc.gp_probability, color=col, lw=1.1, ls="--", label=f"GP, {s_} training hearts")
axs[0].axvspan(177.5, 202.5, color="#eaf2fc", lw=0, zorder=0)
axs[0].text(190, 0.62, "plateau:\nall choices\nequivalent", ha="center", fontsize=7, color=MUTED)
axs[0].set(xlabel="programmed delay $d$ (ms)", ylabel="share of hearts where $d$ is acceptable",
           title="Probability of acceptability (rep. 1)")
axs[0].legend(loc="lower right", fontsize=6.8); axs[0].grid(True)
ov = [robust[robust.training_size == s_].max_abs_probability_error.values for s_ in sizes]
for i, v in enumerate(ov):
    axs[1].scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), 100 * v, s=9, color=BLUE, alpha=0.6, lw=0)
axs[1].plot(pos, [100 * np.mean(v) for v in ov], "-o", color=INK, ms=3, lw=1.1)
axs[1].set(xticks=pos, xticklabels=[str(s_) for s_ in sizes], xlabel="GP training hearts",
           ylabel="largest error in $p(d)$ (points)", title="Largest error in the GP's curve")
axs[1].grid(True, axis="y")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig15_robust")

# ----------------------------------------------------------------------------
# Figure 16: solver verification (pilot period check)
# ----------------------------------------------------------------------------
pc = pd.read_csv(os.path.join(PILOT, "period_check.csv"))
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.6))
a_ = pc.alpha_v.values
axs[0].plot(a_, pc.production_period_ms, "o-", color=BLUE, ms=4, label="modified oscillator, BDF (production)")
axs[0].plot(a_, pc.reference_period_units * 100, "x", color=INK, ms=5, label="modified oscillator, Radau reference")
cl_ = [classical_period(0.04 * v) * 100 for v in a_]
axs[0].plot(a_, cl_, "s--", color=ORANGE, ms=3.5, lw=1, label=r"classical VdP, $\mu=0.04\alpha_V$")
big = a_ >= 50
axs[0].plot(a_[big], pc.asymptotic_period_units.values[big] * 100, ":", color=MUTED, lw=1.4, label=r"asymptote $(3-2\ln 2)\mu$")
axs[0].axhline(700, color=AQUA, lw=0.9); axs[0].text(1.05, 560, "atrial period $\\approx$ 700 ms", fontsize=7, color=AQUA)
axs[0].set(xscale="log", yscale="log", xlabel=r"$\alpha_V$", ylabel="uncoupled period (ms)",
           title="Uncoupled ventricular period")
axs[0].set_ylim(450, 6000)
axs[0].legend(loc="upper left", fontsize=6.3); axs[0].grid(True, which="both")
axs[1].plot(a_, pc.production_rhs_per_period, "o-", color=BLUE, ms=4)
axs[1].set(xscale="log", yscale="log", xlabel=r"$\alpha_V$", ylabel="RHS evaluations per period",
           title="Solver work per oscillation")
axs[1].grid(True, which="both")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
save(fig, "fig16_verification")
N["verification"] = [{"alpha": float(r.alpha_v), "period_ms": float(r.production_period_ms),
                      "rel_diff": float(r.relative_difference), "classical_ms": float(c),
                      "asymptotic_ms": float(r.asymptotic_period_units * 100),
                      "rhs_per_period": float(r.production_rhs_per_period)}
                     for (_, r), c in zip(pc.iterrows(), cl_)]
ps = pd.read_csv(os.path.join(PILOT, "pilot_summary.csv"))
N["pilot"] = ps.to_dict(orient="records")

json.dump(N, open(os.path.join(HERE, "numbers.json"), "w"), indent=1, default=float)
print("numbers written")
