"""Numbers and figures for Version 06: decision rules, certification and the PDE model.

Usage (from the code folder of the repository):

    python analysis/make_v06_figures.py \
        --code        . \
        --ode         ../results/paper1_v05_full_results \
        --ode-rules   ../results/ode_decision_analysis \
        --pde         ../results/paper1_v06_pde_full_results_n81 \
        --pde-small41 ../results/paper1_v06_pde_small_results \
        --pde-small81 ../results/paper1_v06_pde_small_results_n81

(From the manuscript folder, use --code pointing to the repository's code folder.)

Writes
    figures/paper_fig4_pde.pdf              PDE solution, mesh convergence, margin (main paper)
    figures/paper_fig5_certification.pdf    certification, ODE and PDE (main paper)
    figures/figS_pde_results.pdf            PDE vs ODE accuracy and decisions (supplement)
    figures/figS_rules_margin.pdf           all six rules by decision margin (supplement)
    figures/figS_pde_population.pdf         PDE population: conduction, AV, cost (supplement)
    analysis/v06_numbers.json               every Version 06 number quoted in the two documents

Nothing is simulated: everything is read from the saved output. The comparison of
the 41- and 81-point full models re-applies the decision rules (code/p32) to the
saved AV sequences of the two small runs, which used the same 100 hearts.
"""

import argparse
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

ap = argparse.ArgumentParser()
for name in ("code", "ode", "ode-rules", "pde", "pde-small41", "pde-small81"):
    ap.add_argument("--" + name, required=True)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.code))
from p32_decision_rules import RULES, decide, decision_margins  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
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
INK, MUTED = "#1f1f1c", "#6b6a63"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8ad"
FULL = 6.8
MODEL_COLOUR = {"ODE": BLUE, "PDE": ORANGE}
RULE_LABEL = {"baseline": "baseline", "activation_priority": "activation priority",
              "pacing_limit_20": r"pacing limit 20%", "pacing_limit_30": r"pacing limit 30%",
              "activation_limit_170": "activation limit 170 ms",
              "activation_limit_180": "activation limit 180 ms"}
MARGIN_LABELS = ["0-0.25", "0.25-0.5", "0.5-1", "1-2.5", r"$>$2.5"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def headline(ax, letter, text):
    ax.set_title(r"$\mathbf{" + letter + "}$  " + text, loc="left", fontsize=9)


def size_axis(ax, sizes):
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("GP training patients $n$")


def crossed_bootstrap(frame, group, value, B=2000, seed=1):
    """As in make_figures.py: ratio estimate with 95% interval from resampling
    repetitions and hearts independently."""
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


def t_interval(values):
    from scipy.stats import t
    v = np.asarray(values, dtype=float)
    m, s, n = v.mean(), v.std(ddof=1), len(v)
    h = t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return float(m), float(m - h), float(m + h)


MAE_EDGES = [0, 1, 2, 5, 10, 20, np.inf]
MARGIN_EDGES = [0, 0.25, 0.5, 1, 2.5, np.inf]
CASE_COLUMNS = ["repetition", "training_size", "heart", "alpha_v", "mae_ms", "rmse_ms", "max_abs_error_ms",
                "fom_preferred_ms", "gp_preferred_ms", "category", "consequential", "decision_disagreement",
                "acceptability_mismatches", "activation_excess_ms", "pacing_change_pct"]


def load_cases(folder):
    frames = [pd.read_csv(f, usecols=CASE_COLUMNS) for f in sorted(glob.glob(os.path.join(folder, "cases_*.csv.gz")))]
    c = pd.concat(frames, ignore_index=True)
    c["stratum"] = pd.cut(c.mae_ms, MAE_EDGES, right=False, labels=False)
    c["d1_differs"] = (c.acceptability_mismatches > 0).astype(int)
    return c


# =============================================================================
# 1. Accuracy and decisions by training size and by accuracy, ODE and PDE
# =============================================================================
cases = {"ODE": load_cases(args.ode), "PDE": load_cases(args.pde)}
for model, c in cases.items():
    res = {"comparisons": int(len(c)), "fits": int(c.groupby(["repetition", "training_size"]).ngroups),
           "hearts": int(c.heart.nunique()), "repetitions": int(c.repetition.nunique())}
    rows = []
    for size, g in c.groupby("training_size"):
        per = g.groupby("repetition").agg(mae=("mae_ms", "mean"), rmse=("rmse_ms", "mean"),
                                          any=("decision_disagreement", "mean"),
                                          cons=("consequential", "mean"))
        row = {"n": int(size), "mae": float(per.mae.mean()), "rmse": float(per.rmse.mean()),
               "mae_min": float(per.mae.min()), "mae_max": float(per.mae.max()),
               "any": float(per["any"].mean()), "cons": t_interval(per.cons),
               "cons_min": float(per.cons.min()), "cons_max": float(per.cons.max())}
        for cat in ("suboptimal", "unacceptable", "missed_option", "different_equal_cost"):
            row[cat] = float((g.category == cat).mean())
        rows.append(row)
    res["by_size"] = rows
    strata = {col: crossed_bootstrap(c, "stratum", col) for col in ("decision_disagreement", "consequential", "d1_differs")}
    res["strata"] = [{"stratum": int(j), "cases": strata["consequential"][j][3],
                      "any": strata["decision_disagreement"][j][:3], "cons": strata["consequential"][j][:3],
                      "d1": strata["d1_differs"][j][:3]} for j in sorted(strata["consequential"])]
    acc = c[c.mae_ms < 1]
    res["accurate"] = {"cases": int(len(acc)), "consequential": int(acc.consequential.sum()),
                       "hearts_involved": int(acc[acc.consequential == 1].heart.nunique()),
                       "largest_heart_share": int(acc[acc.consequential == 1].groupby("heart").size().max())}
    # damage pattern among accurate disagreements
    dis = c[(c.mae_ms < 2) & (c.decision_disagreement == 1)].copy()
    dis["step"] = dis.gp_preferred_ms - dis.fom_preferred_ms
    res["mae_below_2"] = {
        "shorter": int((dis.step < 0).sum()), "shorter_consequential": int(dis[dis.step < 0].consequential.sum()),
        "longer": int((dis.step > 0).sum()), "longer_consequential": int(dis[dis.step > 0].consequential.sum()),
        "suboptimal": int((dis.category == "suboptimal").sum()),
        "suboptimal_one_step": int(((dis.category == "suboptimal") & (dis.step.abs() == 5)).sum())}
    un = c[(c.mae_ms < 1) & (c.category == "unacceptable")]
    res["unacceptable_mae_below_1"] = {"count": int(len(un)),
                                       "max_activation_excess_ms": float(un.activation_excess_ms.max()) if len(un) else 0.0}
    # damping thirds (equal widths in log alpha_V over [3, 30])
    edges = np.exp(np.linspace(np.log(3), np.log(30), 4))
    c["third"] = pd.cut(c.alpha_v, edges, labels=False, include_lowest=True)
    acc = c[c.mae_ms < 1]
    res["thirds_accurate_consequential"] = [float(acc[acc.third == j].consequential.mean()) for j in range(3)]
    OUT[model] = res

# =============================================================================
# 2. The decision rules and the decision margin (p34 output)
# =============================================================================
rule_dirs = {"ODE": args.ode_rules, "PDE": os.path.join(args.pde, "decision_analysis")}
rules_out = {}
margin_cases = {}
for model, folder in rule_dirs.items():
    summ = pd.read_csv(os.path.join(folder, "rules_summary.csv"))
    marg = pd.read_csv(os.path.join(folder, "rules_by_margin.csv"))
    cert = pd.read_csv(os.path.join(folder, "certification_summary.csv"))
    hm = pd.read_csv(os.path.join(folder, "heart_margins.csv"))
    rc = pd.read_csv(os.path.join(folder, "decision_rules_cases.csv.gz"),
                     usecols=["repetition", "training_size", "heart", "rule", "mae_ms", "consequential",
                              "decision_disagreement", "fom_d2_margin_ms"])
    margin_cases[model] = rc
    entry = {"by_size": {}, "by_margin": {}, "certification": {}, "median_d2_margin": {}}
    for rule, g in summ.groupby("rule"):
        entry["by_size"][rule] = {int(r.training_size): float(r.d2_consequential) for r in g.itertuples()}
    for rule, g in marg.groupby("rule"):
        entry["by_margin"][rule] = [{"low": float(r.margin_low_ms), "high": float(r.margin_high_ms),
                                     "n": int(r.comparisons), "cons": float(r.d2_consequential)} for r in g.itertuples()]
    for r in cert.itertuples():
        entry["certification"].setdefault(r.rule, {}).setdefault(str(r.alpha), {})[int(r.training_size)] = {
            "bound": float(r.mean_bound_ms), "coverage": float(r.mean_coverage),
            "certified": float(r.mean_d2_certified_fraction), "wrong": float(r.mean_d2_wrong_overall_fraction),
            "cert_wrong": int(r.certified_and_wrong_total), "decisions": int(r.decisions_total),
            "wrong_caught": float(r.mean_d2_wrong_caught_fraction), "d1_certified": float(r.mean_d1_certified_fraction)}
    for rule, g in hm.groupby("rule"):
        entry["median_d2_margin"][rule] = float(g.d2_margin_ms.median())
    # share of hearts with a small margin, and their share of the accurate-but-consequential cases
    acc = rc[(rc.rule == "baseline") & (rc.mae_ms < 1)]
    hb = hm[hm.rule == "baseline"]
    small = set(hb[hb.d2_margin_ms < 0.5].heart)
    entry["baseline_small_margin"] = {
        "hearts_below_0p5": float(len(small) / len(hb)),
        "share_of_accurate_consequential": float(acc[acc.heart.isin(small)].consequential.sum() / max(1, acc.consequential.sum()))}
    # crossed-bootstrap interval for the margin bins (baseline, MAE < 1)
    acc = acc.copy()
    acc["mbin"] = pd.cut(acc.fom_d2_margin_ms, MARGIN_EDGES, right=False, labels=False)
    entry["baseline_margin_ci"] = {str(k): v for k, v in crossed_bootstrap(acc, "mbin", "consequential").items()}
    rules_out[model] = entry
OUT["rules"] = rules_out

# How often does the activation-priority rule differ from rounding up the longest beat? (ODE FOM)
ev_ode = json.load(open(os.path.join(args.ode, "evaluation_hearts.json")))["accepted"]
both, differ = 0, 0
for h in ev_ode:
    b = decide(h["intervals_ms"], RULES["baseline"])["selected_delay_ms"]
    a = decide(h["intervals_ms"], RULES["activation_priority"])["selected_delay_ms"]
    if not math.isnan(b):
        both += 1
        differ += int(a != b)
OUT["activation_priority_vs_baseline_ode"] = {"hearts_with_acceptable": both, "different_choice": differ}

# =============================================================================
# 3. PDE verification, population and robust decision
# =============================================================================
ver = json.load(open(os.path.join(args.pde, "verification.json")))
settings = json.load(open(os.path.join(args.pde, "settings.json")))
OUT["pde_verification"] = {"jacobian": ver["checks"]["0a_jacobian"]["max_relative_difference"],
                           "same_model": [h["max_abs_difference_ms"] for h in ver["checks"]["0b_same_model"]["hearts"]],
                           "ode_runtime_s": [h["ode_runtime_s"] for h in ver["checks"]["0b_same_model"]["hearts"]],
                           "pilot": ver["pilot"], "chosen_diffusion": ver["chosen_diffusion"],
                           "mesh": ver["checks"]["0d_mesh"]["hearts"], "stiffness": ver["stiffness"],
                           "nodes": settings["fom"]["nodes"]}
ver41 = json.load(open(os.path.join(args.pde_small41, "verification.json")))
# the 41-point run (code v6.0) used the key names *_21_ms / *_41_ms
OUT["pde_verification"]["mesh_41"] = [
    {"alpha_v": h["alpha_v"], "coupling": h["coupling"], "levels": [21, 41, 81],
     "max_error_coarse_ms": h.get("max_error_coarse_ms", h.get("max_error_21_ms")),
     "max_error_experiment_grid_ms": h.get("max_error_experiment_grid_ms", h.get("max_error_41_ms"))}
    for h in ver41["checks"]["0d_mesh"]["hearts"]]

ev = json.load(open(os.path.join(args.pde, "evaluation_hearts.json")))["accepted"]
far = [np.asarray(h["intervals_ms"]) for h in ev]
near = [np.asarray(h["near_end_intervals_ms"]) for h in ev]
cond = np.array([np.mean(f - n) for f, n in zip(far, near)])
runtime = np.array([h["runtime_seconds"] for h in ev])
pop = pd.read_csv(os.path.join(args.pde, "fom_population_summary.csv"))
OUT["pde_population"] = {
    "hearts": len(ev), "conduction_median_ms": float(np.median(cond)),
    "conduction_p05_ms": float(np.percentile(cond, 5)), "conduction_p95_ms": float(np.percentile(cond, 95)),
    "mean_av_median_ms": float(np.median([f.mean() for f in far])),
    "mean_av_p05_ms": float(np.percentile([f.mean() for f in far], 5)),
    "mean_av_p95_ms": float(np.percentile([f.mean() for f in far], 95)),
    "runtime_median_s": float(np.median(runtime)),
    "summary_csv": pop.to_dict(orient="records")}
ode_runtime = np.array([h["runtime_seconds"] for h in ev_ode])
OUT["ode_runtime_median_s"] = float(np.median(ode_runtime))
for model, folder in (("ODE", args.ode), ("PDE", args.pde)):
    first = cases[model][(cases[model].repetition == 1) & (cases[model].training_size == cases[model].training_size.min())]
    OUT[model]["population"] = {"no_acceptable": float(first.fom_preferred_ms.isna().mean())}
    rob = pd.read_csv(os.path.join(folder, "robust_all.csv"))
    OUT[model]["robust"] = {"fom_choice_ms": float(rob.fom_robust_ms.iloc[0]),
                            "fom_probability": float(rob.fom_probability_at_fom_choice.iloc[0]),
                            "fits": int(len(rob)), "disagreeing": int(rob.robust_disagreement.sum()),
                            "max_regret": float(rob.probability_regret.max()),
                            "distinguishable": int(rob.regret_distinguishable_from_zero.sum())}

# 41- versus 81-point full model, same 100 hearts (small runs)
def load_small(folder):
    return {(round(h["alpha_v"], 10), round(h["coupling"], 10)): h["intervals_ms"]
            for h in json.load(open(os.path.join(folder, "evaluation_hearts.json")))["accepted"]}


s41, s81 = load_small(args.pde_small41), load_small(args.pde_small81)
keys = sorted(s41.keys() & s81.keys())
grid = {"hearts": len(keys),
        "max_av_change_median_ms": float(np.median([np.max(np.abs(np.subtract(s41[k], s81[k]))) for k in keys])),
        "max_av_change_max_ms": float(np.max([np.max(np.abs(np.subtract(s41[k], s81[k]))) for k in keys])),
        "rules": {}}
for name, rule in RULES.items():
    d1 = d2 = 0
    margins, steps = [], []
    for k in keys:
        a, b = decide(s41[k], rule), decide(s81[k], rule)
        d1 += int(not np.array_equal(a["acceptable"], b["acceptable"]))
        x, y = a["selected_delay_ms"], b["selected_delay_ms"]
        if not (math.isnan(x) and math.isnan(y)) and x != y:
            d2 += 1
            margins.append(decision_margins(s81[k], rule)["d2_margin_ms"])
            steps.append(y - x)
    grid["rules"][name] = {"d1_changes": d1, "d2_changes": d2, "d2_margins_81": margins, "d2_steps_ms": steps}
OUT["grid_41_vs_81"] = grid

json.dump(OUT, open(os.path.join(HERE, "v06_numbers.json"), "w"), indent=1, default=float)
print("wrote v06_numbers.json")

# =============================================================================
# 4. Figures
# =============================================================================
# ---- Figure 4 (paper): PDE solution, mesh convergence, decision margin ----
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.25), gridspec_kw={"wspace": 0.42})
ax = axes[0]
order = np.argsort([f.mean() for f in far])
picks = [order[int(q * (len(order) - 1))] for q in (0.15, 0.5, 0.85)]
for j, i in enumerate(picks):
    colour = [BLUE, AQUA, ORANGE][j]
    beats = np.arange(1, len(far[i]) + 1)
    ax.plot(beats, far[i], color=colour, lw=1.1)
    ax.plot(beats, near[i], color=colour, lw=0.9, ls=(0, (3, 2)))
ax.set_xlabel("beat"); ax.set_ylabel("AV interval (ms)")
headline(ax, "a", "PDE output, three patients")
ax.grid(True, axis="y")

ax = axes[1]
levels = [41, 81]
for j, (m41, m81) in enumerate(zip(OUT["pde_verification"]["mesh_41"], OUT["pde_verification"]["mesh"])):
    # 41-point check: levels 21/41 vs 81; 81-point check: levels 41/81 vs 161
    ax.plot([21, 41], [m41["max_error_coarse_ms"], m41["max_error_experiment_grid_ms"]], "o-",
            color=[BLUE, AQUA, ORANGE][j], ms=3.5, lw=1.1)
    ax.plot([41, 81], [m81["max_error_coarse_ms"], m81["max_error_experiment_grid_ms"]], "s--",
            color=[BLUE, AQUA, ORANGE][j], ms=3.5, lw=1.1)
ax.axhline(0.5, color=GRAY, lw=0.9, ls=":")
ax.text(22, 0.47, "tolerance", fontsize=7, color=MUTED, va="top", ha="left")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([21, 41, 81]); ax.set_xticklabels(["21", "41", "81"])
ax.set_yticks([0.2, 0.5, 1, 2]); ax.set_yticklabels(["0.2", "0.5", "1", "2"]); ax.minorticks_off()
ax.set_ylim(0.1, 4)
ax.set_xlabel("grid points $M$"); ax.set_ylabel(r"max $|\mathrm{AV}_M-\mathrm{AV}_{\mathrm{ref}}|$ (ms)")
headline(ax, "b", "mesh convergence")
ax.grid(True, which="major")

ax = axes[2]
mid = np.arange(len(MARGIN_LABELS))
for model in ("ODE", "PDE"):
    for rule, style in (("baseline", "-"), ("activation_priority", (0, (3, 2)))):
        vals = [100 * b["cons"] for b in rules_out[model]["by_margin"][rule]]
        ax.plot(mid, vals, color=MODEL_COLOUR[model], ls=style, marker="o", ms=3.2, lw=1.2,
                label=f"{model}, {RULE_LABEL[rule]}")
ax.set_xticks(mid); ax.set_xticklabels(MARGIN_LABELS, rotation=25, fontsize=7)
ax.set_xlabel("decision margin of the true output (ms)")
ax.set_ylabel("consequential (%)")
ax.set_ylim(0, 26)
ax.legend(loc="upper right", fontsize=6.2, handlelength=2.2)
headline(ax, "c", "accurate predictions")
ax.grid(True, axis="y")
save(fig, "paper_fig4_pde")

# ---- Figure 5 (paper): certification, ODE and PDE ----
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw={"wspace": 0.42})
for model in ("ODE", "PDE"):
    cert = rules_out[model]["certification"]
    for rule, style in (("baseline", "-"), ("activation_priority", (0, (3, 2)))):
        d = cert[rule]["0.05"]
        n = sorted(d)
        lab = f"{model}, {RULE_LABEL[rule]}"
        if rule == "baseline":
            axes[0].plot(n, [d[k]["bound"] for k in n], color=MODEL_COLOUR[model], marker="o", ms=3.2)
            maes = {r["n"]: r["mae"] for r in OUT[model]["by_size"]}
            axes[0].plot(n, [maes[k] for k in n], color=MODEL_COLOUR[model], ls=":", lw=1.1)
        axes[1].plot(n, [100 * d[k]["certified"] for k in n], color=MODEL_COLOUR[model], ls=style,
                     marker="o", ms=3.2, lw=1.2, label=lab if rule == "activation_priority" or True else None)
        axes[2].plot(n, [100 * d[k]["cert_wrong"] / d[k]["decisions"] for k in n], color=MODEL_COLOUR[model],
                     ls=style, marker="o", ms=3.2, lw=1.2, label=lab)
all_sizes = sorted(set(rules_out["ODE"]["certification"]["baseline"]["0.05"]) |
                   set(rules_out["PDE"]["certification"]["baseline"]["0.05"]))
for ax in axes:
    size_axis(ax, [8, 16, 32, 64, 128])
    ax.grid(True, axis="y")
axes[0].set_yscale("log"); axes[0].set_ylabel("ms")
from matplotlib.lines import Line2D
axes[0].legend([Line2D([], [], color=INK, marker="o", ms=3.2), Line2D([], [], color=INK, ls=":", lw=1.1)],
               [r"bound $b_{0.05}$", "mean MAE"], fontsize=6.5, loc="lower left", handlelength=1.8)
headline(axes[0], "a", "error bound and MAE")
axes[1].set_ylabel("decisions certified (%)"); axes[1].set_ylim(0, 100)
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.2),
           handlelength=2.4, frameon=False)
headline(axes[1], "b", "certified, no FOM run")
axes[2].axhline(5, color=GRAY, lw=0.9, ls=":")
axes[2].text(9, 4.6, r"guaranteed limit $\alpha=5\%$", fontsize=7, color=MUTED, va="top")
axes[2].set_ylim(0, 5.5); axes[2].set_ylabel("certified and wrong (%)")
headline(axes[2], "c", "certified but wrong")
save(fig, "paper_fig5_certification")

# ---- Supplement: PDE vs ODE accuracy and decisions ----
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.25), gridspec_kw={"wspace": 0.42})
for model in ("ODE", "PDE"):
    bs = OUT[model]["by_size"]
    n = [r["n"] for r in bs]
    axes[0].plot(n, [r["mae"] for r in bs], color=MODEL_COLOUR[model], marker="o", ms=3.2, label=f"{model} MAE")
    axes[0].plot(n, [r["rmse"] for r in bs], color=MODEL_COLOUR[model], ls=":", lw=1.1, label=f"{model} RMSE")
    axes[1].plot(n, [100 * r["cons"][0] for r in bs], color=MODEL_COLOUR[model], marker="o", ms=3.2, label=model)
    axes[1].fill_between(n, [100 * r["cons_min"] for r in bs], [100 * r["cons_max"] for r in bs],
                         color=MODEL_COLOUR[model], alpha=0.12, lw=0)
    st = OUT[model]["strata"]
    axes[2].errorbar(np.arange(len(st)) + (-0.1 if model == "ODE" else 0.1), [100 * s["cons"][0] for s in st],
                     yerr=[[100 * (s["cons"][0] - s["cons"][1]) for s in st], [100 * (s["cons"][2] - s["cons"][0]) for s in st]],
                     fmt="o", ms=3.2, color=MODEL_COLOUR[model], capsize=2, lw=1, label=model)
for ax in axes[:2]:
    size_axis(ax, [8, 16, 32, 64, 128])
    ax.grid(True, axis="y")
axes[0].set_yscale("log"); axes[0].set_ylabel("error (ms)"); axes[0].legend(fontsize=6.3)
headline(axes[0], "a", "GP error")
axes[1].set_ylabel("consequential D2 (%)"); axes[1].legend(fontsize=6.5)
headline(axes[1], "b", "by training size")
axes[2].set_xticks(range(6)); axes[2].set_xticklabels(["0-1", "1-2", "2-5", "5-10", "10-20", r"$\geq$20"], fontsize=7)
axes[2].set_xlabel("per-patient MAE (ms)"); axes[2].set_ylabel("consequential D2 (%)")
axes[2].legend(fontsize=6.5); axes[2].grid(True, axis="y")
headline(axes[2], "c", "by accuracy")
save(fig, "figS_pde_results")

# ---- Supplement: all six rules by decision margin ----
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
colours = [BLUE, ORANGE, AQUA, "#8c6bb1", GRAY, "#c9a227"]
for ax, model in zip(axes, ("ODE", "PDE")):
    for (rule, lab), colour in zip(RULE_LABEL.items(), colours):
        vals = [100 * b["cons"] for b in rules_out[model]["by_margin"][rule]]
        ax.plot(mid, vals, color=colour, marker="o", ms=3, lw=1.1, label=lab)
    ax.set_xticks(mid); ax.set_xticklabels(MARGIN_LABELS, fontsize=7.5)
    ax.set_xlabel("decision margin of the true output (ms)")
    ax.grid(True, axis="y")
    headline(ax, "a" if model == "ODE" else "b", f"{model}, predictions with MAE $<1$ ms")
axes[0].set_ylabel("consequential D2 (%)")
axes[1].legend(fontsize=6.5)
save(fig, "figS_rules_margin")

# ---- Supplement: PDE population ----
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw={"wspace": 0.55})
axes[0].hist(cond, bins=30, color=ORANGE, alpha=0.85)
axes[0].set_xlabel("mean conduction time (ms)"); axes[0].set_ylabel("patients")
headline(axes[0], "a", "fiber conduction time")
alpha_ev = np.array([h["alpha_v"] for h in ev]); k_ev = np.array([h["coupling"] for h in ev])
sc = axes[1].scatter(alpha_ev, [f.mean() for f in far], c=k_ev, s=5, cmap="viridis")
axes[1].set_xscale("log"); axes[1].set_xlabel(r"$\alpha_V$"); axes[1].set_ylabel("mean AV, far end (ms)")
cb = fig.colorbar(sc, ax=axes[1], pad=0.02); cb.set_label("$K$", fontsize=8); cb.ax.tick_params(labelsize=7)
headline(axes[1], "b", "smooth response")
axes[2].scatter(alpha_ev, runtime, s=5, color=ORANGE, label="PDE, 81 points")
axes[2].scatter([h["alpha_v"] for h in ev_ode], ode_runtime, s=3, color=BLUE, alpha=0.4, label="ODE")
axes[2].set_xscale("log"); axes[2].set_xlabel(r"$\alpha_V$"); axes[2].set_ylabel("CPU time per patient (s)")
axes[2].legend(fontsize=6.5, markerscale=2)
headline(axes[2], "c", "cost")
for ax in axes[1:]:
    ax.set_xticks([3, 5, 10, 20, 30]); ax.set_xticklabels(["3", "5", "10", "20", "30"]); ax.minorticks_off()
for ax in axes:
    ax.grid(True, axis="y")
save(fig, "figS_pde_population")

# =============================================================================
# 5. Supplement tables, written as LaTeX fragments (input by the supplement)
# =============================================================================
TAB = os.path.join(HERE, "v06_tables")
os.makedirs(TAB, exist_ok=True)


def pct(x, digits=2):
    v = 100 * x
    if v != 0 and abs(v) < 0.005:
        return "$<0.01$"
    return f"{v:.{digits}f}"


def thou(n):
    return f"{int(n):,}".replace(",", "{,}")


def write(name, text):
    with open(os.path.join(TAB, name), "w") as stream:
        stream.write(text)
    print("wrote table", name)


RULE_TEX = {"baseline": "baseline", "activation_priority": "activation priority",
            "pacing_limit_20": r"pacing limit $20\%$", "pacing_limit_30": r"pacing limit $30\%$",
            "activation_limit_170": r"activation limit $170\ms$", "activation_limit_180": r"activation limit $180\ms$"}

# consequential D2 by rule and training size
lines = []
for model in ("ODE", "PDE"):
    sizes = sorted(int(k) for k in rules_out[model]["by_size"]["baseline"])
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{%d}{l}{\emph{%s}}\\" % (len(sizes) + 1, model))
    lines.append("Rule & " + " & ".join(f"$n={n}$" for n in sizes) + r"\\")
    lines.append(r"\midrule")
    for rule in RULE_TEX:
        d = rules_out[model]["by_size"][rule]
        lines.append(RULE_TEX[rule] + " & " + " & ".join(pct(d[n]) for n in sizes) + r"\\")
write("rules_by_size.tex", "\n".join(l for l in lines if l) + "\n")

# consequential by decision margin, predictions with MAE < 1 ms
lines = []
for model in ("ODE", "PDE"):
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % model)
    for rule in RULE_TEX:
        bins = rules_out[model]["by_margin"][rule]
        lines.append(RULE_TEX[rule] + " & " + " & ".join(
            f"{pct(b['cons'])} ({thou(b['n'])})" for b in bins) + r"\\")
write("rules_by_margin.tex", "\n".join(l for l in lines if l) + "\n")

# certification, both models, both rules, both alphas
lines = []
for model in ("ODE", "PDE"):
    for rule in ("baseline", "activation_priority"):
        for alpha in ("0.05", "0.1"):
            d = rules_out[model]["certification"][rule][alpha]
            for j, n in enumerate(sorted(d)):
                r = d[n]
                label = f"{model}, {RULE_TEX[rule]}, $\\alpha={float(alpha):.2f}$" if j == 0 else ""
                lines.append(f"{label} & {n} & {r['bound']:.3g} & {100 * r['coverage']:.1f} & {100 * r['certified']:.1f} & "
                             f"{100 * r['wrong']:.2f} & {r['cert_wrong']} of {thou(r['decisions'])} & {100 * r['wrong_caught']:.1f}"
                             + r"\\")
            lines.append(r"\midrule")
write("certification.tex", "\n".join(lines[:-1]) + "\n")

# PDE (and ODE) results by training size
lines = []
for model in ("ODE", "PDE"):
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % model)
    for r in OUT[model]["by_size"]:
        lines.append(f"{r['n']} & {r['mae']:.3g} & {r['rmse']:.3g} & {pct(r['any'])} & {pct(r['cons'][0])} & "
                     f"{pct(r['cons_min'],1)}--{pct(r['cons_max'],1)} & {pct(r['suboptimal'])} & {pct(r['unacceptable'])} & "
                     f"{pct(r['missed_option'])}" + r"\\")
write("by_size.tex", "\n".join(l for l in lines if l) + "\n")

# strata, both models
LAB = [r"$[0,1)$", r"$[1,2)$", r"$[2,5)$", r"$[5,10)$", r"$[10,20)$", r"$\ge20$"]
lines = []
for model in ("ODE", "PDE"):
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{5}{l}{\emph{%s}}\\" % model)
    for s_ in OUT[model]["strata"]:
        f = lambda t: f"{pct(t[0])} [{pct(t[1])}, {pct(t[2])}]"
        lines.append(f"{LAB[s_['stratum']]} & {thou(s_['cases'])} & {f(s_['any'])} & {f(s_['cons'])} & {f(s_['d1'])}" + r"\\")
write("strata.tex", "\n".join(l for l in lines if l) + "\n")

# pilot table for the diffusion coefficient
lines = []
for r in OUT["pde_verification"]["pilot"]:
    lines.append(f"{r['diffusion']:g} & {100 * r['one_to_one']:.0f} & {100 * r['restricted']:.0f} & {r['median_conduction_ms']:.1f} & "
                 f"{r['median_mean_av_ms']:.1f} & {r['runtime_seconds']:.1f} & {'yes' if r['passes'] else 'no'}" + r"\\")
write("pilot.tex", "\n".join(lines) + "\n")
