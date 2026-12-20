"""Table and numbers of the initial/boundary-condition sensitivity test (supplement, Section S10.3).

Usage (from the code folder of the repository):

    python analysis/make_icbc_tables.py \
        --sensitivity ../results/paper1_v06_ic_bc_sensitivity_full \
        --cache       ../results/ic_bc_sensitivity_cache \
        --ode         ../results/paper1_v05_full_results \
        --pde         ../results/paper1_v06_pde_full_results_n81

Writes analysis/v06_tables/icbc_summary.tex (rows of Table S15) and
analysis/icbc_numbers.json (every number quoted in the text). Reads saved output only.
"""

import argparse
import collections
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
for name in ("sensitivity", "cache", "ode", "pde"):
    ap.add_argument("--" + name, required=True)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "v06_tables"), exist_ok=True)

summary = pd.read_csv(os.path.join(args.sensitivity, "sensitivity_summary.csv"))
changes = pd.read_csv(os.path.join(args.sensitivity, "decision_changes.csv"))
settings = json.load(open(os.path.join(args.sensitivity, "settings.json")))
published = {"ODE": json.load(open(os.path.join(args.ode, "evaluation_hearts.json")))["accepted"],
             "PDE": json.load(open(os.path.join(args.pde, "evaluation_hearts.json")))["accepted"]}
RULES = ["baseline", "activation_priority", "pacing_limit_20", "pacing_limit_30",
         "activation_limit_170", "activation_limit_180"]


def per_beat(model, name):
    """Per patient: largest change over all beats, over the first 20 and over the last 20 recorded beats."""
    rows = []
    for path in glob.glob(os.path.join(args.cache, f"{model}_heart*_{name}.json")):
        r = json.load(open(path))
        if r["status"] != "accepted":
            continue
        base = published[model][r["heart"]]
        d = np.abs(np.asarray(r["intervals_ms"]) - np.asarray(base["intervals_ms"]))
        rows.append({"alpha_v": base["alpha_v"], "all": d.max(), "first20": d[:20].max(), "last20": d[-20:].max()})
    return pd.DataFrame(rows)


LABEL = {"ic_scale": "Initial values scaled", "ic_profile": "Non-uniform initial fiber state",
         "bc_flux_far": "Flux at the far end", "bc_flux_near": "Flux at the near end",
         "junction": "Atrial input region"}
OUT = {"settings": {k: settings[k] for k in ("seed", "epsilons", "pde_reproduction_max_ms", "ode_reproduction_max_ms")},
       "rows": []}
lines = []
for model in ("PDE", "ODE"):
    sub = summary[(summary.model == model) & (summary.perturbation != "baseline")]
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{8}{l}{\emph{%s model (%d patients)}}\\" % (model, int(sub.patients.iloc[0])))
    previous = None
    for r in sub.itertuples():
        kind = r.perturbation.rsplit("_", 1)[0]
        pb = per_beat(model, r.perturbation)
        d1_all = max(getattr(r, f"d1_changes_{k}") for k in RULES)
        d2_all = max(getattr(r, f"d2_changes_{k}") for k in RULES)
        row = {"model": model, "perturbation": r.perturbation, "eps_pct": r.eps_pct,
               "lost": int(r.lost_one_to_one), "median": r.max_change_median_ms, "p95": r.max_change_p95_ms,
               "max": r.max_change_max_ms, "last20_max": float(pb["last20"].max()),
               "last20_median": float(pb["last20"].median()),
               "first20_over_1ms": int((pb["first20"] > 1).sum()),
               "first20_over_1ms_low_alpha": int(((pb["first20"] > 1) & (pb["alpha_v"] < 5)).sum()),
               "low_alpha_patients": int((pb["alpha_v"] < 5).sum()),
               "d2_baseline": int(r.d2_changes_baseline), "d2_any_rule": int(d2_all),
               "d1_baseline": int(r.d1_changes_baseline), "d1_any_rule": int(d1_all),
               "d3_changed": bool(r.d3_delay_ms != r.d3_delay_baseline_ms)}
        OUT["rows"].append(row)
        label = LABEL[kind] if kind != previous else ""
        previous = kind
        lines.append(f"{label} & ${r.eps_pct:+.0f}\\%$ & {r.max_change_median_ms:.3f} & {r.max_change_p95_ms:.3f} & "
                     f"{r.max_change_max_ms:.3f} & {row['last20_max']:.3f} & {row['d2_baseline']} ({row['d2_any_rule']}) & "
                     f"{row['d1_baseline']} ({row['d1_any_rule']})" + r"\\")
with open(os.path.join(HERE, "v06_tables", "icbc_summary.tex"), "w") as f:
    f.write("\n".join(l for l in lines if l) + "\n")

# decision changes and margins
ch = changes[changes.rule == "baseline"]
OUT["d2_changes_baseline"] = [{"model": c.model, "perturbation": c.perturbation, "heart": int(c.heart),
                               "from_ms": c.baseline_delay_ms, "to_ms": c.perturbed_delay_ms,
                               "margin_ms": c.baseline_margin_ms, "max_change_ms": c.max_abs_change_ms}
                              for c in ch.itertuples()]
OUT["patient_change_pairs"] = {m: int(summary[(summary.model == m) & (summary.perturbation != "baseline")].patients.sum())
                               for m in ("PDE", "ODE")}
OUT["d3_changes"] = int((summary.d3_delay_ms != summary.d3_delay_baseline_ms).sum())
OUT["lost_one_to_one"] = int(summary.lost_one_to_one.sum())

# where does the longest beat fall in the published sequences?
for model, ev in published.items():
    idx = np.array([int(np.argmax(h["intervals_ms"])) for h in ev])
    alpha = np.array([h["alpha_v"] for h in ev])
    atrial = [int(np.argmax(h["cycle_lengths_ms"])) for h in ev]
    OUT[f"longest_beat_{model}"] = {
        "most_common_index": collections.Counter(idx.tolist()).most_common(4),
        "longest_atrial_cycle_index": collections.Counter(atrial).most_common(1),
        "median_index_alpha_below_5": float(np.median(idx[alpha < 5])),
        "median_index_alpha_5_or_more": float(np.median(idx[alpha >= 5]))}

# surrogate rates against the changed model (subset of patients)
OUT["gp_rates"] = [{"model": r.model, "perturbation": r.perturbation,
                    "conseq_pct": 100 * r.gp_consequential / r.gp_comparisons,
                    "conseq_unperturbed_pct": 100 * r.gp_consequential_baseline / r.gp_comparisons_baseline,
                    "accurate_conseq_pct": 100 * r.gp_consequential_accurate / max(1, r.gp_accurate),
                    "accurate_conseq_unperturbed_pct": 100 * r.gp_consequential_accurate_baseline / max(1, r.gp_accurate_baseline),
                    "category_changes": int(r.gp_category_changes)}
                   for r in summary.itertuples() if r.perturbation != "baseline"]
json.dump(OUT, open(os.path.join(HERE, "icbc_numbers.json"), "w"), indent=1, default=float)
print("wrote v06_tables/icbc_summary.tex and icbc_numbers.json")
