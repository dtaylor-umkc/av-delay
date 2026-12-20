"""Version 06: decision-rule and certification analysis, shared by the ODE and PDE studies.

Given the full-model (FOM) sequences, the surrogate predictions of every GP fit,
and a calibration set, this module produces:

  heart_margins.csv              per heart and rule: D1 and D2 decision margins of
                                 the FOM sequence, and the longest-beat distance
  decision_rules_cases.csv.gz    per heart x GP fit x rule: accuracy, D2 category,
                                 consequential flag, D1 mismatch
  certification.csv              per GP fit x rule x alpha: conformal bound, coverage,
                                 certified fraction, certified-but-wrong count, ...
  rules_summary.csv              per rule x training size (t-intervals over repetitions)
  rules_by_accuracy.csv          per rule x MAE stratum (pooled)
  rules_by_margin.csv            per rule x D2-margin bin, predictions with MAE < 1 ms
  certification_summary.csv      per rule x alpha x training size (means over repetitions)
  decision_analysis_report.txt   plain-language summary

No simulation is run here. The work for different GP fits runs in parallel.
"""

import csv
import gzip
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from p23_case_analysis import compare_case
from p24_statistics import across_repetitions
from p32_decision_rules import RULES, decision_margins, longest_beat_distance
from p33_certification import ALPHAS, certification_rows

MAE_BIN_EDGES = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, float("inf"))
MARGIN_BIN_EDGES = (0.0, 0.25, 0.5, 1.0, 2.5, float("inf"))


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


# ----------------------------------------------------------------------------
# Work for one GP fit (run in a worker process)
# ----------------------------------------------------------------------------
def _one_fit(job):
    rep, size, fom_eval, gp_eval, fom_cal, gp_cal, test_index, rules = job
    cases = []
    consequential = {name: np.zeros(len(test_index), bool) for name in rules}
    position = {h: k for k, h in enumerate(test_index)}
    for name, rule in rules.items():
        for h, (f, g) in enumerate(zip(fom_eval, gp_eval)):
            row, _, _ = compare_case(f, g, rule)
            cases.append({"repetition": rep, "training_size": size, "heart": h + 1, "rule": name,
                          "mae_ms": row["mae_ms"], "max_abs_error_ms": row["max_abs_error_ms"],
                          "category": row["category"], "consequential": row["consequential"],
                          "decision_disagreement": row["decision_disagreement"],
                          "d1_differs": int(row["acceptability_mismatches"] > 0)})
            if h in position:
                consequential[name][position[h]] = bool(row["consequential"])
    cert = certification_rows(fom_eval[test_index], gp_eval[test_index], fom_cal, gp_cal,
                              rules, ALPHAS, consequential)
    for row in cert:
        row.update(repetition=rep, training_size=size)
    return cases, cert


def _margin_job(job):
    index, sequence, rules = job
    out = []
    for name, rule in rules.items():
        m = decision_margins(sequence, rule)
        out.append({"heart": index + 1, "rule": name, **m,
                    "longest_beat_distance_ms": longest_beat_distance(sequence, rule)})
    return out


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def run_analysis(out_dir, fom_eval, fits, fom_cal, cal_predictions, test_index,
                 rules=RULES, workers=6, say=print, label=""):
    """Run the whole analysis.

    fom_eval        array (hearts, beats), FOM sequences of the evaluation hearts
    fits            list of (repetition, size, gp_eval array)
    fom_cal         array, FOM sequences of the calibration hearts
    cal_predictions dict {(repetition, size): gp predictions for the calibration hearts}
    test_index      evaluation-heart indices used to test certification
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fom_eval = np.asarray(fom_eval, float)
    fom_cal = np.asarray(fom_cal, float)
    test_index = np.asarray(test_index, int)

    say(f"Decision analysis {label}: margins of {len(fom_eval)} FOM sequences under {len(rules)} rules")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        margin_rows = [r for part in pool.map(_margin_job, [(i, s, rules) for i, s in enumerate(fom_eval)],
                                              chunksize=20) for r in part]
    write_csv(out / "heart_margins.csv", margin_rows)
    margin_of = {(r["heart"], r["rule"]): r for r in margin_rows}

    say(f"Decision analysis {label}: {len(fits)} GP fits x {len(rules)} rules (decisions and certification)")
    jobs = [(rep, size, fom_eval, np.asarray(gp, float), fom_cal,
             np.asarray(cal_predictions[(rep, size)], float), test_index, rules)
            for rep, size, gp in fits]
    case_rows, cert_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (cases, cert) in enumerate(pool.map(_one_fit, jobs), 1):
            case_rows += cases
            cert_rows += cert
            if k % 10 == 0 or k == len(jobs):
                say(f"    {k}/{len(jobs)} fits analysed")
    for row in case_rows:
        m = margin_of[(row["heart"], row["rule"])]
        row["fom_d2_margin_ms"] = m["d2_margin_ms"]
        row["fom_d1_margin_ms"] = m["d1_margin_ms"]
        row["fom_longest_beat_distance_ms"] = m["longest_beat_distance_ms"]
    write_csv(out / "decision_rules_cases.csv.gz", case_rows)
    write_csv(out / "certification.csv", cert_rows)

    summaries = summarize(case_rows, cert_rows, rules)
    for name, rows in summaries.items():
        write_csv(out / f"{name}.csv", rows)
    text = report(summaries, rules, label)
    (out / "decision_analysis_report.txt").write_text(text, encoding="utf-8")
    say(f"Decision analysis {label}: done")
    return summaries, text


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def summarize(case_rows, cert_rows, rules):
    sizes = sorted({r["training_size"] for r in case_rows})
    rules_summary, by_accuracy, by_margin, cert_summary = [], [], [], []
    for name in rules:
        rows = [r for r in case_rows if r["rule"] == name]
        for size in sizes:
            group = [r for r in rows if r["training_size"] == size]
            reps = sorted({r["repetition"] for r in group})
            per_rep = {k: [] for k in ("mae", "any", "cons", "d1")}
            for rep in reps:
                g = [r for r in group if r["repetition"] == rep]
                per_rep["mae"].append(np.mean([r["mae_ms"] for r in g]))
                per_rep["any"].append(np.mean([r["decision_disagreement"] for r in g]))
                per_rep["cons"].append(np.mean([r["consequential"] for r in g]))
                per_rep["d1"].append(np.mean([r["d1_differs"] for r in g]))
            row = {"rule": name, "training_size": size, "fits": len(reps)}
            for key, label in (("mae", "mean_mae_ms"), ("any", "d2_differs"),
                               ("cons", "d2_consequential"), ("d1", "d1_differs")):
                s = across_repetitions(per_rep[key])
                row.update({label: s["mean"], f"{label}_ci_low": s["ci_low"],
                            f"{label}_ci_high": s["ci_high"]})
            rules_summary.append(row)
        for low, high in zip(MAE_BIN_EDGES[:-1], MAE_BIN_EDGES[1:]):
            g = [r for r in rows if low <= r["mae_ms"] < high]
            if g:
                by_accuracy.append({"rule": name, "mae_low_ms": low, "mae_high_ms": high,
                                    "comparisons": len(g),
                                    "d2_differs": float(np.mean([r["decision_disagreement"] for r in g])),
                                    "d2_consequential": float(np.mean([r["consequential"] for r in g])),
                                    "d1_differs": float(np.mean([r["d1_differs"] for r in g]))})
        accurate = [r for r in rows if r["mae_ms"] < 1.0]
        for low, high in zip(MARGIN_BIN_EDGES[:-1], MARGIN_BIN_EDGES[1:]):
            g = [r for r in accurate if low <= r["fom_d2_margin_ms"] < high]
            if g:
                by_margin.append({"rule": name, "margin_low_ms": low, "margin_high_ms": high,
                                  "comparisons": len(g), "hearts": len({r["heart"] for r in g}),
                                  "d2_differs": float(np.mean([r["decision_disagreement"] for r in g])),
                                  "d2_consequential": float(np.mean([r["consequential"] for r in g]))})
    keys = ("bound_ms", "coverage", "d2_certified_fraction", "d2_wrong_overall_fraction",
            "d2_certified_and_wrong_fraction", "d1_certified_fraction")
    for name in rules:
        for alpha in ALPHAS:
            for size in sizes:
                g = [r for r in cert_rows if r["rule"] == name and r["alpha"] == alpha
                     and r["training_size"] == size]
                if not g:
                    continue
                row = {"rule": name, "alpha": alpha, "training_size": size, "fits": len(g),
                       "test_hearts_per_fit": g[0]["test_hearts"],
                       "certified_and_wrong_total": int(sum(r["d2_certified_and_wrong"] for r in g)),
                       "decisions_total": int(sum(r["test_hearts"] for r in g))}
                for k in keys:
                    vals = [r[k] for r in g if r[k] != "" and np.isfinite(r[k])]
                    row[f"mean_{k}"] = float(np.mean(vals)) if vals else ""
                caught = [r["d2_wrong_caught_fraction"] for r in g if r["d2_wrong_caught_fraction"] != ""]
                row["mean_d2_wrong_caught_fraction"] = float(np.mean(caught)) if caught else ""
                cert_summary.append(row)
    return {"rules_summary": rules_summary, "rules_by_accuracy": by_accuracy,
            "rules_by_margin": by_margin, "certification_summary": cert_summary}


def report(summaries, rules, label):
    lines = [f"DECISION-RULE AND CERTIFICATION ANALYSIS {label}".strip(), ""]
    lines.append("1. CONSEQUENTIAL D2 DISAGREEMENT BY RULE AND TRAINING SIZE (mean over repetitions)")
    sizes = sorted({r["training_size"] for r in summaries["rules_summary"]})
    lines.append("   rule                    " + "".join(f"{s:>8d}" for s in sizes))
    for name in rules:
        vals = {r["training_size"]: r["d2_consequential"] for r in summaries["rules_summary"] if r["rule"] == name}
        lines.append(f"   {name:24s}" + "".join(f"{100 * vals[s]:7.2f}%" for s in sizes))
    lines += ["", "2. ACCURATE PREDICTIONS (MAE < 1 ms): CONSEQUENTIAL RATE BY D2 DECISION MARGIN"]
    for name in rules:
        parts = [f"[{r['margin_low_ms']:g},{r['margin_high_ms']:g}) {100 * r['d2_consequential']:.2f}% "
                 f"(n={r['comparisons']})" for r in summaries["rules_by_margin"] if r["rule"] == name]
        lines.append(f"   {name:22s} " + "; ".join(parts))
    lines += ["", "3. CERTIFICATION (split-conformal bound from the calibration hearts)",
              "   rule / alpha / size: bound (ms) | coverage | certified | wrong overall | certified AND wrong"]
    for r in summaries["certification_summary"]:
        if r["rule"] not in ("baseline", "activation_priority"):
            continue
        bound = r["mean_bound_ms"]
        lines.append(f"   {r['rule']:20s} a={r['alpha']:.2f} n={r['training_size']:4d}: "
                     f"{bound:7.3f} | {100 * r['mean_coverage']:6.1f}% | "
                     f"{100 * r['mean_d2_certified_fraction']:6.1f}% | "
                     f"{100 * r['mean_d2_wrong_overall_fraction']:6.2f}% | "
                     f"{r['certified_and_wrong_total']} of {r['decisions_total']}")
    lines += ["", "Definitions: 'certified' = the decision provably cannot change for any true sequence",
              "within the conformal bound of the prediction; 'certified AND wrong' should be rare",
              "(at most about alpha) because it requires the bound to fail for that heart."]
    return "\n".join(lines) + "\n"
