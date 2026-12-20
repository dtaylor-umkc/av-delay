"""Paper 1, Version 05: FOM -> GP -> three pacing decisions.

Run from this folder:

    python p25_run_experiment.py            # SMALL run (default)
    python p25_run_experiment.py --full     # FULL run

SMALL and FULL use the same scientific design; FULL adds GP repetitions,
a larger training size and more Monte Carlo hearts. Both share the FOM
cache in ./fom_cache_v05, so the full run reuses every heart the small run
simulated. Interrupted runs restart where they stopped.

Design summary (details: README.md and notebook Entry 33)
  FOM        V04 coupled oscillators + 0.5% atrial-rate variability (p19)
  Hearts     alpha_V log-uniform [3, 30], K uniform [0.18, 0.32], strict 1:1
  GP         V04 GP (p09) + 5 optimizer restarts, 200 AV intervals, nested sizes
  Decisions  unchanged V04 rules (p14); consequences evaluated with the FOM
"""

import argparse
import csv
import gzip
import json
import os
import platform
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

from p09_gp_model import train_gp, predict_av_intervals
from p20_fom_heart import simulation_signature
from p22_parallel_fom import collect_hearts
from p23_case_analysis import compare_case, compare_robust, CATEGORIES, CONSEQUENTIAL
from p24_statistics import wilson_interval, paired_bootstrap_difference, across_repetitions


# ============================================================================
# SETTINGS: every experimental choice is declared here.
# ============================================================================

MODES = {
    "small": {"training_sizes": (8, 16, 32, 64, 128), "repetitions": 3,
              "evaluation_hearts": 300, "output": "paper1_v05_small_results"},
    # Full-run sizes revised after the small run (notebook Entry 34): 256 dropped
    # (128 already gives ~0.01 ms MAE); 12, 24, 48 added where errors are 0.1-10 ms.
    "full": {"training_sizes": (8, 12, 16, 24, 32, 48, 64, 128), "repetitions": 10,
             "evaluation_hearts": 1000, "output": "paper1_v05_full_results"},
}

DAMPING_BOUNDS = (3.0, 30.0)          # log-uniform
COUPLING_BOUNDS = (0.18, 0.32)        # uniform
RANDOM_SEED = 50500
FOM_WORKERS = 6
CANDIDATE_FACTOR = 1.5                # candidates generated per required heart
FOM_CACHE = Path("fom_cache_v05")     # shared by small and full runs

# Decision policy: unchanged from V04. Provisional synthetic choices (Decision 3 deferred).
POLICY = {
    "delays_ms": tuple(float(d) for d in range(120, 201, 5)),
    "maximum_pacing_fraction": 0.25,
    "maximum_mean_activation_ms": 175.0,
    "pacing_weight": 0.5,
    "activation_reference_ms": 200.0,
}

# Pre-specified accuracy strata for the central analysis (ms of MAE).
MAE_BIN_EDGES = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, float("inf"))
BOOTSTRAP_REPLICATES = 2000
GP_BOUNDS = (1e-3, 1e3)               # p09 kernel bounds, used to flag hyperparameters at a bound
GP_OPTIMIZER_RESTARTS = 5             # extra random starts; avoids the collapsed fits seen in V04

FULL_BUDGET_HOURS = 48.0
BUDGET_SAFETY_FRACTION = 0.85


# ============================================================================
# SMALL UTILITIES
# ============================================================================

class Run:
    """Holds the mode, output folder and clock for one execution."""

    def __init__(self, mode):
        self.mode = mode
        self.config = MODES[mode]
        self.root = Path(self.config["output"])
        self.started = perf_counter()

    def say(self, message):
        line = (f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')} | "
                f"elapsed {perf_counter() - self.started:,.0f}s] {message}")
        print(line, flush=True)
        with (self.root / "progress.log").open("a", encoding="utf-8") as log:
            log.write(line + "\n")

    def timing(self, stage, seconds, details=""):
        path = self.root / "stage_timings.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(["timestamp_utc", "stage", "seconds", "details"])
            writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             stage, f"{seconds:.3f}", details])


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = []
        for row in rows:
            fields += [k for k in row if k not in fields]
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path, keep=None):
    """Read a CSV (optionally gzipped); `keep` limits the columns held in memory."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if keep is None:
            return list(reader)
        return [{k: row[k] for k in keep} for row in reader]


SUMMARY_COLUMNS = ("repetition", "training_size", "heart", "alpha_v", "coupling", "mae_ms",
                   "rmse_ms", "category", "consequential", "decision_disagreement",
                   "cost_regret", "fom_preferred_ms", "gp_preferred_ms", "fom_acceptable_count")


def settings_record(run):
    return {"mode": run.mode, **run.config, "damping_bounds_log_uniform": DAMPING_BOUNDS,
            "coupling_bounds_uniform": COUPLING_BOUNDS, "random_seed": RANDOM_SEED,
            "candidate_factor": CANDIDATE_FACTOR, "policy": POLICY,
            "mae_bin_edges_ms": [str(e) for e in MAE_BIN_EDGES],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "fom": simulation_signature(),
            "population": "independent draws; conditional on strict 1:1 conduction",
            "gp": "p09: C*RBF(ARD), normalize_y, alpha=1e-8, log(alpha_V) input",
            "gp_optimizer_restarts": GP_OPTIMIZER_RESTARTS}


def prepare(run):
    run.root.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(settings_record(run)))
    path = run.root / "settings.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != settings:
        raise RuntimeError(f"Settings differ from those already used in {run.root}. "
                           "Use a new output folder rather than mixing runs.")
    save_json(path, settings)
    save_json(run.root / "software_versions.json", {
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__})


# ============================================================================
# STAGE 1: FOM DATASETS
# ============================================================================

def dataset(run, kind, repetition=0):
    """Load or generate the evaluation set or one training set."""
    if kind == "evaluation":
        count, seed = run.config["evaluation_hearts"], RANDOM_SEED + 1_000_000
        path = run.root / "evaluation_hearts.json"
    else:
        count, seed = max(run.config["training_sizes"]), RANDOM_SEED + repetition
        path = run.root / f"training_hearts_{repetition:02d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["accepted"]

    run.say(f"FOM {kind} set {repetition or ''}: need {count} accepted hearts")
    started = perf_counter()
    accepted, attempted = collect_hearts(count, DAMPING_BOUNDS, COUPLING_BOUNDS, seed,
                                         FOM_CACHE, FOM_WORKERS, CANDIDATE_FACTOR, run.say)
    seconds = perf_counter() - started
    save_json(path, {"sampling_seed": seed, "accepted": accepted, "attempted": attempted})
    rejected = sum(a["status"] != "accepted" for a in attempted)
    run.timing(f"fom_{kind}", seconds, f"{len(attempted)} attempted, {rejected} rejected")
    run.say(f"FOM {kind} set done in {seconds:,.0f}s ({rejected} of {len(attempted)} rejected)")
    return accepted


def budget_check(run):
    """FULL mode: stop early if projected FOM time exceeds 85% of 48 h."""
    if run.mode != "full":
        return
    rows = [r for r in read_csv(run.root / "stage_timings.csv") if r["stage"] == "fom_evaluation"]
    if not rows:
        return    # evaluation set came from the cache; nothing to project
    per_heart = float(rows[-1]["seconds"]) / run.config["evaluation_hearts"]
    remaining = run.config["repetitions"] * max(run.config["training_sizes"])
    hours = (perf_counter() - run.started + per_heart * remaining) / 3600
    run.say(f"Projected FOM time for the full run: {hours:.1f} h (GP and analysis extra)")
    if hours > FULL_BUDGET_HOURS * BUDGET_SAFETY_FRACTION:
        raise RuntimeError("Projected FOM time exceeds 85% of the 48-hour budget.")


# ============================================================================
# STAGE 2: ONE REPETITION (all training sizes)
# ============================================================================

def fit_gp(subset):
    """Fit the unchanged p09 GP, capturing warnings and fitted hyperparameters."""
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = train_gp([[h["alpha_v"], h["coupling"]] for h in subset],
                         [h["intervals_ms"] for h in subset],
                         optimizer_restarts=GP_OPTIMIZER_RESTARTS)
    kernel = model["gp"].kernel_
    amplitude = float(kernel.k1.constant_value)
    lengths = [float(x) for x in np.atleast_1d(kernel.k2.length_scale)]
    values = [amplitude] + lengths
    at_bound = any(v <= GP_BOUNDS[0] * 1.01 or v >= GP_BOUNDS[1] / 1.01 for v in values)
    messages = sorted({f"{w.category.__name__}: {str(w.message)[:120]}" for w in caught})
    info = {"fit_seconds": round(perf_counter() - started, 3), "kernel": str(kernel),
            "amplitude": amplitude, "length_scale_log_alpha": lengths[0],
            "length_scale_coupling": lengths[1],
            "log_marginal_likelihood": float(model["gp"].log_marginal_likelihood_value_),
            "warning_count": len(caught), "hyperparameter_at_bound": int(at_bound),
            "warnings": " | ".join(messages)}
    return model, info


def run_repetition(run, repetition, evaluation):
    done = run.root / f"repetition_{repetition:02d}_complete.json"
    if done.exists():
        run.say(f"Repetition {repetition} already complete; skipping")
        return
    training = dataset(run, "training", repetition)
    if {(h["alpha_v"], h["coupling"]) for h in training} & \
       {(h["alpha_v"], h["coupling"]) for h in evaluation}:
        raise RuntimeError("Training and evaluation hearts overlap")

    started = perf_counter()
    fom_av = np.array([h["intervals_ms"] for h in evaluation])
    eval_inputs = [[h["alpha_v"], h["coupling"]] for h in evaluation]
    delays = POLICY["delays_ms"]
    case_rows, robust_rows, curve_rows, fit_rows, predictions = [], [], [], [], {}

    for size in run.config["training_sizes"]:
        model, info = fit_gp(training[:size])
        fit_rows.append({"repetition": repetition, "training_size": size, **info})
        run.say(f"Rep {repetition}, size {size}: GP fitted in {info['fit_seconds']}s; "
                f"warnings {info['warning_count']}; at bound {bool(info['hyperparameter_at_bound'])}")
        gp_av = np.asarray(predict_av_intervals(model, eval_inputs))
        predictions[f"size_{size}"] = gp_av.astype(np.float32)

        fom_ok, gp_ok, fom_cost, gp_cost = [], [], [], []
        for index, (heart, fom_seq, gp_seq) in enumerate(zip(evaluation, fom_av, gp_av), 1):
            row, fom, gp = compare_case(fom_seq, gp_seq, POLICY)
            case_rows.append({"repetition": repetition, "training_size": size, "heart": index,
                              "alpha_v": heart["alpha_v"], "coupling": heart["coupling"], **row})
            fom_ok.append(fom["acceptable"]); gp_ok.append(gp["acceptable"])
            fom_cost.append(fom["costs"]); gp_cost.append(gp["costs"])

        fom_ok, gp_ok = np.array(fom_ok), np.array(gp_ok)
        robust = compare_robust(fom_ok, np.array(fom_cost), gp_ok, np.array(gp_cost), delays)
        i, j = robust["fom_choice_index"], robust["gp_choice_index"]
        low, high = ((0.0, 0.0) if i == j else paired_bootstrap_difference(
            fom_ok[:, i], fom_ok[:, j], BOOTSTRAP_REPLICATES, seed=repetition * 1000 + size))
        n = len(evaluation)
        w_low, w_high = wilson_interval(int(fom_ok[:, i].sum()), n)
        robust_rows.append({
            "repetition": repetition, "training_size": size, "hearts": n,
            **{k: v for k, v in robust.items() if not isinstance(v, np.ndarray)
               and not k.endswith("_index")},
            "fom_probability_ci_low": w_low, "fom_probability_ci_high": w_high,
            "probability_regret_ci_low": low, "probability_regret_ci_high": high,
            "regret_distinguishable_from_zero": int(low > 0),
        })
        for k, d in enumerate(delays):
            curve_rows.append({"repetition": repetition, "training_size": size, "delay_ms": d,
                               "fom_probability": float(robust["fom_probabilities"][k]),
                               "gp_probability": float(robust["gp_probabilities"][k])})

    write_csv(run.root / f"cases_{repetition:02d}.csv.gz", case_rows)
    write_csv(run.root / f"robust_{repetition:02d}.csv", robust_rows)
    write_csv(run.root / f"robust_curves_{repetition:02d}.csv", curve_rows)
    write_csv(run.root / f"gp_fits_{repetition:02d}.csv", fit_rows)
    np.savez_compressed(run.root / f"gp_predictions_{repetition:02d}.npz", **predictions)
    seconds = perf_counter() - started
    run.timing("gp_and_decisions", seconds, f"repetition {repetition}")
    save_json(done, {"repetition": repetition, "seconds": seconds, "cases": len(case_rows)})
    run.say(f"Repetition {repetition} complete ({len(case_rows):,} case comparisons)")


# ============================================================================
# STAGE 3: SUMMARIES
# ============================================================================

def number(value):
    return float(value) if value not in ("", None) else float("nan")


def fit_level_summary(cases):
    """One row per GP fit (repetition x training size): the primary unit."""
    groups = defaultdict(list)
    for c in cases:
        groups[(int(c["repetition"]), int(c["training_size"]))].append(c)
    rows = []
    for (rep, size), group in sorted(groups.items()):
        n = len(group)
        counts = {cat: sum(c["category"] == cat for c in group) for cat in CATEGORIES}
        regrets = [number(c["cost_regret"]) for c in group if c["category"] == "suboptimal"]
        row = {"repetition": rep, "training_size": size, "hearts": n,
               "mean_mae_ms": float(np.mean([number(c["mae_ms"]) for c in group])),
               "median_mae_ms": float(np.median([number(c["mae_ms"]) for c in group])),
               "mean_rmse_ms": float(np.mean([number(c["rmse_ms"]) for c in group])),
               "fraction_disagreement": sum(int(c["decision_disagreement"]) for c in group) / n,
               "fraction_consequential": sum(int(c["consequential"]) for c in group) / n,
               "mean_cost_regret_when_suboptimal": float(np.mean(regrets)) if regrets else ""}
        row.update({f"fraction_{cat}": counts[cat] / n for cat in CATEGORIES})
        rows.append(row)
    return rows


def size_summary(fit_rows, robust_rows):
    """Across-repetition mean, SD, range and t-interval at each training size."""
    metrics = ["mean_mae_ms", "fraction_disagreement", "fraction_consequential"] + \
              [f"fraction_{c}" for c in CATEGORIES]
    robust_metrics = ["robust_disagreement", "probability_regret",
                      "regret_distinguishable_from_zero", "gp_overstatement"]
    rows = []
    for size in sorted({int(r["training_size"]) for r in fit_rows}):
        fits = [r for r in fit_rows if int(r["training_size"]) == size]
        rob = [r for r in robust_rows if int(r["training_size"]) == size]
        for name, source in [(m, fits) for m in metrics] + [(m, rob) for m in robust_metrics]:
            stats_row = across_repetitions([number(r[name]) for r in source])
            rows.append({"training_size": size, "metric": name, **stats_row})
    return rows


def accuracy_conditioned(cases):
    """Decision outcomes within pre-specified MAE strata, by training size and overall.

    Cases in a stratum share GP fits and hearts, so the 'fits' and 'hearts'
    columns are given; the pooled fractions are descriptive.
    """
    rows = []
    sizes = sorted({int(c["training_size"]) for c in cases})
    for size in sizes + ["all"]:
        group = cases if size == "all" else [c for c in cases if int(c["training_size"]) == size]
        for low, high in zip(MAE_BIN_EDGES[:-1], MAE_BIN_EDGES[1:]):
            stratum = [c for c in group if low <= number(c["mae_ms"]) < high]
            if not stratum:
                continue
            n = len(stratum)
            row = {"training_size": size, "mae_low_ms": low, "mae_high_ms": high, "cases": n,
                   "fits": len({(c["repetition"], c["training_size"]) for c in stratum}),
                   "hearts": len({c["heart"] for c in stratum}),
                   "fraction_disagreement": sum(int(c["decision_disagreement"]) for c in stratum) / n,
                   "fraction_consequential": sum(int(c["consequential"]) for c in stratum) / n}
            row.update({f"fraction_{cat}": sum(c["category"] == cat for c in stratum) / n
                        for cat in CATEGORIES})
            rows.append(row)
    return rows


def population_summary(evaluation, cases):
    """FOM-only description of the synthetic population (for Decision 3)."""
    first = [c for c in cases if c["repetition"] == cases[0]["repetition"]
             and c["training_size"] == cases[0]["training_size"]]
    n = len(first)
    infeasible = sum(c["fom_preferred_ms"] == "" for c in first)
    all_ok = sum(int(c["fom_acceptable_count"]) == len(POLICY["delays_ms"]) for c in first)
    av = np.array([h["intervals_ms"] for h in evaluation])
    preferred = [number(c["fom_preferred_ms"]) for c in first if c["fom_preferred_ms"] != ""]
    rows = [
        {"quantity": "evaluation hearts", "value": n},
        {"quantity": "fraction with no acceptable delay (FOM)", "value": infeasible / n},
        {"quantity": "fraction with all 17 delays acceptable (FOM)", "value": all_ok / n},
        {"quantity": "fraction with a restricted acceptable set (FOM)", "value": (n - infeasible - all_ok) / n},
        {"quantity": "median within-heart AV SD (ms)", "value": float(np.median(av.std(axis=1)))},
        {"quantity": "median heart-mean AV (ms)", "value": float(np.median(av.mean(axis=1)))},
        {"quantity": "5th-95th pct of heart-mean AV (ms)",
         "value": f"{np.percentile(av.mean(axis=1), 5):.1f}-{np.percentile(av.mean(axis=1), 95):.1f}"},
    ]
    for d in POLICY["delays_ms"]:
        rows.append({"quantity": f"FOM preferred delay {d:g} ms (fraction of feasible)",
                     "value": (preferred.count(d) / len(preferred)) if preferred else ""})
    return rows


def write_report(run, fit_rows, robust_rows, accuracy_rows, population_rows, evaluation_attempts):
    sizes = sorted({int(r["training_size"]) for r in fit_rows})
    def mean_of(rows, key, size):
        values = [number(r[key]) for r in rows if int(r["training_size"]) == size]
        values = [v for v in values if v == v]
        return (np.mean(values), np.min(values), np.max(values)) if values else (np.nan,) * 3

    rejected = sum(a["status"] != "accepted" for a in evaluation_attempts)
    lines = [f"PAPER 1 - VERSION 05 - {run.mode.upper()} RUN REPORT",
             f"Total elapsed: {(perf_counter() - run.started) / 3600:.2f} h",
             f"Evaluation hearts: {run.config['evaluation_hearts']} accepted; {rejected} of "
             f"{len(evaluation_attempts)} candidates rejected (strict 1:1 test)",
             f"GP repetitions: {run.config['repetitions']}; training sizes: {sizes}", "",
             "1. NUMERICAL ACCURACY AND DECISIONS BY TRAINING SIZE",
             "   (mean across repetitions; [min-max across repetitions])",
             "   size |      MAE (ms)        | any disagreement | consequential    | unacceptable | suboptimal | missed",
             ]
    for s in sizes:
        mae = mean_of(fit_rows, "mean_mae_ms", s)
        dis = mean_of(fit_rows, "fraction_disagreement", s)
        con = mean_of(fit_rows, "fraction_consequential", s)
        un = mean_of(fit_rows, "fraction_unacceptable", s)[0]
        sub = mean_of(fit_rows, "fraction_suboptimal", s)[0]
        mis = mean_of(fit_rows, "fraction_missed_option", s)[0]
        lines.append(f"   {s:4d} | {mae[0]:7.2f} [{mae[1]:6.2f}-{mae[2]:6.2f}] | "
                     f"{dis[0]:6.1%} [{dis[1]:4.0%}-{dis[2]:4.0%}] | {con[0]:6.1%} [{con[1]:4.0%}-{con[2]:4.0%}] |"
                     f" {un:11.1%} | {sub:9.1%} | {mis:6.1%}")
    lines += ["", "2. DECISIONS WITHIN PRE-SPECIFIED ACCURACY STRATA (all training sizes pooled;",
              "   descriptive - cases share GP fits and hearts)",
              "   MAE stratum |  cases | fits | any disagreement | consequential | unacceptable | suboptimal | missed"]
    for r in [r for r in accuracy_rows if r["training_size"] == "all"]:
        high = "inf" if r["mae_high_ms"] == float("inf") else f"{r['mae_high_ms']:g}"
        lines.append(f"   {r['mae_low_ms']:>4g}-{high:<4} ms | {r['cases']:6d} | {r['fits']:4d} |"
                     f" {r['fraction_disagreement']:16.1%} | {r['fraction_consequential']:13.1%} |"
                     f" {r['fraction_unacceptable']:12.1%} | {r['fraction_suboptimal']:10.1%} | {r['fraction_missed_option']:6.1%}")
    lines += ["", "3. ROBUST DECISION (Monte Carlo across evaluation hearts)",
              "   size | fits disagreeing | mean probability regret | regret CI excludes 0 | mean GP overstatement"]
    for s in sizes:
        rob = [r for r in robust_rows if int(r["training_size"]) == s]
        lines.append(f"   {s:4d} | {sum(int(r['robust_disagreement']) for r in rob):3d} of {len(rob):<3d}       |"
                     f" {np.mean([number(r['probability_regret']) for r in rob]):23.3f} |"
                     f" {sum(int(r['regret_distinguishable_from_zero']) for r in rob):3d} of {len(rob):<3d}         |"
                     f" {np.mean([number(r['gp_overstatement']) for r in rob]):+.3f}")
    lines += ["", "4. FOM POPULATION (no GP involved)"]
    lines += [f"   {r['quantity']}: {r['value'] if isinstance(r['value'], str) else round(r['value'], 4)}"
              for r in population_rows if "preferred delay" not in r["quantity"]]
    lines += ["", "Definitions: 'consequential' = unacceptable (GP delay violates a FOM constraint),",
              "suboptimal (FOM-acceptable but higher FOM cost) or missed (FOM has an acceptable",
              "delay; GP finds none). 'Different delay, equal cost' is a disagreement but not consequential."]
    text = "\n".join(lines) + "\n"
    (run.root / "report.txt").write_text(text, encoding="utf-8")
    return text


def summarize(run, evaluation):
    run.say("Summarizing results")
    reps = range(1, run.config["repetitions"] + 1)
    cases = [row for r in reps
             for row in read_csv(run.root / f"cases_{r:02d}.csv.gz", SUMMARY_COLUMNS)]
    robust = [row for r in reps for row in read_csv(run.root / f"robust_{r:02d}.csv")]
    fits = [row for r in reps for row in read_csv(run.root / f"gp_fits_{r:02d}.csv")]
    write_csv(run.root / "gp_fits_all.csv", fits)
    write_csv(run.root / "robust_all.csv", robust)
    fit_rows = fit_level_summary(cases)
    write_csv(run.root / "fit_summary.csv", fit_rows)
    write_csv(run.root / "training_size_summary.csv", size_summary(fit_rows, robust))
    accuracy_rows = accuracy_conditioned(cases)
    write_csv(run.root / "accuracy_conditioned_summary.csv", accuracy_rows)
    population_rows = population_summary(evaluation, cases)
    write_csv(run.root / "fom_population_summary.csv", population_rows)
    attempts = json.loads((run.root / "evaluation_hearts.json").read_text())["attempted"]
    report = write_report(run, fit_rows, robust, accuracy_rows, population_rows, attempts)
    from p26_figures import make_figures
    make_figures(run.root, evaluation, POLICY["delays_ms"])
    run.say("Summaries, report.txt and figures written")
    print("\n" + report)


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="run the FULL design")
    run = Run("full" if parser.parse_args().full else "small")
    prepare(run)
    run.say(f"Paper 1 V05 {run.mode.upper()} run started: {run.config['repetitions']} repetitions, "
            f"training sizes {run.config['training_sizes']}, "
            f"{run.config['evaluation_hearts']} evaluation hearts, {FOM_WORKERS} workers")
    evaluation = dataset(run, "evaluation")
    budget_check(run)
    for repetition in range(1, run.config["repetitions"] + 1):
        run_repetition(run, repetition, evaluation)
    summarize(run, evaluation)
    run.say("Experiment complete")


if __name__ == "__main__":
    main()
