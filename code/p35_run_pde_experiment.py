"""Paper 1, Version 06: the PDE experiment (diffusive ventricular fiber) + decision certification.

Run from this folder:

    python p35_run_pde_experiment.py            # SMALL run: benchmark and validation (default)
    python p35_run_pde_experiment.py --full     # FULL run: the experiment

Options: --nodes N (fiber grid, default 41; results go to a folder ending _nN
when N is not 41) and --mesh-tolerance MS (mesh-check tolerance, default 0.5).

Both modes share the PDE cache in ./fom_cache_v06, so FULL reuses everything
SMALL simulated. Interrupted runs restart where they stopped.

WHAT A RUN DOES
  Stage 0  Verification (results in verification_report.txt), PASS/FAIL for each check:
             0a analytic Jacobian matches finite differences
             0b same-model check: with one fiber point the PDE code reproduces the
                ODE (p20) AV intervals
             0c choice of the diffusion coefficient D by rules fixed in this file
                (DIFFUSION_CANDIDATES, pilot criteria P1-P3, target conduction time)
             0d mesh convergence of the AV intervals (grids of (N+1)/2, N and 2N-1
                fiber points, where N = --nodes, default 41)
             0e stiffness index of the discretized PDE (same grids and the ODE)
             0f SMALL mode only: forecast of the FULL run time
  Stage 1  Full-model data: evaluation, calibration and training hearts
  Stage 2  GP fits, predictions, decisions (as in Version 05), for every repetition
  Stage 3  Summaries as in Version 05, plus the decision-rule and certification
           analysis (p34), report.txt and figures

The ODE results are NOT needed. (The ODE re-analysis is a separate script, p36.)
"""

import argparse
import json
import math
import platform
import statistics
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

import p25_run_experiment as v05
from p09_gp_model import train_gp
from p20_fom_heart import get_heart as get_ode_heart
from p21_population_sampling import sample_population
from p23_case_analysis import compare_case, compare_robust
from p24_statistics import wilson_interval, paired_bootstrap_difference
from p30_pde_model import FiberModel, check_jacobian
from p31_pde_heart import get_pde_heart, simulate_pde_heart, simulation_signature
from p32_decision_rules import BASELINE, decide
from p34_decision_analysis import run_analysis

# ============================================================================
# SETTINGS: every experimental choice is declared here.
# ============================================================================

MODES = {
    "small": {"training_sizes": (8, 12, 16, 24, 32), "repetitions": 2,
              "evaluation_hearts": 100, "calibration_hearts": 50,
              "output": "paper1_v06_pde_small_results"},
    "full": {"training_sizes": (8, 12, 16, 24, 32, 48, 64), "repetitions": 5,
             "evaluation_hearts": 500, "calibration_hearts": 200,
             "output": "paper1_v06_pde_full_results"},
}

DAMPING_BOUNDS = (3.0, 30.0)          # same population as the ODE study
COUPLING_BOUNDS = (0.18, 0.32)
RANDOM_SEED = 60600                   # different from the ODE study (50500)
FOM_WORKERS = 6
CANDIDATE_FACTOR = 1.5
FOM_CACHE = Path("fom_cache_v06")
POLICY = dict(BASELINE)               # the paper's decision rule (unchanged)

NODES = 41                            # fiber points used in the experiment
MESH_LEVELS = (21, 41, 81)
DIFFUSION_CANDIDATES = (0.01, 0.03, 0.1, 0.3, 1.0)
PILOT_HEARTS = 12
# Pilot criteria for choosing D (fixed before any PDE simulation was run):
PILOT_MIN_ONE_TO_ONE = 0.90           # P1: at least 90% of pilot hearts conduct one-to-one
PILOT_MIN_RESTRICTED = 0.25           # P2: at least 25% of accepted hearts face a real choice
PILOT_MIN_CONDUCTION_MS = 5.0         # P3: median conduction time across the fiber >= 5 ms
TARGET_CONDUCTION_MS = 45.0           # among passing D, choose the one whose median conduction
                                      # time is closest to 45 ms (normal His-Purkinje
                                      # conduction time, the HV interval, is about 35-55 ms)
MESH_TOLERANCE_MS = 0.5               # experiment-grid AV intervals within 0.5 ms of the next finer grid
                                      # (both NODES and MESH_TOLERANCE_MS can be set on the command line)
EQUIVALENCE_TOLERANCE_MS = 0.01       # one-point PDE code vs ODE code
GP_OPTIMIZER_RESTARTS = 5
BOOTSTRAP_REPLICATES = 2000


# ============================================================================
# UTILITIES
# ============================================================================

class Run:
    def __init__(self, mode, forced_diffusion=None):
        self.mode = mode
        self.config = MODES[mode]
        self.root = Path(self.config["output"] + ("" if NODES == 41 else f"_n{NODES}"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.started = perf_counter()
        self.forced_diffusion = forced_diffusion
        self.diffusion = None

    def say(self, message):
        line = f"[elapsed {perf_counter() - self.started:,.0f}s] {message}"
        print(line, flush=True)
        with (self.root / "progress.log").open("a", encoding="utf-8") as log:
            log.write(line + "\n")


def _pde_task(task):
    alpha_v, coupling, diffusion, nodes = task
    return get_pde_heart(alpha_v, coupling, diffusion, nodes, str(FOM_CACHE))


def run_pde_batch(tasks, workers=FOM_WORKERS):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_pde_task, tasks))


def collect_pde_hearts(run, count, seed):
    """First `count` accepted hearts from a seeded candidate list (cf. p22)."""
    candidates = sample_population(int(count * CANDIDATE_FACTOR) + FOM_WORKERS,
                                   DAMPING_BOUNDS, COUPLING_BOUNDS, seed)
    accepted, attempted = [], []
    started = perf_counter()
    batch = 4 * FOM_WORKERS
    with ProcessPoolExecutor(max_workers=FOM_WORKERS) as pool:
        for offset in range(0, len(candidates), batch):
            tasks = [(c["alpha_v"], c["coupling"], run.diffusion, NODES)
                     for c in candidates[offset:offset + batch]]
            for record in pool.map(_pde_task, tasks):
                attempted.append({k: record[k] for k in ("alpha_v", "coupling", "status",
                                                         "invalid_cycles", "rhs_evaluations",
                                                         "runtime_seconds")})
                if record["status"] == "accepted" and len(accepted) < count:
                    accepted.append(record)
            run.say(f"    PDE: {len(accepted)}/{count} accepted, {len(attempted)} attempted, "
                    f"elapsed {perf_counter() - started:,.0f}s")
            if len(accepted) >= count:
                return accepted, attempted
    raise RuntimeError(f"Only {len(accepted)} of {count} PDE hearts accepted (seed {seed}).")


def dataset(run, kind, repetition=0):
    if kind == "evaluation":
        count, seed, name = run.config["evaluation_hearts"], RANDOM_SEED + 1_000_000, "evaluation_hearts.json"
    elif kind == "calibration":
        count, seed, name = run.config["calibration_hearts"], RANDOM_SEED + 2_000_000, "calibration_hearts.json"
    else:
        count, seed = max(run.config["training_sizes"]), RANDOM_SEED + repetition
        name = f"training_hearts_{repetition:02d}.json"
    path = run.root / name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["accepted"]
    run.say(f"PDE {kind} set {repetition or ''}: need {count} accepted hearts")
    accepted, attempted = collect_pde_hearts(run, count, seed)
    v05.save_json(path, {"sampling_seed": seed, "accepted": accepted, "attempted": attempted})
    rejected = sum(a["status"] != "accepted" for a in attempted)
    run.say(f"PDE {kind} set done ({rejected} of {len(attempted)} candidates rejected)")
    return accepted


# ============================================================================
# STAGE 0: VERIFICATION
# ============================================================================

def _situation(intervals):
    acceptable = decide(intervals, POLICY)["acceptable"]
    n = int(acceptable.sum())
    return "none" if n == 0 else ("all" if n == len(acceptable) else "restricted")


def _conduction_ms(record):
    if not record["intervals_ms"] or not record["near_end_intervals_ms"]:
        return float("nan")
    return float(np.mean(np.array(record["intervals_ms"]) - np.array(record["near_end_intervals_ms"])))


def _stiffness(alpha_v, coupling, diffusion, nodes):
    """Stiffness index S = period x largest |eigenvalue| along the last two atrial cycles."""
    _, solution, model = simulate_pde_heart(alpha_v, coupling, diffusion, nodes,
                                            end_time=300.0, dense_output=True)
    atrial = solution.t_events[0]
    period = float(np.mean(np.diff(atrial[-6:])))
    times = np.linspace(atrial[-3], atrial[-1], 120)
    largest = 0.0
    for t in times:
        J = model.jacobian(t, solution.sol(t)).toarray()
        largest = max(largest, float(np.max(np.abs(np.linalg.eigvals(J)))))
    return {"nodes": nodes, "period_units": period, "max_abs_eigenvalue": largest,
            "stiffness_index": period * largest}


def verification(run):
    path = run.root / "verification.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        run.diffusion = result["chosen_diffusion"]
        run.say(f"Verification already done; D = {run.diffusion}")
        return result
    result = {"checks": {}}
    lines = ["VERIFICATION OF THE PDE CODE AND MODEL", ""]

    # 0a Jacobian
    worst = max(check_jacobian(FiberModel(8.0, 0.25, d, m)) for d in (0.01, 1.0) for m in (1, 41))
    ok = worst < 1e-5
    result["checks"]["0a_jacobian"] = {"pass": ok, "max_relative_difference": worst}
    lines.append(f"0a Analytic Jacobian vs finite differences: max relative difference {worst:.1e}  "
                 f"[{'PASS' if ok else 'FAIL'}]")
    run.say(lines[-1])

    # 0b one-point PDE == ODE
    rows = []
    for alpha_v, coupling in ((10.0, 0.25), (20.0, 0.20)):
        ode = get_ode_heart(alpha_v, coupling, str(FOM_CACHE / "ode_check"))
        pde = get_pde_heart(alpha_v, coupling, 0.1, 1, str(FOM_CACHE))
        diff = (float(np.max(np.abs(np.array(ode["intervals_ms"]) - np.array(pde["intervals_ms"]))))
                if ode["intervals_ms"] and pde["intervals_ms"] else float("inf"))
        rows.append({"alpha_v": alpha_v, "coupling": coupling, "max_abs_difference_ms": diff,
                     "ode_runtime_s": ode["runtime_seconds"], "pde1_runtime_s": pde["runtime_seconds"]})
    ok = all(r["max_abs_difference_ms"] < EQUIVALENCE_TOLERANCE_MS for r in rows)
    result["checks"]["0b_same_model"] = {"pass": ok, "hearts": rows}
    lines.append("0b One-point PDE code reproduces the ODE: max |AV difference| = " +
                 ", ".join(f"{r['max_abs_difference_ms']:.1e} ms" for r in rows) +
                 f"  [{'PASS' if ok else 'FAIL'}]")
    run.say(lines[-1])

    # 0c choice of D
    pilot = sample_population(PILOT_HEARTS, DAMPING_BOUNDS, COUPLING_BOUNDS, RANDOM_SEED + 3_000_000)
    candidates = [run.forced_diffusion] if run.forced_diffusion else list(DIFFUSION_CANDIDATES)
    run.say(f"0c Pilot: {len(pilot)} hearts x {len(candidates)} values of D at {NODES} points")
    records = run_pde_batch([(h["alpha_v"], h["coupling"], d, NODES) for d in candidates for h in pilot])
    table = []
    lines += ["", "0c Choice of the diffusion coefficient D (pilot, rules fixed in advance)",
              "     D      one-to-one  restricted  median conduction  median mean AV  runtime/heart  passes"]
    for k, d in enumerate(candidates):
        recs = records[k * len(pilot):(k + 1) * len(pilot)]
        acc = [r for r in recs if r["status"] == "accepted"]
        f_acc = len(acc) / len(recs)
        f_restricted = (np.mean([_situation(r["intervals_ms"]) == "restricted" for r in acc]) if acc else 0.0)
        cond = [c for c in (_conduction_ms(r) for r in acc) if c == c]
        med_cond = float(np.median(cond)) if cond else float("nan")
        med_av = float(np.median([np.mean(r["intervals_ms"]) for r in acc])) if acc else float("nan")
        runtime = float(np.mean([r["runtime_seconds"] for r in recs]))
        passes = bool(f_acc >= PILOT_MIN_ONE_TO_ONE and f_restricted >= PILOT_MIN_RESTRICTED
                      and med_cond == med_cond and med_cond >= PILOT_MIN_CONDUCTION_MS)
        table.append({"diffusion": d, "one_to_one": f_acc, "restricted": float(f_restricted),
                      "median_conduction_ms": med_cond, "median_mean_av_ms": med_av,
                      "runtime_seconds": runtime, "passes": passes})
        lines.append(f"   {d:6g}   {100 * f_acc:9.0f}%  {100 * f_restricted:9.0f}%  {med_cond:14.1f} ms"
                     f"  {med_av:11.1f} ms  {runtime:10.1f} s   {'yes' if passes else 'no'}")
    passing = [t for t in table if t["passes"]]
    result["pilot"] = table
    if not passing:
        result["chosen_diffusion"] = None
        lines += ["", "NO value of D met all pilot criteria. The run stops here.",
                  "Please send this report back; the candidates or criteria need adjusting."]
        (run.root / "verification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        v05.save_json(run.root / "verification_failed.json", result)
        print("\n".join(lines))
        sys.exit(1)
    best = min(passing, key=lambda t: (abs(t["median_conduction_ms"] - TARGET_CONDUCTION_MS), -t["diffusion"]))
    run.diffusion = best["diffusion"]
    result["chosen_diffusion"] = run.diffusion
    lines.append(f"   Chosen: D = {run.diffusion:g} (median conduction time "
                 f"{best['median_conduction_ms']:.1f} ms, target {TARGET_CONDUCTION_MS:g} ms)")
    run.say(lines[-1])

    # 0d mesh convergence
    accepted_pilot = [h for h, r in zip(pilot, records[candidates.index(run.diffusion) * len(pilot):])
                      if r["status"] == "accepted"][:3]
    mesh_tasks = [(h["alpha_v"], h["coupling"], run.diffusion, m) for h in accepted_pilot for m in MESH_LEVELS]
    mesh_records = run_pde_batch(mesh_tasks)
    mesh_rows, mesh_ok = [], True
    coarse, mid, fine = MESH_LEVELS
    lines += ["", f"0d Mesh convergence of the AV intervals (reference: {fine} points; "
                  f"tolerance for the {mid}-point experiment grid: {MESH_TOLERANCE_MS:g} ms)"]
    for i, h in enumerate(accepted_pilot):
        seqs = {m: mesh_records[i * len(MESH_LEVELS) + j]["intervals_ms"] for j, m in enumerate(MESH_LEVELS)}
        if not all(seqs.values()):
            mesh_ok = False
            lines.append(f"   heart alpha_V={h['alpha_v']:.2f}, K={h['coupling']:.3f}: not accepted at every mesh  [FAIL]")
            continue
        ref = np.array(seqs[MESH_LEVELS[-1]])
        e21 = float(np.max(np.abs(np.array(seqs[MESH_LEVELS[0]]) - ref)))
        e41 = float(np.max(np.abs(np.array(seqs[MESH_LEVELS[1]]) - ref)))
        order = math.log(e21 / e41, 2) if e21 > 0 and e41 > 0 else float("nan")
        ok = e41 < MESH_TOLERANCE_MS and e41 < e21  # e21/e41: coarse/experiment grid
        mesh_ok &= ok
        mesh_rows.append({"alpha_v": h["alpha_v"], "coupling": h["coupling"], "levels": list(MESH_LEVELS),
                          "max_error_coarse_ms": e21, "max_error_experiment_grid_ms": e41,
                          "observed_ratio_log2": order})
        lines.append(f"   heart alpha_V={h['alpha_v']:.2f}, K={h['coupling']:.3f}: max |AV - AV_{fine}| "
                     f"= {e21:.3f} ms ({coarse} points), {e41:.3f} ms ({mid} points)  [{'PASS' if ok else 'FAIL'}]")
    result["checks"]["0d_mesh"] = {"pass": mesh_ok, "hearts": mesh_rows}
    run.say(f"0d Mesh convergence: {'PASS' if mesh_ok else 'FAIL'}")

    # 0e stiffness
    h = accepted_pilot[0] if accepted_pilot else pilot[0]
    stiff = [_stiffness(h["alpha_v"], h["coupling"], run.diffusion, m) for m in (1,) + MESH_LEVELS]
    result["stiffness"] = stiff
    lines += ["", f"0e Stiffness index S = period x max|eigenvalue| (alpha_V={h['alpha_v']:.2f}, K={h['coupling']:.3f})"]
    for s in stiff:
        label = "ODE (1 point)" if s["nodes"] == 1 else f"{s['nodes']} points"
        lines.append(f"   {label:14s} max|lambda| = {s['max_abs_eigenvalue']:10.1f}   S = {s['stiffness_index']:10.1f}")
    run.say("0e Stiffness index computed")

    result["all_checks_pass"] = all(c["pass"] for c in result["checks"].values())
    lines += ["", f"ALL CHECKS PASS: {'YES' if result['all_checks_pass'] else 'NO'}"]
    (run.root / "verification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    v05.save_json(path, result)
    print("\n".join(lines))
    return result


def forecast(run, verification_result):
    """SMALL mode: projected time of the FULL run from measured solve times."""
    row = [t for t in verification_result["pilot"] if t["diffusion"] == run.diffusion][0]
    per_heart = row["runtime_seconds"]
    full, small = MODES["full"], MODES["small"]
    needed = (full["evaluation_hearts"] + full["calibration_hearts"] +
              full["repetitions"] * max(full["training_sizes"]))
    reused = (small["evaluation_hearts"] + small["calibration_hearts"] +
              small["repetitions"] * max(small["training_sizes"]))
    hours = 1.1 * (needed - reused) * per_heart / FOM_WORKERS / 3600 + 0.3
    text = (f"0f FULL-run forecast: about {hours:.1f} h on {FOM_WORKERS} workers "
            f"({needed - reused} new PDE solves at {per_heart:.0f} s each, plus about 0.3 h of GP fitting "
            f"and analysis). To shorten it, reduce 'evaluation_hearts' or 'calibration_hearts' in MODES['full'].")
    with (run.root / "verification_report.txt").open("a", encoding="utf-8") as stream:
        stream.write("\n" + text + "\n")
    run.say(text)
    return hours


# ============================================================================
# STAGE 2: ONE REPETITION
# ============================================================================

def predict_with_std(model, hearts):
    x = np.array([[np.log(h["alpha_v"]), h["coupling"]] for h in hearts])
    xs = model["scaler"].transform(x)
    try:
        mean, std = model["gp"].predict(xs, return_std=True)
    except Exception:            # older scikit-learn without multi-output standard deviations
        mean, std = model["gp"].predict(xs), None
    return np.asarray(mean), (None if std is None else np.asarray(std))


def fit_gp(subset):
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = train_gp([[h["alpha_v"], h["coupling"]] for h in subset],
                         [h["intervals_ms"] for h in subset], optimizer_restarts=GP_OPTIMIZER_RESTARTS)
    kernel = model["gp"].kernel_
    lengths = [float(x) for x in np.atleast_1d(kernel.k2.length_scale)]
    values = [float(kernel.k1.constant_value)] + lengths
    return model, {"fit_seconds": round(perf_counter() - started, 3), "kernel": str(kernel),
                   "amplitude": values[0], "length_scale_log_alpha": lengths[0],
                   "length_scale_coupling": lengths[1],
                   "log_marginal_likelihood": float(model["gp"].log_marginal_likelihood_value_),
                   "warning_count": len(caught),
                   "hyperparameter_at_bound": int(any(v <= 1e-3 * 1.01 or v >= 1e3 / 1.01 for v in values)),
                   "hyperparameter_at_lower_bound": int(any(v <= 1e-3 * 1.01 for v in lengths))}


def run_repetition(run, repetition, evaluation, calibration):
    done = run.root / f"repetition_{repetition:02d}_complete.json"
    if done.exists():
        run.say(f"Repetition {repetition} already complete; skipping")
        return
    training = dataset(run, "training", repetition)
    keys = lambda hs: {(h["alpha_v"], h["coupling"]) for h in hs}
    if keys(training) & (keys(evaluation) | keys(calibration)) or keys(evaluation) & keys(calibration):
        raise RuntimeError("Training, calibration and evaluation hearts overlap")
    started = perf_counter()
    fom_av = np.array([h["intervals_ms"] for h in evaluation])
    delays = POLICY["delays_ms"]
    case_rows, robust_rows, curve_rows, fit_rows, saved = [], [], [], [], {}
    for size in run.config["training_sizes"]:
        model, info = fit_gp(training[:size])
        fit_rows.append({"repetition": repetition, "training_size": size, **info})
        gp_av, gp_sd = predict_with_std(model, evaluation)
        cal_av, cal_sd = predict_with_std(model, calibration)
        saved[f"size_{size}"] = gp_av.astype(np.float32)
        saved[f"calibration_size_{size}"] = cal_av.astype(np.float32)
        if gp_sd is not None:
            saved[f"std_size_{size}"] = np.asarray(gp_sd, np.float32)
            saved[f"calibration_std_size_{size}"] = np.asarray(cal_sd, np.float32)
        mae = float(np.mean(np.abs(gp_av - fom_av)))
        run.say(f"Rep {repetition}, size {size}: GP fitted in {info['fit_seconds']}s; mean MAE {mae:.3f} ms; "
                f"warnings {info['warning_count']}; lower-bound collapse {bool(info['hyperparameter_at_lower_bound'])}")
        fom_ok, gp_ok, fom_cost, gp_cost = [], [], [], []
        for index, (heart, f, g) in enumerate(zip(evaluation, fom_av, gp_av), 1):
            row, fd, gd = compare_case(f, g, POLICY)
            case_rows.append({"repetition": repetition, "training_size": size, "heart": index,
                              "alpha_v": heart["alpha_v"], "coupling": heart["coupling"], **row})
            fom_ok.append(fd["acceptable"]); gp_ok.append(gd["acceptable"])
            fom_cost.append(fd["costs"]); gp_cost.append(gd["costs"])
        fom_ok, gp_ok = np.array(fom_ok), np.array(gp_ok)
        robust = compare_robust(fom_ok, np.array(fom_cost), gp_ok, np.array(gp_cost), delays)
        i, j = robust["fom_choice_index"], robust["gp_choice_index"]
        low, high = ((0.0, 0.0) if i == j else paired_bootstrap_difference(
            fom_ok[:, i], fom_ok[:, j], BOOTSTRAP_REPLICATES, seed=repetition * 1000 + size))
        w_low, w_high = wilson_interval(int(fom_ok[:, i].sum()), len(evaluation))
        robust_rows.append({"repetition": repetition, "training_size": size, "hearts": len(evaluation),
                            **{k: v for k, v in robust.items() if not isinstance(v, np.ndarray)
                               and not k.endswith("_index")},
                            "fom_probability_ci_low": w_low, "fom_probability_ci_high": w_high,
                            "probability_regret_ci_low": low, "probability_regret_ci_high": high,
                            "regret_distinguishable_from_zero": int(low > 0)})
        for k, d in enumerate(delays):
            curve_rows.append({"repetition": repetition, "training_size": size, "delay_ms": d,
                               "fom_probability": float(robust["fom_probabilities"][k]),
                               "gp_probability": float(robust["gp_probabilities"][k])})
    v05.write_csv(run.root / f"cases_{repetition:02d}.csv.gz", case_rows)
    v05.write_csv(run.root / f"robust_{repetition:02d}.csv", robust_rows)
    v05.write_csv(run.root / f"robust_curves_{repetition:02d}.csv", curve_rows)
    v05.write_csv(run.root / f"gp_fits_{repetition:02d}.csv", fit_rows)
    np.savez_compressed(run.root / f"gp_predictions_{repetition:02d}.npz", **saved)
    v05.save_json(done, {"repetition": repetition, "seconds": perf_counter() - started,
                         "cases": len(case_rows)})
    run.say(f"Repetition {repetition} complete ({len(case_rows):,} case comparisons)")


# ============================================================================
# STAGE 3: SUMMARIES, DECISION ANALYSIS, REPORT, FIGURES
# ============================================================================

def pde_figures(run, evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = run.root / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for heart, color in zip(evaluation[:3], ("#2a78d6", "#eb6834", "#1baf7a")):
        if heart["near_end_intervals_ms"]:
            axes[0].plot(heart["near_end_intervals_ms"], color=color, lw=0.8, ls="--")
        axes[0].plot(heart["intervals_ms"], color=color, lw=1.0,
                     label=f"alpha_V={heart['alpha_v']:.1f}, K={heart['coupling']:.3f}")
    axes[0].set(xlabel="beat", ylabel="AV interval (ms)",
                title="far end (solid) and near end (dashed) of the fiber")
    axes[0].legend(fontsize=7)
    cond = [_conduction_ms(h) for h in evaluation]
    axes[1].hist([c for c in cond if c == c], bins=30, color="#2a78d6")
    axes[1].set(xlabel="mean conduction time across the fiber (ms)", ylabel="hearts",
                title="conduction time, evaluation hearts")
    fig.tight_layout(); fig.savefig(folder / "pde_av_and_conduction.png", dpi=160); plt.close(fig)


def summarize(run, evaluation, calibration):
    run.say("Summarizing results")
    reps = range(1, run.config["repetitions"] + 1)
    cases = [row for r in reps for row in v05.read_csv(run.root / f"cases_{r:02d}.csv.gz", v05.SUMMARY_COLUMNS)]
    robust = [row for r in reps for row in v05.read_csv(run.root / f"robust_{r:02d}.csv")]
    fits = [row for r in reps for row in v05.read_csv(run.root / f"gp_fits_{r:02d}.csv")]
    v05.write_csv(run.root / "gp_fits_all.csv", fits)
    v05.write_csv(run.root / "robust_all.csv", robust)
    fit_rows = v05.fit_level_summary(cases)
    v05.write_csv(run.root / "fit_summary.csv", fit_rows)
    v05.write_csv(run.root / "training_size_summary.csv", v05.size_summary(fit_rows, robust))
    accuracy_rows = v05.accuracy_conditioned(cases)
    v05.write_csv(run.root / "accuracy_conditioned_summary.csv", accuracy_rows)
    population_rows = v05.population_summary(evaluation, cases)
    cond = [c for c in (_conduction_ms(h) for h in evaluation) if c == c]
    population_rows.append({"quantity": "median conduction time across the fiber (ms)",
                            "value": float(np.median(cond)) if cond else float("nan")})
    v05.write_csv(run.root / "fom_population_summary.csv", population_rows)
    attempts = json.loads((run.root / "evaluation_hearts.json").read_text())["attempted"]
    text = v05.write_report(run, fit_rows, robust, accuracy_rows, population_rows, attempts)

    # Decision rules and certification (calibration hearts -> bound; evaluation hearts -> test).
    fom_eval = np.array([h["intervals_ms"] for h in evaluation])
    fom_cal = np.array([h["intervals_ms"] for h in calibration])
    fits_list, cal_pred = [], {}
    for r in reps:
        saved = np.load(run.root / f"gp_predictions_{r:02d}.npz")
        for size in run.config["training_sizes"]:
            fits_list.append((r, size, saved[f"size_{size}"].astype(float)))
            cal_pred[(r, size)] = saved[f"calibration_size_{size}"].astype(float)
    _, decision_text = run_analysis(run.root / "decision_analysis", fom_eval, fits_list, fom_cal,
                                    cal_pred, np.arange(len(fom_eval)), workers=FOM_WORKERS,
                                    say=run.say, label="(PDE)")
    verification_text = (run.root / "verification_report.txt").read_text(encoding="utf-8")
    header = (f"PAPER 1 - VERSION 06 (PDE: diffusive ventricular fiber, D = {run.diffusion:g}, "
              f"{NODES} points) - {run.mode.upper()} RUN REPORT")
    full_text = (header + "\n" + text.split("\n", 1)[1] + "\n" + verification_text + "\n" + decision_text)
    (run.root / "report.txt").write_text(full_text, encoding="utf-8")
    from p26_figures import make_figures
    make_figures(run.root, evaluation, POLICY["delays_ms"])
    from p37_decision_figures import make_decision_figures
    make_decision_figures(run.root / "decision_analysis", "PDE")
    pde_figures(run, evaluation)
    run.say("Summaries, report.txt and figures written")
    print("\n" + full_text)


def settings_record(run):
    return {"mode": run.mode, **run.config, "damping_bounds_log_uniform": DAMPING_BOUNDS,
            "coupling_bounds_uniform": COUPLING_BOUNDS, "random_seed": RANDOM_SEED,
            "candidate_factor": CANDIDATE_FACTOR, "policy": POLICY,
            "fom": simulation_signature(run.diffusion, NODES),
            "mesh_levels": MESH_LEVELS, "mesh_tolerance_ms": MESH_TOLERANCE_MS,
            "diffusion_candidates": DIFFUSION_CANDIDATES, "pilot_hearts": PILOT_HEARTS,
            "pilot_criteria": {"min_one_to_one": PILOT_MIN_ONE_TO_ONE,
                               "min_restricted": PILOT_MIN_RESTRICTED,
                               "min_conduction_ms": PILOT_MIN_CONDUCTION_MS,
                               "target_conduction_ms": TARGET_CONDUCTION_MS},
            "gp": "p09: C*RBF(ARD), normalize_y, alpha=1e-8, log(alpha_V) input",
            "gp_optimizer_restarts": GP_OPTIMIZER_RESTARTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="run the FULL experiment")
    parser.add_argument("--diffusion", type=float, default=None,
                        help="skip the choice of D and use this value (only if asked to)")
    parser.add_argument("--nodes", type=int, default=41,
                        help="fiber points of the experiment grid (default 41; must be 10k+1). "
                             "The mesh check then compares grids of (nodes+1)/2, nodes and 2*nodes-1 points, "
                             "and results go to a folder ending in _n<nodes>.")
    parser.add_argument("--mesh-tolerance", type=float, default=None,
                        help="mesh-check tolerance in ms (default 0.5); recorded in the settings")
    args = parser.parse_args()
    global NODES, MESH_LEVELS, MESH_TOLERANCE_MS
    if args.nodes < 21 or (args.nodes - 1) % 20 != 0:
        raise SystemExit("--nodes must be 21, 41, 61, 81, ... so that every mesh level puts a grid point "
                         "exactly at the end of the junction (s = 0.1).")
    NODES = args.nodes
    MESH_LEVELS = ((NODES + 1) // 2, NODES, 2 * NODES - 1)
    if args.mesh_tolerance is not None:
        MESH_TOLERANCE_MS = args.mesh_tolerance
    run = Run("full" if args.full else "small", args.diffusion)
    run.say(f"Paper 1 V06 (PDE) {run.mode.upper()} run started: {run.config['repetitions']} repetitions, "
            f"training sizes {run.config['training_sizes']}, {run.config['evaluation_hearts']} evaluation and "
            f"{run.config['calibration_hearts']} calibration hearts, {FOM_WORKERS} workers, "
            f"{NODES} fiber points, mesh levels {MESH_LEVELS}, mesh tolerance {MESH_TOLERANCE_MS:g} ms")
    v05.save_json(run.root / "software_versions.json", {
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__})
    result = verification(run)
    if not result.get("all_checks_pass", False):
        run.say("WARNING: at least one verification check FAILED (see verification_report.txt).")
        if run.mode == "full":
            raise SystemExit("Full run stopped because a verification check failed.")
    settings = json.loads(json.dumps(settings_record(run)))
    path = run.root / "settings.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != settings:
        raise RuntimeError(f"Settings differ from those already used in {run.root}. Use a new output folder.")
    v05.save_json(path, settings)
    if run.mode == "small":
        forecast(run, result)
    evaluation = dataset(run, "evaluation")
    calibration = dataset(run, "calibration")
    for repetition in range(1, run.config["repetitions"] + 1):
        run_repetition(run, repetition, evaluation, calibration)
    summarize(run, evaluation, calibration)
    run.say("Experiment complete")


if __name__ == "__main__":
    main()
