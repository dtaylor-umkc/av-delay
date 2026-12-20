"""Version 06 add-on: sensitivity of the results to the initial and boundary conditions.

WHAT IS TESTED
--------------
Each perturbation changes one initial or boundary condition by 1% or 5% (both
signs where a sign makes sense); everything else is exactly as in the published
runs. For each perturbation and each selected patient the full model is
re-solved and compared with the published (unperturbed) solution.

PDE model (81 points, D = 0.3; settings read from the published PDE results):
  ic_scale       all four initial values (x_A, x_A', x(s,0), x'(s,0)) multiplied by 1 + eps,
                 eps = -5%, -1%, +1%, +5%
  ic_profile     a non-uniform initial fiber state, x(s,0) = -0.1 (1 + eps cos(pi s)),
                 x'(s,0) = 0.1 (1 + eps cos(pi s)), eps = 1%, 5%
                 (cos(pi s) has zero slope at both ends, so it respects the no-flux condition)
  bc_flux_far    the far-end condition dx/ds(1) = 0 replaced by dx/ds(1) = eps G
  bc_flux_near   the near-end condition -dx/ds(0) = 0 replaced by -dx/ds(0) = eps G
                 eps = -5%, -1%, +1%, +5%. G is the largest |dx/ds| of the
                 patient's own unperturbed solution (over three cycles after the
                 transient), so the imposed flux is 1% or 5% of the steepest
                 gradient the solution itself develops. A positive eps raises x
                 at that end (inward flux); a negative eps lowers it.
  junction       the length of the atrial input region, ell = 0.1 (1 + eps),
                 eps = -5%, -1%, +1%, +5% (total drive K unchanged)

ODE model (the published Version 05 settings):
  ic_scale       as above, eps = -5%, -1%, +1%, +5%
  (the ODE has no boundary conditions)

WHAT IS MEASURED (written to the output folder)
-----------------------------------------------
- for every patient and perturbation: whether one-to-one conduction is kept,
  the largest change of any of the 200 AV intervals, and the change of the mean;
- decisions: changes of D1 and D2 under all six rules, with the decision
  margin of each patient whose decision changed; D3 on the selected patients;
- the paper's main quantity re-computed against the perturbed full model: the
  saved GP predictions (all published GPs, no refitting) are compared with the
  perturbed full-model output, and the rate of consequential disagreement
  (overall and for predictions with MAE < 1 ms) is compared with the rate
  against the unperturbed output.

HOW TO RUN (from the code folder; nothing in the published results is changed)
------------------------------------------------------------------------------
    python p38_ic_bc_sensitivity.py --pde ../results/paper1_v06_pde_full_results_n81 \
                                    --ode ../results/paper1_v05_full_results            # SMALL
    python p38_ic_bc_sensitivity.py --pde ... --ode ... --full                          # FULL

SMALL: 8 PDE and 8 ODE patients (187 solves; about 12 minutes on 6 cores),
a check that everything works, with a forecast of the FULL run.
FULL: 80 PDE and 100 ODE patients (1,923 solves; about 2 hours on 6 cores).
The FULL run reuses every solve of the SMALL run (cache folder
ic_bc_sensitivity_cache/), and an interrupted run restarts where it stopped.
Results go to paper1_v06_ic_bc_sensitivity_small/ or ..._full/.
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from p03_av_events import atrial_upward_crossing, ventricular_upward_crossing
from p04_av_intervals import collect_av_intervals
from p14_pacing_policies import evaluate_robust
from p19_rate_variability import RateVaryingParameters, RateWobble, rate_varying_derivatives
from p20_fom_heart import (INITIAL_STATE, DISCARD_BEFORE, BEATS_REQUIRED, END_TIME, SOLVER,
                           MILLISECONDS_PER_UNIT)
from p23_case_analysis import compare_case
from p30_pde_model import FiberModel
from p32_decision_rules import RULES, BASELINE, decide, decision_margins

WORKERS = 6
SEED = 70700                        # selection of patients (independent of all earlier seeds)
EPSILONS = (0.01, 0.05)
GRADIENT_WINDOW = 21.0              # time units sampled after the transient (about three cycles)
GRADIENT_SAMPLE = 0.01              # sampling interval for the gradient scale G (1 ms)
CACHE = Path("ic_bc_sensitivity_cache")
MODES = {
    "small": {"pde_hearts": 8, "ode_hearts": 8, "output": "paper1_v06_ic_bc_sensitivity_small"},
    "full": {"pde_hearts": 80, "ode_hearts": 100, "output": "paper1_v06_ic_bc_sensitivity_full"},
}


# =============================================================================
# Perturbations
# =============================================================================
def _signed(eps_values):
    for e in eps_values:
        for sign in (-1, 1):
            yield sign * e


def pde_perturbations():
    out = [{"name": "baseline", "kind": "baseline", "eps": 0.0}]
    for e in sorted(_signed(EPSILONS)):
        out.append({"name": f"ic_scale_{100 * e:+.0f}pct", "kind": "ic_scale", "eps": e})
    for e in EPSILONS:
        out.append({"name": f"ic_profile_{100 * e:+.0f}pct", "kind": "ic_profile", "eps": e})
    for end in ("far", "near"):
        for e in sorted(_signed(EPSILONS)):
            out.append({"name": f"bc_flux_{end}_{100 * e:+.0f}pct", "kind": f"bc_flux_{end}", "eps": e})
    for e in sorted(_signed(EPSILONS)):
        out.append({"name": f"junction_{100 * e:+.0f}pct", "kind": "junction", "eps": e})
    return out


def ode_perturbations():
    return [{"name": f"ic_scale_{100 * e:+.0f}pct", "kind": "ic_scale", "eps": e}
            for e in sorted(_signed(EPSILONS))]


FAMILY = {"ic_scale": "initial values scaled", "ic_profile": "non-uniform initial fiber state",
          "bc_flux_far": "flux at the far end (s = 1)", "bc_flux_near": "flux at the near end (s = 0)",
          "junction": "length of the atrial input region", "baseline": "unperturbed (re-solved)"}


# =============================================================================
# Models with perturbed conditions
# =============================================================================
class PerturbedFiber(FiberModel):
    """FiberModel with optional constant end fluxes (outward normal derivatives).

    With mirror ghost points, dx/dn = q at an end adds 2 D q / h to that end's
    second difference. The added terms are constant, so the Jacobian is unchanged.
    """

    def __init__(self, *args, flux_near=0.0, flux_far=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        h = 1.0 / (self.nodes - 1)
        self.end_terms = (2.0 * self.diffusion * flux_near / h, 2.0 * self.diffusion * flux_far / h)

    def laplacian(self, x):
        lap = super().laplacian(x)
        lap[0] += self.end_terms[0]
        lap[-1] += self.end_terms[1]
        return lap


def _status(solution, cycles):
    invalid = sum(not c["valid"] for c in cycles)
    if not solution.success:
        return "solver_failed"
    if len(cycles) < BEATS_REQUIRED:
        return "insufficient_cycles"
    if invalid > 0:
        return "lost_one_to_one"
    return "accepted"


def _cycles(atrial, ventricular):
    collection = collect_av_intervals(atrial, ventricular, discard_before=DISCARD_BEFORE,
                                      target_count=BEATS_REQUIRED,
                                      milliseconds_per_unit=MILLISECONDS_PER_UNIT)
    return collection["cycle_records"][:BEATS_REQUIRED]


def solve_pde(alpha_v, coupling, diffusion, nodes, perturbation, gradient_scale=None):
    """One PDE solve with the given perturbation. Returns a JSON-serializable record."""
    started = perf_counter()
    kind, eps = perturbation["kind"], perturbation["eps"]
    junction = 0.1 * (1.0 + eps) if kind == "junction" else 0.1
    flux_near = flux_far = 0.0
    if kind in ("bc_flux_far", "bc_flux_near"):
        if gradient_scale is None:
            raise ValueError("a flux perturbation needs the gradient scale G")
        if kind == "bc_flux_far":
            flux_far = eps * gradient_scale
        else:
            flux_near = eps * gradient_scale
    model = PerturbedFiber(alpha_v, coupling, diffusion, nodes, wobble=RateWobble(),
                           junction=junction, flux_near=flux_near, flux_far=flux_far)

    xa0, ya0, xv0, yv0 = INITIAL_STATE
    if kind == "ic_scale":
        f = 1.0 + eps
        state = model.initial_state((f * xa0, f * ya0), (f * xv0, f * yv0))
    else:
        state = model.initial_state((xa0, ya0), (xv0, yv0))
        if kind == "ic_profile":
            s = np.linspace(0.0, 1.0, nodes)
            shape = 1.0 + eps * np.cos(np.pi * s)
            x0, v0 = xv0 * shape, yv0 * shape
            state[model.ix] = x0
            state[model.iw] = v0 / model.alpha_v + model.F(x0)

    t_eval = None
    if kind == "baseline":   # sample the fiber to measure the gradient scale G
        t_eval = np.arange(DISCARD_BEFORE, DISCARD_BEFORE + GRADIENT_WINDOW, GRADIENT_SAMPLE)
    solution = solve_ivp(model.rhs, (0.0, END_TIME), state, jac=model.jacobian,
                         events=model.events(), t_eval=t_eval, **SOLVER)
    cycles = _cycles([float(t) for t in solution.t_events[0]], [float(t) for t in solution.t_events[2]])
    status = _status(solution, cycles)
    record = {"model": "PDE", "alpha_v": float(alpha_v), "coupling": float(coupling),
              "perturbation": perturbation["name"], "status": status,
              "intervals_ms": [float(c["interval_ms"]) for c in cycles] if status == "accepted" else [],
              "flux_near": flux_near, "flux_far": flux_far, "junction": junction,
              "runtime_seconds": round(perf_counter() - started, 3)}
    if kind == "baseline" and solution.success:
        x = solution.y[model.ix, :]
        h = 1.0 / (nodes - 1)
        record["gradient_scale"] = float(np.max(np.abs(np.diff(x, axis=0))) / h)
    return record


def solve_ode(alpha_v, coupling, perturbation):
    started = perf_counter()
    f = 1.0 + perturbation["eps"] if perturbation["kind"] == "ic_scale" else 1.0
    parameters = RateVaryingParameters(alpha_v=float(alpha_v), coupling=float(coupling), wobble=RateWobble())
    solution = solve_ivp(rate_varying_derivatives, (0.0, END_TIME), [f * v for v in INITIAL_STATE],
                         args=(parameters,), events=[atrial_upward_crossing, ventricular_upward_crossing],
                         **SOLVER)
    cycles = _cycles([float(t) for t in solution.t_events[0]], [float(t) for t in solution.t_events[1]])
    status = _status(solution, cycles)
    return {"model": "ODE", "alpha_v": float(alpha_v), "coupling": float(coupling),
            "perturbation": perturbation["name"], "status": status,
            "intervals_ms": [float(c["interval_ms"]) for c in cycles] if status == "accepted" else [],
            "runtime_seconds": round(perf_counter() - started, 3)}


# =============================================================================
# Running with a cache
# =============================================================================
def _cache_file(model, heart, name):
    return CACHE / f"{model}_heart{heart:04d}_{name}.json"


def _task(args):
    model, heart, record_in, perturbation, settings = args
    path = _cache_file(model, heart, perturbation["name"])
    if path.exists():
        return json.loads(path.read_text())
    if model == "PDE":
        rec = solve_pde(record_in["alpha_v"], record_in["coupling"], settings["diffusion"],
                        settings["nodes"], perturbation, settings.get("gradient_scale"))
    else:
        rec = solve_ode(record_in["alpha_v"], record_in["coupling"], perturbation)
    rec["heart"] = heart
    path.write_text(json.dumps(rec))
    return rec


def run_tasks(tasks, say):
    out = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, rec in enumerate(pool.map(_task, tasks), 1):
            out.append(rec)
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                say(f"    {i}/{len(tasks)} solves done ({(perf_counter() - started) / 60:.1f} min)")
    return out


# =============================================================================
# Analysis
# =============================================================================
def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def analyse(model, hearts, base, runs, perturbations, predictions):
    """hearts: list of evaluation indices; base: {heart: intervals}; runs: {(heart, name): record};
    predictions: list of (label, matrix[evaluation heart, 200]) of saved GP predictions."""
    rows, heart_rows, gp_rows, changes = [], [], [], []
    margins = {h: {r: decision_margins(base[h], rule)["d2_margin_ms"] for r, rule in RULES.items()} for h in hearts}

    def rescore(reference):
        k_all = n_all = k_acc = n_acc = 0
        cats = []
        for label, matrix in predictions:
            for h in hearts:
                if h not in reference:
                    continue
                row, _, _ = compare_case(reference[h], matrix[h], BASELINE)
                n_all += 1
                k_all += row["consequential"]
                if row["mae_ms"] < 1.0:
                    n_acc += 1
                    k_acc += row["consequential"]
                cats.append((label, h, row["category"]))
        return k_all, n_all, k_acc, n_acc, cats

    base_score = rescore(base)
    base_cats = {(l, h): c for l, h, c in base_score[4]}
    base_robust = evaluate_robust([decide(base[h], BASELINE)["acceptable"] for h in hearts],
                                  [decide(base[h], BASELINE)["costs"] for h in hearts], BASELINE["delays_ms"])

    for p in perturbations:
        name = p["name"]
        accepted = {h: runs[(h, name)]["intervals_ms"] for h in hearts
                    if runs[(h, name)]["status"] == "accepted"}
        lost = [h for h in hearts if h not in accepted]
        max_change, mean_change = [], []
        d1 = {r: 0 for r in RULES}
        d2 = {r: 0 for r in RULES}
        for h in hearts:
            if h not in accepted:
                heart_rows.append({"model": model, "perturbation": name, "heart": h, "status": runs[(h, name)]["status"]})
                continue
            delta = np.asarray(accepted[h]) - np.asarray(base[h])
            max_change.append(float(np.max(np.abs(delta))))
            mean_change.append(float(np.mean(delta)))
            hr = {"model": model, "perturbation": name, "heart": h, "status": "accepted",
                  "max_abs_change_ms": max_change[-1], "mean_change_ms": mean_change[-1]}
            for r, rule in RULES.items():
                a, b = decide(base[h], rule), decide(accepted[h], rule)
                c1 = not np.array_equal(a["acceptable"], b["acceptable"])
                c2 = not _same(a["selected_delay_ms"], b["selected_delay_ms"])
                d1[r] += int(c1)
                d2[r] += int(c2)
                hr[f"d2_changed_{r}"] = int(c2)
                if c2:
                    changes.append({"model": model, "perturbation": name, "heart": h, "rule": r,
                                    "baseline_delay_ms": a["selected_delay_ms"],
                                    "perturbed_delay_ms": b["selected_delay_ms"],
                                    "baseline_margin_ms": margins[h][r],
                                    "max_abs_change_ms": max_change[-1]})
            heart_rows.append(hr)
        both = [h for h in hearts if h in accepted]
        robust = evaluate_robust([decide(accepted[h], BASELINE)["acceptable"] for h in both],
                                 [decide(accepted[h], BASELINE)["costs"] for h in both], BASELINE["delays_ms"])
        score = rescore(accepted)
        changed_cats = sum(1 for l, h, c in score[4] if base_cats.get((l, h)) != c)
        mc = np.array(max_change) if max_change else np.array([np.nan])
        rows.append({
            "model": model, "perturbation": name, "family": FAMILY[p["kind"]], "eps_pct": 100 * p["eps"],
            "patients": len(hearts), "lost_one_to_one": len(lost),
            "max_change_median_ms": float(np.nanmedian(mc)), "max_change_p95_ms": float(np.nanpercentile(mc, 95)),
            "max_change_max_ms": float(np.nanmax(mc)),
            "mean_change_median_ms": float(np.median(mean_change)) if mean_change else float("nan"),
            **{f"d1_changes_{r}": d1[r] for r in RULES}, **{f"d2_changes_{r}": d2[r] for r in RULES},
            "d3_delay_ms": robust["selected_delay_ms"], "d3_probability": robust["selected_probability"],
            "d3_delay_baseline_ms": base_robust["selected_delay_ms"],
            "d3_probability_baseline": base_robust["selected_probability"],
            "gp_consequential": score[0], "gp_comparisons": score[1],
            "gp_consequential_accurate": score[2], "gp_accurate": score[3],
            "gp_consequential_baseline": base_score[0], "gp_comparisons_baseline": base_score[1],
            "gp_consequential_accurate_baseline": base_score[2], "gp_accurate_baseline": base_score[3],
            "gp_category_changes": changed_cats,
        })
    return rows, heart_rows, changes


def _csv(path, rows):
    import csv
    if not rows:
        path.write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _load_predictions(folder, n_hearts):
    out = []
    for path in sorted(Path(folder).glob("gp_predictions_*.npz")):
        data = np.load(path)
        rep = path.stem.split("_")[-1]
        for key in data.files:
            if key.startswith("size_"):
                matrix = data[key]
                assert matrix.shape[0] == n_hearts, (path, key, matrix.shape)
                out.append((f"rep{rep}_{key}", matrix))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pde", required=True, help="published PDE results folder (81 points)")
    parser.add_argument("--ode", required=True, help="published ODE results folder (Version 05 full run)")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    mode = MODES["full" if args.full else "small"]
    out = Path(mode["output"])
    out.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    log = open(out / "progress.log", "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    started = perf_counter()
    pde_settings = json.load(open(Path(args.pde) / "settings.json"))["fom"]
    if pde_settings.get("nodes") != 81:
        say(f"WARNING: the PDE folder uses {pde_settings.get('nodes')} grid points, not 81")
    pde_eval = json.load(open(Path(args.pde) / "evaluation_hearts.json"))["accepted"]
    ode_eval = json.load(open(Path(args.ode) / "evaluation_hearts.json"))["accepted"]
    rng = np.random.default_rng(SEED)
    pde_order = [int(i) for i in rng.permutation(len(pde_eval))]
    ode_order = [int(i) for i in rng.permutation(len(ode_eval))]
    pde_hearts = pde_order[:mode["pde_hearts"]]       # the SMALL patients are the first of the FULL ones
    ode_hearts = ode_order[:mode["ode_hearts"]]
    say(f"IC/BC sensitivity ({'FULL' if args.full else 'SMALL'}): {len(pde_hearts)} PDE and "
        f"{len(ode_hearts)} ODE patients, {WORKERS} workers")

    # --- PDE: re-solve the baseline (gives the gradient scale G and a reproduction check)
    common = {"diffusion": pde_settings["diffusion"], "nodes": pde_settings["nodes"]}
    pert = pde_perturbations()
    say("  PDE baseline re-solves")
    base_runs = run_tasks([("PDE", h, pde_eval[h], pert[0], common) for h in pde_hearts], say)
    gradient = {r["heart"]: r.get("gradient_scale") for r in base_runs}
    tasks = [("PDE", h, pde_eval[h], p, {**common, "gradient_scale": gradient[h]})
             for h in pde_hearts for p in pert[1:]]
    say(f"  PDE perturbed solves: {len(tasks)}")
    t0 = perf_counter()
    pde_runs_list = base_runs + run_tasks(tasks, say)
    pde_minutes = (perf_counter() - t0) / 60
    say("  ODE perturbed solves (and 3 baseline re-solves as a reproduction check)")
    ode_pert = ode_perturbations()
    ode_check = ode_hearts[:3]
    ode_runs_list = run_tasks([("ODE", h, ode_eval[h], pert[0], {}) for h in ode_check] +
                              [("ODE", h, ode_eval[h], p, {}) for h in ode_hearts for p in ode_pert], say)

    # --- reproduction check of the baseline
    pde_runs = {(r["heart"], r["perturbation"]): r for r in pde_runs_list}
    ode_runs = {(r["heart"], r["perturbation"]): r for r in ode_runs_list}
    reproduction = [float(np.max(np.abs(np.subtract(pde_runs[(h, "baseline")]["intervals_ms"],
                                                     pde_eval[h]["intervals_ms"]))))
                    for h in pde_hearts if pde_runs[(h, "baseline")]["status"] == "accepted"]
    say(f"  PDE baseline reproduction: largest difference from the published intervals "
        f"{max(reproduction):.2e} ms over {len(reproduction)} patients")
    ode_reproduction = [float(np.max(np.abs(np.subtract(ode_runs[(h, "baseline")]["intervals_ms"],
                                                         ode_eval[h]["intervals_ms"]))))
                        for h in ode_check if ode_runs[(h, "baseline")]["status"] == "accepted"]
    say(f"  ODE baseline reproduction: largest difference {max(ode_reproduction):.2e} ms "
        f"over {len(ode_reproduction)} patients")

    # --- analysis (reference = the published intervals)
    say("  analysis")
    pde_base = {h: pde_eval[h]["intervals_ms"] for h in pde_hearts}
    ode_base = {h: ode_eval[h]["intervals_ms"] for h in ode_hearts}
    rows_p, hearts_p, changes_p = analyse("PDE", pde_hearts, pde_base, pde_runs, pert,
                                          _load_predictions(args.pde, len(pde_eval)))
    rows_o, hearts_o, changes_o = analyse("ODE", ode_hearts, ode_base, ode_runs, ode_pert,
                                          _load_predictions(args.ode, len(ode_eval)))
    rows, heart_rows, changes = rows_p + rows_o, hearts_p + hearts_o, changes_p + changes_o
    _csv(out / "sensitivity_summary.csv", rows)
    _csv(out / "sensitivity_by_patient.csv", heart_rows)
    _csv(out / "decision_changes.csv", changes)
    json.dump({"pde_hearts": pde_hearts, "ode_hearts": ode_hearts, "seed": SEED, "epsilons": EPSILONS,
               "gradient_scale": {str(k): v for k, v in gradient.items()},
               "pde_settings": pde_settings, "pde_reproduction_max_ms": max(reproduction),
               "ode_reproduction_max_ms": max(ode_reproduction),
               "perturbations_pde": pert, "perturbations_ode": ode_pert,
               "gradient_window": GRADIENT_WINDOW, "gradient_sample": GRADIENT_SAMPLE},
              open(out / "settings.json", "w"), indent=1)

    # --- plain-language report
    lines = [f"IC/BC sensitivity, {'FULL' if args.full else 'SMALL'} run", "=" * 60, "",
             f"PDE: {len(pde_hearts)} patients (81 points, D = {pde_settings['diffusion']}); "
             f"ODE: {len(ode_hearts)} patients. Reference: the published intervals.",
             f"Baseline re-solved: largest difference from the published intervals {max(reproduction):.2e} ms (PDE), "
             f"{max(ode_reproduction):.2e} ms (ODE, 3 patients).",
             f"Gradient scale G (largest |dx/ds|): median {np.median(list(gradient.values())):.2f}, "
             f"range {min(gradient.values()):.2f}-{max(gradient.values()):.2f}.", "",
             "Per perturbation: patients losing one-to-one conduction; largest AV change per patient",
             "(median / 95th percentile / maximum, ms); D2 changes (baseline rule; all rules: max over rules);",
             "D1 changes (baseline rule); D3 on these patients; GP consequential rate vs perturbed FOM",
             "(all comparisons, and MAE < 1 ms) against the rate vs the unperturbed (published) FOM.", ""]
    for r in rows:
        all_rules = max(r[f"d2_changes_{k}"] for k in RULES)
        lines.append(
            f"{r['model']} {r['perturbation']:<22} lost {r['lost_one_to_one']:>2}  dAV "
            f"{r['max_change_median_ms']:.4f}/{r['max_change_p95_ms']:.4f}/{r['max_change_max_ms']:.4f}  "
            f"D2 {r['d2_changes_baseline']:>2} (all rules {all_rules:>2})  D1 {r['d1_changes_baseline']:>2}  "
            f"D3 {r['d3_delay_ms']:.0f} ms p={r['d3_probability']:.3f} (unperturbed {r['d3_delay_baseline_ms']:.0f}, "
            f"{r['d3_probability_baseline']:.3f})  GP conseq. {100 * r['gp_consequential'] / max(1, r['gp_comparisons']):.2f}% "
            f"(unperturbed {100 * r['gp_consequential_baseline'] / max(1, r['gp_comparisons_baseline']):.2f}%), "
            f"MAE<1: {100 * r['gp_consequential_accurate'] / max(1, r['gp_accurate']):.2f}% "
            f"(unperturbed {100 * r['gp_consequential_accurate_baseline'] / max(1, r['gp_accurate_baseline']):.2f}%)")
    if changes:
        lines += ["", "Decision changes (D2) and the decision margin of the published output:"]
        for c in changes:
            lines.append(f"  {c['model']} {c['perturbation']:<22} heart {c['heart']:>4} {c['rule']:<22} "
                         f"{c['baseline_delay_ms']} -> {c['perturbed_delay_ms']} ms, margin {c['baseline_margin_ms']:.3f} ms, "
                         f"largest AV change {c['max_abs_change_ms']:.3f} ms")
    else:
        lines += ["", "No D2 decision changed under any perturbation and rule."]
    total = (perf_counter() - started) / 3600
    lines += ["", f"Elapsed: {total:.2f} h"]
    if not args.full:
        per_solve = pde_minutes * 60 * WORKERS / max(1, len(tasks))
        full_solves = MODES["full"]["pde_hearts"] * len(pert) + MODES["full"]["ode_hearts"] * len(ode_pert) + 3
        done = len(pde_runs_list) + len(ode_runs_list)
        hours = 1.1 * (full_solves - done) * per_solve / WORKERS / 3600 + 0.1
        lines.append(f"FULL-run forecast: about {hours:.1f} h on {WORKERS} workers "
                     f"({full_solves - done} new solves at about {per_solve:.0f} s each)")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    say("\n".join(lines))


if __name__ == "__main__":
    main()
