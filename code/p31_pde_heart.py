"""Version 06: simulate one PDE heart (diffusive ventricular fiber) and decide if it is usable.

Same conventions as the ODE heart (p20): same solver settings, same transient,
same 200 cycles, same strict one-to-one test, same caching scheme. The only
difference is where the ventricular beat is read:

  * AV interval (used for all decisions): atrial beat -> activation at the FAR
    end of the fiber (s = 1). It therefore includes the time the activation
    takes to cross the fiber.
  * The activation time at the NEAR end (s = 0) is also recorded, so that the
    conduction time across the fiber (far minus near) can be reported.

A heart is ACCEPTED only if every one of the first 200 atrial cycles after the
transient contains exactly one far-end activation.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from p04_av_intervals import collect_av_intervals
from p19_rate_variability import (RateWobble, WOBBLE_AMPLITUDE, WOBBLE_SEED,
                                  WOBBLE_COMPONENTS, WOBBLE_PERIOD_RANGE)
from p20_fom_heart import (INITIAL_STATE, DISCARD_BEFORE, BEATS_REQUIRED, END_TIME,
                           SOLVER, MILLISECONDS_PER_UNIT)
from p30_pde_model import FiberModel


def simulation_signature(diffusion, nodes):
    """Every setting that changes PDE output. Used in cache keys and settings.json."""
    return {
        "fom_version": "v06_pde", "diffusion": float(diffusion), "nodes": int(nodes),
        "fiber_length": 1.0, "boundary": "no-flux", "drive": "atrium -> near end (s=0)",
        "initial_state": INITIAL_STATE, "discard_before": DISCARD_BEFORE,
        "beats_required": BEATS_REQUIRED, "end_time": END_TIME, "solver": SOLVER,
        "jacobian": "analytic sparse",
        "wobble_amplitude": WOBBLE_AMPLITUDE, "wobble_seed": WOBBLE_SEED,
        "wobble_components": WOBBLE_COMPONENTS, "wobble_period_range": WOBBLE_PERIOD_RANGE,
    }


def _cache_path(cache_directory, alpha_v, coupling, diffusion, nodes):
    key = (float(alpha_v).hex() + ":" + float(coupling).hex() + ":" +
           json.dumps(simulation_signature(diffusion, nodes), sort_keys=True))
    identifier = hashlib.sha256(key.encode()).hexdigest()[:20]
    return Path(cache_directory) / f"pde_heart_{identifier}.json"


def _intervals(atrial, ventricular):
    collection = collect_av_intervals(atrial, ventricular, discard_before=DISCARD_BEFORE,
                                      target_count=BEATS_REQUIRED,
                                      milliseconds_per_unit=MILLISECONDS_PER_UNIT)
    return collection["cycle_records"][:BEATS_REQUIRED]


def simulate_pde_heart(alpha_v, coupling, diffusion, nodes, end_time=END_TIME,
                       dense_output=False):
    """Integrate one PDE heart and return a JSON-serializable record.

    With dense_output=True the SciPy solution object is returned as well
    (used only by the stiffness check, never cached).
    """
    started = perf_counter()
    model = FiberModel(alpha_v, coupling, diffusion, nodes, wobble=RateWobble())
    solution = solve_ivp(model.rhs, (0.0, end_time), model.initial_state(INITIAL_STATE[:2],
                                                                         INITIAL_STATE[2:]),
                         jac=model.jacobian, events=model.events(),
                         dense_output=dense_output, **SOLVER)
    atrial = [float(t) for t in solution.t_events[0]]
    near = [float(t) for t in solution.t_events[1]]
    far = [float(t) for t in solution.t_events[2]]
    cycles = _intervals(atrial, far)
    near_cycles = _intervals(atrial, near)
    invalid = sum(not c["valid"] for c in cycles)
    if not solution.success:
        status = "solver_failed"
    elif len(cycles) < BEATS_REQUIRED:
        status = "insufficient_cycles"
    elif invalid > 0:
        status = "lost_one_to_one"
    else:
        status = "accepted"
    near_ok = (len(near_cycles) >= BEATS_REQUIRED and all(c["valid"] for c in near_cycles))
    record = {
        "alpha_v": float(alpha_v), "coupling": float(coupling),
        "diffusion": float(diffusion), "nodes": int(nodes), "status": status,
        "solver_message": str(solution.message),
        "rhs_evaluations": int(solution.nfev), "jacobian_evaluations": int(solution.njev),
        "lu_decompositions": int(solution.nlu), "solver_steps": int(len(solution.t) - 1),
        "cycles_examined": len(cycles), "invalid_cycles": int(invalid),
        "intervals_ms": ([float(c["interval_ms"]) for c in cycles] if status == "accepted" else []),
        "near_end_intervals_ms": ([float(c["interval_ms"]) for c in near_cycles[:BEATS_REQUIRED]]
                                  if status == "accepted" and near_ok else []),
        "cycle_lengths_ms": [float((c["atrial_end"] - c["atrial_start"]) * MILLISECONDS_PER_UNIT)
                             for c in cycles],
        "runtime_seconds": round(perf_counter() - started, 3),
    }
    return (record, solution, model) if dense_output else record


def get_pde_heart(alpha_v, coupling, diffusion, nodes, cache_directory):
    """Return a cached record if one exists for these exact inputs and settings."""
    path = _cache_path(cache_directory, alpha_v, coupling, diffusion, nodes)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    record = simulate_pde_heart(alpha_v, coupling, diffusion, nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    temporary.replace(path)
    return record


if __name__ == "__main__":
    print("One PDE heart (alpha_V = 10, K = 0.25, D = 0.01, 41 points); about a minute ...")
    rec = simulate_pde_heart(10.0, 0.25, 0.01, 41)
    print(f"  status {rec['status']}, runtime {rec['runtime_seconds']} s, steps {rec['solver_steps']:,}")
    if rec["intervals_ms"]:
        av = np.array(rec["intervals_ms"]); near = np.array(rec["near_end_intervals_ms"] or [np.nan])
        print(f"  far-end AV {av.min():.1f}-{av.max():.1f} ms; near-end mean {np.nanmean(near):.1f} ms")
