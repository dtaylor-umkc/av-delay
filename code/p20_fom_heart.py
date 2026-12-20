"""Simulate one Version 05 synthetic heart and decide whether it is usable.

One heart = one (alpha_V, K) pair. The FOM is integrated once over a fixed
window with the V04 solver settings (BDF, rtol 1e-8, atol 1e-10, max step
0.04) and the V04 event definitions (p03) and interval definition (p04).

Changes from V04 (notebook Entry 33):
  * the atrial rate varies (p19);
  * a heart is ACCEPTED only if every one of the first 200 atrial cycles
    after the transient contains exactly one ventricular event (strict 1:1
    conduction). V04 instead skipped invalid cycles and kept integrating,
    which admitted hearts whose "AV intervals" were not conduction delays.

Results are cached per heart so an interrupted run can restart.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from scipy.integrate import solve_ivp

from p03_av_events import atrial_upward_crossing, ventricular_upward_crossing
from p04_av_intervals import collect_av_intervals
from p19_rate_variability import (RateVaryingParameters, RateWobble,
                                  rate_varying_derivatives, WOBBLE_AMPLITUDE,
                                  WOBBLE_SEED, WOBBLE_COMPONENTS, WOBBLE_PERIOD_RANGE)


INITIAL_STATE = (0.1, 0.1, -0.1, 0.1)      # unchanged from V04
DISCARD_BEFORE = 80.0                      # unchanged from V04 (8 s transient)
BEATS_REQUIRED = 200                       # unchanged from V04
END_TIME = 1700.0                          # 200 cycles need about 1,500 units; margin added
SOLVER = dict(method="BDF", rtol=1e-8, atol=1e-10, max_step=0.04)   # unchanged from V04
MILLISECONDS_PER_UNIT = 100.0              # unchanged from V04


def simulation_signature():
    """Every setting that changes FOM output. Used in cache keys and settings.json."""
    return {
        "fom_version": "v05",
        "initial_state": INITIAL_STATE, "discard_before": DISCARD_BEFORE,
        "beats_required": BEATS_REQUIRED, "end_time": END_TIME, "solver": SOLVER,
        "wobble_amplitude": WOBBLE_AMPLITUDE, "wobble_seed": WOBBLE_SEED,
        "wobble_components": WOBBLE_COMPONENTS, "wobble_period_range": WOBBLE_PERIOD_RANGE,
    }


def _cache_path(cache_directory, alpha_v, coupling):
    key = (float(alpha_v).hex() + ":" + float(coupling).hex() + ":" +
           json.dumps(simulation_signature(), sort_keys=True))
    identifier = hashlib.sha256(key.encode()).hexdigest()[:20]
    return Path(cache_directory) / f"heart_{identifier}.json"


def simulate_heart(alpha_v, coupling):
    """Integrate one heart and return a JSON-serializable record."""
    started = perf_counter()
    parameters = RateVaryingParameters(alpha_v=float(alpha_v), coupling=float(coupling),
                                       wobble=RateWobble())
    solution = solve_ivp(rate_varying_derivatives, (0.0, END_TIME), list(INITIAL_STATE),
                         args=(parameters,),
                         events=[atrial_upward_crossing, ventricular_upward_crossing],
                         **SOLVER)
    atrial = [float(t) for t in solution.t_events[0]]
    ventricular = [float(t) for t in solution.t_events[1]]
    collection = collect_av_intervals(atrial, ventricular,
                                      discard_before=DISCARD_BEFORE,
                                      target_count=BEATS_REQUIRED,
                                      milliseconds_per_unit=MILLISECONDS_PER_UNIT)
    cycles = collection["cycle_records"][:BEATS_REQUIRED]
    invalid = sum(not c["valid"] for c in cycles)

    if not solution.success:
        status = "solver_failed"
    elif len(cycles) < BEATS_REQUIRED:
        status = "insufficient_cycles"
    elif invalid > 0:
        status = "lost_one_to_one"
    else:
        status = "accepted"

    return {
        "alpha_v": float(alpha_v), "coupling": float(coupling), "status": status,
        "solver_message": str(solution.message),
        "rhs_evaluations": int(solution.nfev), "jacobian_evaluations": int(solution.njev),
        "lu_decompositions": int(solution.nlu), "solver_steps": int(len(solution.t) - 1),
        "cycles_examined": len(cycles), "invalid_cycles": int(invalid),
        "intervals_ms": ([float(c["interval_ms"]) for c in cycles]
                         if status == "accepted" else []),
        "cycle_lengths_ms": [float((c["atrial_end"] - c["atrial_start"]) * MILLISECONDS_PER_UNIT)
                             for c in cycles],
        "runtime_seconds": round(perf_counter() - started, 3),
    }


def get_heart(alpha_v, coupling, cache_directory):
    """Return a cached record if one exists for these exact inputs and settings."""
    path = _cache_path(cache_directory, alpha_v, coupling)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    record = simulate_heart(alpha_v, coupling)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    temporary.replace(path)
    return record


if __name__ == "__main__":
    print("Simulating one example heart (alpha_V = 10, K = 0.25); about 30 s ...")
    record = simulate_heart(10.0, 0.25)
    print(f"  status: {record['status']}; invalid cycles: {record['invalid_cycles']}")
    if record["intervals_ms"]:
        av = record["intervals_ms"]
        print(f"  AV interval range: {min(av):.1f}-{max(av):.1f} ms")
    print(f"  RHS evaluations: {record['rhs_evaluations']:,}; runtime {record['runtime_seconds']} s")
