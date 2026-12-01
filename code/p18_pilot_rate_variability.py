"""ONE-TIME PILOT for Version 05: atrial-rate variability and the solver period check.

Place this file in the paper1_v04 folder (it imports the unchanged V04 modules
p01_av_model, p04_av_intervals and p14_pacing_policies) and run:

    python p18_pilot_rate_variability.py

Everything is written to ./pilot_results/. Expected run time on 6 cores:
roughly 10-20 minutes (96 heart simulations plus 9 period checks). Nothing in the V04 code or caches is modified.

PART A - Atrial-rate variability ("wobble")
    The atrium's tempo is multiplied by a smooth, seeded factor
        rate(t) = 1 + amplitude * S(t),
    where S(t) is a fixed sum of slow sinusoids with root-mean-square 1.
    This is an exact time-warp of the atrial oscillator: its waveform is
    unchanged, only its speed varies. The SAME pattern is used for every
    synthetic heart, so the GP target remains a deterministic function of
    (alpha_V, K). Because coupling is one-way (atrium -> ventricle), every
    heart sees identical atrial beat times, so "beat k" means the same atrial
    beat in every heart.

    Four amplitudes are tested on 6 damping levels x 4 coupling values.
    The decision rule for Version 05 is fixed IN ADVANCE (see CRITERIA):
    use the smallest amplitude that passes all four FOM-only criteria.
    GP results play no part in this choice.

PART B - Uncoupled ventricular period check (Decision 5)
    With K = 0, the ventricle is an autonomous oscillator. Its period is
    measured with the production solver settings (BDF, rtol 1e-8, atol 1e-10,
    max_step 0.04) and with a tight-tolerance Radau reference. Agreement shows
    the production solver integrates the limit cycle correctly at every
    damping level. The classical large-mu formula (3 - 2 ln 2) * mu, with
    mu = 0.04 * alpha_V, is listed only as context: it is an asymptotic
    approximation for the classical equation, not for this modified one.
"""

import csv
import gzip
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, strftime

import numpy as np
from scipy.integrate import solve_ivp

from p01_av_model import ModelParameters, fom_derivatives
from p04_av_intervals import collect_av_intervals
from p14_pacing_policies import evaluate_nominal


# ------------------------------------------------------------
# SETTINGS (all pilot choices are declared here, in one place)
# ------------------------------------------------------------

OUTPUT_DIRECTORY = Path("pilot_results")
WORKERS = 6

DAMPING_LEVELS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
COUPLING_VALUES = (0.18, 0.2267, 0.2733, 0.32)       # evenly spaced over [0.18, 0.32]
AMPLITUDES = (0.005, 0.01, 0.02, 0.04)               # RMS fractional change in atrial rate

WOBBLE_SEED = 20261120
WOBBLE_COMPONENTS = 5
WOBBLE_PERIOD_RANGE = (20.0, 150.0)                  # time units = 2 s to 15 s

INITIAL_STATE = (0.1, 0.1, -0.1, 0.1)                # same as V04
DISCARD_BEFORE = 80.0                                # same as V04
BEATS_REQUIRED = 200                                 # same as V04
END_TIME = 2000.0                                    # enough for 200 beats at the slowest rate
SOLVER = dict(method="BDF", rtol=1e-8, atol=1e-10, max_step=0.04)   # same as V04

PACING_DELAYS_MS = tuple(float(d) for d in range(120, 201, 5))      # same as V04
MAXIMUM_PACING_FRACTION = 0.25                                       # unchanged (Decision 3 deferred)
MAXIMUM_MEAN_ACTIVATION_MS = 175.0
PACING_WEIGHT = 0.5
ACTIVATION_REFERENCE_MS = 200.0

# Pre-specified FOM-only criteria for choosing the Version 05 amplitude.
CRITERIA = {
    "C1_min_fraction_one_to_one": 0.90,
    "C2_min_median_spread_ms": 10.0,
    "C3_min_fraction_nondegenerate_among_relevant": 0.50,
    "C4_atrial_rate_bounds_bpm": (60.0, 100.0),
}
CRITERIA_EXPLANATION = {
    "C1": "At least 90% of hearts keep 1:1 conduction: every one of the first 200 "
          "atrial cycles after the transient has exactly one ventricular event.",
    "C2": "Median within-heart AV spread (95th minus 5th percentile) is at least "
          "10 ms, i.e. at least two 5-ms candidate-delay steps, so pacing burden "
          "can take values between 0% and 100%.",
    "C3": "Among feasible hearts whose AV intervals reach the candidate range "
          "(longest AV > 120 ms), at least half have acceptable delays whose weighted "
          "costs differ, so Decision 2 is a real choice rather than a tie-break. "
          "Hearts entirely below 120 ms are excluded here because no amount of rate "
          "variability can affect them; whether they belong in the population is "
          "Decision 3 and is reported separately.",
    "C4": "The instantaneous atrial rate stays within a 60-100 beats/min resting range.",
}

PERIOD_CHECK_DAMPING = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
REFERENCE_SOLVER = dict(method="Radau", rtol=1e-12, atol=1e-14)
PERIOD_TOLERANCE = 1e-5   # relative agreement required between solvers


# ------------------------------------------------------------
# ATRIAL-RATE VARIABILITY
# ------------------------------------------------------------

class RateWobble:
    """Smooth, seeded rate factor: rate(t) = 1 + amplitude * S(t), RMS of S = 1."""

    def __init__(self, amplitude, seed=WOBBLE_SEED, components=WOBBLE_COMPONENTS,
                 period_range=WOBBLE_PERIOD_RANGE):
        rng = np.random.default_rng(seed)
        periods = rng.uniform(*period_range, size=components)
        self.frequencies = [2.0 * math.pi / p for p in periods]
        self.phases = [float(x) for x in rng.uniform(0.0, 2.0 * math.pi, size=components)]
        # A sum of n unit sinusoids has RMS sqrt(n/2); scale it to RMS 1.
        self.weight = math.sqrt(2.0 / components)
        self.amplitude = float(amplitude)

    def rate(self, t):
        s = sum(math.sin(w * t + p) for w, p in zip(self.frequencies, self.phases))
        return 1.0 + self.amplitude * self.weight * s


def wobbled_derivatives(t, state, parameters, wobble):
    """V04 FOM derivatives with the atrial equations time-warped by rate(t)."""
    derivatives = fom_derivatives(t, state, parameters)
    r = wobble.rate(t)
    derivatives[0] *= r
    derivatives[1] *= r
    return derivatives


# Event functions accept the extra 'wobble' argument passed by solve_ivp.
def atrial_event(t, state, parameters, wobble):
    return state[0]


def ventricular_event(t, state, parameters, wobble):
    return state[2]


atrial_event.direction = 1
atrial_event.terminal = False
ventricular_event.direction = 1
ventricular_event.terminal = False


# ------------------------------------------------------------
# PART A: ONE SYNTHETIC HEART
# ------------------------------------------------------------

def simulate_heart(task):
    """Simulate one heart at one wobble amplitude; return summary row and AV sequence."""
    alpha_v, coupling, amplitude = task
    started = perf_counter()
    parameters = ModelParameters(alpha_v=alpha_v, coupling=coupling)
    wobble = RateWobble(amplitude)

    solution = solve_ivp(wobbled_derivatives, (0.0, END_TIME), list(INITIAL_STATE),
                         args=(parameters, wobble),
                         events=[atrial_event, ventricular_event], **SOLVER)

    atrial = [float(x) for x in solution.t_events[0]]
    ventricular = [float(x) for x in solution.t_events[1]]
    collection = collect_av_intervals(atrial, ventricular,
                                      discard_before=DISCARD_BEFORE,
                                      target_count=BEATS_REQUIRED)
    records = collection["cycle_records"][:BEATS_REQUIRED]
    enough_cycles = len(records) == BEATS_REQUIRED
    invalid_cycles = sum(not r["valid"] for r in records)
    one_to_one = bool(solution.success and enough_cycles and invalid_cycles == 0)

    # Atrial rate over the same 200 cycles (identical for every heart).
    cycle_ms = np.array([(r["atrial_end"] - r["atrial_start"]) * 100.0 for r in records])
    bpm = 60000.0 / cycle_ms if len(cycle_ms) else np.array([np.nan])

    row = {
        "alpha_v": alpha_v, "coupling": coupling, "amplitude": amplitude,
        "solver_success": bool(solution.success), "rhs_evaluations": int(solution.nfev),
        "cycles_examined": len(records), "invalid_cycles": invalid_cycles,
        "one_to_one": one_to_one,
        "atrial_bpm_min": float(np.min(bpm)), "atrial_bpm_mean": float(np.mean(bpm)),
        "atrial_bpm_max": float(np.max(bpm)),
        "runtime_seconds": round(perf_counter() - started, 2),
    }
    sequence = None

    if one_to_one:
        av = np.array([r["interval_ms"] for r in records])
        sequence = av.tolist()
        policy = evaluate_nominal(av, PACING_DELAYS_MS, MAXIMUM_PACING_FRACTION,
                                  MAXIMUM_MEAN_ACTIVATION_MS, PACING_WEIGHT,
                                  ACTIVATION_REFERENCE_MS)
        burden = policy["paced_fractions"]
        acceptable = policy["acceptable"]
        costs = policy["costs"][acceptable]
        p5, p95 = np.percentile(av, [5, 95])
        row.update({
            "av_mean_ms": float(av.mean()), "av_sd_ms": float(av.std()),
            "av_min_ms": float(av.min()), "av_max_ms": float(av.max()),
            "av_spread_p5_p95_ms": float(p95 - p5),
            "delays_with_fractional_burden": int(np.count_nonzero((burden > 0) & (burden < 1))),
            "acceptable_delays": int(acceptable.sum()),
            "feasible": bool(acceptable.any()),
            "reaches_candidate_range": bool(av.max() > min(PACING_DELAYS_MS)),
            "nondegenerate": bool(acceptable.sum() >= 2 and costs.max() - costs.min() > 1e-12),
            "preferred_delay_ms": policy["selected_delay_ms"],
        })
    return row, sequence


# ------------------------------------------------------------
# PART B: UNCOUPLED VENTRICULAR PERIOD
# ------------------------------------------------------------

def ventricular_period(alpha_v, solver_options):
    """Mean period of the uncoupled ventricle (K = 0) over its last 8 cycles."""
    expected = max(7.0, 0.07 * alpha_v)
    end_time = 200.0 + 14.0 * expected
    parameters = ModelParameters(alpha_v=alpha_v, coupling=0.0)
    no_wobble = RateWobble(0.0)
    solution = solve_ivp(wobbled_derivatives, (0.0, end_time), list(INITIAL_STATE),
                         args=(parameters, no_wobble), events=[ventricular_event],
                         **solver_options)
    crossings = np.asarray(solution.t_events[0])
    if not solution.success or len(crossings) < 10:
        return float("nan"), int(solution.nfev), bool(solution.success)
    period = float(np.diff(crossings[-9:]).mean())
    return period, int(solution.nfev), bool(solution.success)


def period_check(alpha_v):
    started = perf_counter()
    production, nfev_production, ok_production = ventricular_period(alpha_v, SOLVER)
    reference, _, ok_reference = ventricular_period(alpha_v, REFERENCE_SOLVER)
    relative = abs(production - reference) / reference
    mu = 0.04 * alpha_v
    return {
        "alpha_v": alpha_v, "mu_equivalent": mu,
        "production_period_units": production, "reference_period_units": reference,
        "production_period_ms": production * 100.0,
        "relative_difference": relative, "agree": bool(relative < PERIOD_TOLERANCE),
        "asymptotic_period_units": (3.0 - 2.0 * math.log(2.0)) * mu,
        "production_rhs_per_period": nfev_production / ((200.0 + 14.0 * max(7.0, 0.07 * alpha_v)) / production),
        "solvers_succeeded": ok_production and ok_reference,
        "runtime_seconds": round(perf_counter() - started, 2),
    }


# ------------------------------------------------------------
# SUMMARY, CRITERIA AND OUTPUT
# ------------------------------------------------------------

def summarize_amplitude(rows):
    kept = [r for r in rows if r["one_to_one"]]
    feasible = [r for r in kept if r["feasible"]]
    relevant = [r for r in feasible if r["reaches_candidate_range"]]
    bpm_low, bpm_high = CRITERIA["C4_atrial_rate_bounds_bpm"]
    summary = {
        "hearts": len(rows),
        "fraction_one_to_one": len(kept) / len(rows),
        "median_spread_ms": float(np.median([r["av_spread_p5_p95_ms"] for r in kept])) if kept else float("nan"),
        "median_sd_ms": float(np.median([r["av_sd_ms"] for r in kept])) if kept else float("nan"),
        "fraction_feasible": len(feasible) / len(kept) if kept else float("nan"),
        "fraction_nondegenerate_among_feasible":
            (sum(r["nondegenerate"] for r in feasible) / len(feasible)) if feasible else float("nan"),
        "relevant_hearts": len(relevant),
        "fraction_nondegenerate_among_relevant":
            (sum(r["nondegenerate"] for r in relevant) / len(relevant)) if relevant else float("nan"),
        "atrial_bpm_min": min(r["atrial_bpm_min"] for r in rows),
        "atrial_bpm_max": max(r["atrial_bpm_max"] for r in rows),
    }
    summary["C1"] = summary["fraction_one_to_one"] >= CRITERIA["C1_min_fraction_one_to_one"]
    summary["C2"] = summary["median_spread_ms"] >= CRITERIA["C2_min_median_spread_ms"]
    summary["C3"] = (summary["fraction_nondegenerate_among_relevant"]
                     >= CRITERIA["C3_min_fraction_nondegenerate_among_relevant"])
    summary["C4"] = bpm_low <= summary["atrial_bpm_min"] and summary["atrial_bpm_max"] <= bpm_high
    summary["passes_all"] = all(summary[c] for c in ("C1", "C2", "C3", "C4"))
    return summary


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_figure(sequences, path):
    """AV interval versus beat for three example hearts at each amplitude."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    examples = [(2.0, 0.2733), (10.0, 0.2733), (50.0, 0.2733)]
    figure, axes = plt.subplots(1, len(AMPLITUDES), figsize=(13, 3.8), sharey=True)
    for axis, amplitude in zip(axes, AMPLITUDES):
        for alpha_v, coupling in examples:
            seq = sequences.get((alpha_v, coupling, amplitude))
            if seq is not None:
                axis.plot(range(1, len(seq) + 1), seq, label=f"alpha_V={alpha_v:g}, K={coupling}")
        axis.set_title(f"Rate variability amplitude {amplitude:.1%}")
        axis.set_xlabel("Beat")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Intrinsic AV interval (ms)")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_report(path, summaries, chosen, periods, elapsed):
    lines = [
        "PILOT REPORT - atrial-rate variability and solver period check",
        f"Completed {strftime('%Y-%m-%d %H:%M:%S')}; total run time {elapsed / 60:.1f} minutes",
        "",
        "PART A - pre-specified criteria (FOM only):",
    ]
    lines += [f"  {k}: {v}" for k, v in CRITERIA_EXPLANATION.items()]
    lines += ["", "  amplitude | 1:1 kept | median spread | feasible | non-degenerate (relevant / all feasible) | atrial bpm range | C1 C2 C3 C4 | all"]
    for amplitude, s in summaries.items():
        flags = " ".join("Y " if s[c] else "N " for c in ("C1", "C2", "C3", "C4"))
        lines.append(
            f"  {amplitude:8.1%}  | {s['fraction_one_to_one']:7.0%}  | {s['median_spread_ms']:8.1f} ms   |"
            f" {s['fraction_feasible']:7.0%}  | {s['fraction_nondegenerate_among_relevant']:6.0%} of {s['relevant_hearts']:2d} / {s['fraction_nondegenerate_among_feasible']:4.0%}             |"
            f" {s['atrial_bpm_min']:5.1f}-{s['atrial_bpm_max']:5.1f}      | {flags}| {'PASS' if s['passes_all'] else 'fail'}")
    lines.append("")
    if chosen is None:
        lines.append("  RESULT: no amplitude passed all criteria. Send pilot_results/ for review; "
                     "do not adjust the criteria.")
    else:
        lines.append(f"  RESULT: Version 05 uses amplitude {chosen:.1%} (smallest amplitude passing all criteria).")
    lines += ["", "PART B - uncoupled ventricular period (production BDF vs tight Radau reference):",
              "  alpha_V | mu=0.04*alpha | period (ms) | relative difference | agree | asymptotic (3-2ln2)mu (ms) | RHS per period"]
    for p in periods:
        lines.append(f"  {p['alpha_v']:7g} | {p['mu_equivalent']:13.2f} | {p['production_period_ms']:11.1f} |"
                     f" {p['relative_difference']:19.2e} | {'yes' if p['agree'] else 'NO':5} |"
                     f" {p['asymptotic_period_units'] * 100:26.1f} | {p['production_rhs_per_period']:8.0f}")
    lines.append(f"  All agree within {PERIOD_TOLERANCE:g}: {all(p['agree'] for p in periods)}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def main():
    started = perf_counter()
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    settings = {k: v for k, v in globals().items() if k.isupper() and k != "OUTPUT_DIRECTORY"}
    (OUTPUT_DIRECTORY / "pilot_settings.json").write_text(json.dumps(settings, indent=2, default=str))

    tasks = [(a, k, amp) for amp in AMPLITUDES for a in DAMPING_LEVELS for k in COUPLING_VALUES]
    rows, sequences = [], {}
    print(f"Part A: {len(tasks)} heart simulations on {WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(simulate_heart, t) for t in tasks]
        for done, future in enumerate(as_completed(futures), start=1):
            row, sequence = future.result()
            rows.append(row)
            sequences[(row["alpha_v"], row["coupling"], row["amplitude"])] = sequence
            if done % 6 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done, elapsed {(perf_counter() - started) / 60:.1f} min", flush=True)

        print(f"Part B: period check at {len(PERIOD_CHECK_DAMPING)} damping levels", flush=True)
        periods = sorted(pool.map(period_check, PERIOD_CHECK_DAMPING), key=lambda p: p["alpha_v"])

    rows.sort(key=lambda r: (r["amplitude"], r["alpha_v"], r["coupling"]))
    summaries = {amp: summarize_amplitude([r for r in rows if r["amplitude"] == amp]) for amp in AMPLITUDES}
    passing = [amp for amp in AMPLITUDES if summaries[amp]["passes_all"]]
    chosen = min(passing) if passing else None

    write_csv(OUTPUT_DIRECTORY / "pilot_hearts.csv", rows)
    write_csv(OUTPUT_DIRECTORY / "pilot_summary.csv",
              [{"amplitude": amp, **s} for amp, s in summaries.items()])
    write_csv(OUTPUT_DIRECTORY / "period_check.csv", periods)
    with gzip.open(OUTPUT_DIRECTORY / "pilot_sequences.json.gz", "wt", encoding="utf-8") as handle:
        json.dump([{"alpha_v": a, "coupling": k, "amplitude": amp, "av_ms": s}
                   for (a, k, amp), s in sequences.items()], handle)
    make_figure(sequences, OUTPUT_DIRECTORY / "pilot_av_examples.png")
    report = write_report(OUTPUT_DIRECTORY / "pilot_report.txt", summaries, chosen, periods,
                          perf_counter() - started)
    print()
    print(report)


if __name__ == "__main__":
    main()
