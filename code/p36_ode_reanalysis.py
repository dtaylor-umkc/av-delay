"""Version 06: apply the new decision-rule and certification analysis to the EXISTING ODE results.

No simulation and no GP fitting: everything is computed from the saved files of
the Version 05 full run (FOM sequences and every GP prediction).

    python p36_ode_reanalysis.py ../results/paper1_v05_full_results
    python p36_ode_reanalysis.py ../results/paper1_v05_full_results --out ode_decision_analysis

Calibration and test hearts. The 1,000 saved evaluation hearts are split once,
at random with a fixed seed, into 300 calibration hearts (used only to compute
the conformal error bound of each GP) and 700 test hearts (used to test the
certification). The rule analyses use all 1,000 hearts. The original results
folder is only read, never changed.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from p34_decision_analysis import run_analysis

CALIBRATION_HEARTS = 300
SPLIT_SEED = 20261130
WORKERS = 6


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="Version 05 results folder (e.g. paper1_v05_full_results)")
    parser.add_argument("--out", default="ode_decision_analysis", help="output folder")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    def say(message):
        line = f"[{perf_counter() - started:7.0f}s] {message}"
        print(line, flush=True)
        with (out / "progress.log").open("a", encoding="utf-8") as log:
            log.write(line + "\n")

    settings = json.loads((results / "settings.json").read_text(encoding="utf-8"))
    sizes = [int(s) for s in settings["training_sizes"]]
    repetitions = int(settings["repetitions"])
    evaluation = json.loads((results / "evaluation_hearts.json").read_text(encoding="utf-8"))["accepted"]
    fom = np.array([h["intervals_ms"] for h in evaluation], dtype=float)
    say(f"Loaded {len(fom)} evaluation hearts, {repetitions} repetitions, sizes {sizes}")

    order = np.random.default_rng(SPLIT_SEED).permutation(len(fom))
    calibration = np.sort(order[:CALIBRATION_HEARTS])
    test = np.sort(order[CALIBRATION_HEARTS:])
    (out / "calibration_split.json").write_text(json.dumps(
        {"seed": SPLIT_SEED, "calibration_hearts": (calibration + 1).tolist(),
         "test_hearts": (test + 1).tolist()}), encoding="utf-8")

    fits, cal_predictions = [], {}
    for rep in range(1, repetitions + 1):
        predictions = np.load(results / f"gp_predictions_{rep:02d}.npz")
        for size in sizes:
            gp = predictions[f"size_{size}"].astype(float)
            fits.append((rep, size, gp))
            cal_predictions[(rep, size)] = gp[calibration]
    run_analysis(out, fom, fits, fom[calibration], cal_predictions, test,
                 workers=args.workers, say=say, label="(ODE, Version 05 full run)")
    from p37_decision_figures import make_decision_figures
    make_decision_figures(out, "ODE")
    say(f"Finished; results in {out}")
    print((out / "decision_analysis_report.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
