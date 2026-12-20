"""Figures for Version 05, made only from the saved result files.

Called automatically at the end of p25. Can also be rerun on its own:

    python p26_figures.py paper1_v05_small_results
"""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def _read(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def accuracy_by_size(fits, path):
    sizes = sorted({int(r["training_size"]) for r in fits})
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    for s in sizes:
        values = [float(r["mean_mae_ms"]) for r in fits if int(r["training_size"]) == s]
        axis.scatter([s] * len(values), values, color="tab:blue", alpha=0.5, s=18)
    means = [np.mean([float(r["mean_mae_ms"]) for r in fits if int(r["training_size"]) == s]) for s in sizes]
    axis.plot(sizes, means, color="tab:blue", marker="o", label="mean across repetitions")
    axis.set(xscale="log", yscale="log", xlabel="GP training hearts",
             ylabel="Mean absolute error of AV intervals (ms)", title="GP numerical accuracy")
    axis.set_xticks(sizes, [str(s) for s in sizes])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.grid(alpha=0.3, which="both")
    axis.legend()
    _save(figure, path)


def decisions_by_size(fits, path):
    sizes = sorted({int(r["training_size"]) for r in fits})
    series = [("fraction_disagreement", "any disagreement", "black"),
              ("fraction_consequential", "consequential", "tab:red"),
              ("fraction_unacceptable", "unacceptable delay", "tab:orange"),
              ("fraction_suboptimal", "suboptimal delay", "tab:purple"),
              ("fraction_missed_option", "missed acceptable option", "tab:green")]
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    for key, label, colour in series:
        means = [100 * np.mean([float(r[key]) for r in fits if int(r["training_size"]) == s]) for s in sizes]
        axis.plot(sizes, means, marker="o", label=label, color=colour)
    axis.set(xscale="log", xlabel="GP training hearts", ylabel="Hearts (%)",
             title="Preferred-delay decisions: GP vs FOM")
    axis.set_xticks(sizes, [str(s) for s in sizes])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    _save(figure, path)


def decisions_by_accuracy(accuracy, path):
    rows = [r for r in accuracy if r["training_size"] == "all"]
    labels = []
    for r in rows:
        high = "inf" if r["mae_high_ms"] == "inf" else f"{float(r['mae_high_ms']):g}"
        labels.append(f"{float(r['mae_low_ms']):g}-{high}")
    x = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(7, 4.2))
    parts = [("fraction_unacceptable", "unacceptable", "tab:orange"),
             ("fraction_suboptimal", "suboptimal", "tab:purple"),
             ("fraction_missed_option", "missed option", "tab:green"),
             ("fraction_different_equal_cost", "different, equal cost", "lightgray")]
    bottom = np.zeros(len(rows))
    for key, label, colour in parts:
        values = np.array([100 * float(r[key]) for r in rows])
        axis.bar(x, values, bottom=bottom, label=label, color=colour)
        bottom += values
    for xi, r, b in zip(x, rows, bottom):
        axis.text(xi, b + 0.5, f"n={r['cases']}", ha="center", fontsize=7)
    axis.set_xticks(x, labels)
    axis.set(xlabel="GP mean absolute error for the heart (ms)", ylabel="Hearts with disagreement (%)",
             title="Decision disagreement within accuracy strata")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3, axis="y")
    _save(figure, path)


def robust_curves(curves, path):
    reps = sorted({int(r["repetition"]) for r in curves})
    first = [r for r in curves if int(r["repetition"]) == reps[0]]
    sizes = sorted({int(r["training_size"]) for r in first})
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    fom = [r for r in first if int(r["training_size"]) == sizes[0]]
    axis.plot([float(r["delay_ms"]) for r in fom], [float(r["fom_probability"]) for r in fom],
              color="black", linewidth=2.5, label="FOM")
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(sizes)))
    for s, colour in zip(sizes, colours):
        rows = [r for r in first if int(r["training_size"]) == s]
        axis.plot([float(r["delay_ms"]) for r in rows], [float(r["gp_probability"]) for r in rows],
                  color=colour, linestyle="--", label=f"GP, {s} training hearts")
    axis.set(xlabel="Programmed AV delay (ms)", ylabel="Probability both constraints are met",
             title=f"Robust decision curves (repetition {reps[0]})")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    _save(figure, path)


def example_hearts(root, cases, evaluation, delays, path):
    """The three most accurate GP predictions (repetition 1, any training size)
    that still produced a consequential disagreement; if there are none, the
    three most accurate predictions overall."""
    pool = [c for c in cases if c["consequential"] == "1"] or list(cases)
    pool = sorted(pool, key=lambda c: float(c["mae_ms"]))[:3]
    stored = np.load(root / "gp_predictions_01.npz")
    figure, axes = plt.subplots(1, len(pool), figsize=(4.4 * len(pool), 3.6), squeeze=False)
    for axis, c in zip(axes[0], pool):
        h = int(c["heart"]) - 1
        axis.plot(evaluation[h]["intervals_ms"], color="black", label="FOM")
        axis.plot(stored[f"size_{c['training_size']}"][h], color="tab:red", linestyle="--", label="GP")
        for d, colour in [(c["fom_preferred_ms"], "black"), (c["gp_preferred_ms"], "tab:red")]:
            if d != "":
                axis.axhline(float(d), color=colour, linestyle=":", linewidth=1)
        axis.set_title(f"{c['training_size']} training hearts; MAE {float(c['mae_ms']):.2f} ms: {c['category']}\n"
                       f"FOM delay {c['fom_preferred_ms'] or 'none'}, GP delay {c['gp_preferred_ms'] or 'none'}",
                       fontsize=9)
        axis.set_xlabel("Beat")
        axis.grid(alpha=0.3)
    axes[0][0].set_ylabel("AV interval (ms)")
    axes[0][0].legend(fontsize=8)
    _save(figure, path)


def make_figures(root, evaluation=None, delays=None):
    root = Path(root)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    if evaluation is None:
        evaluation = json.loads((root / "evaluation_hearts.json").read_text())["accepted"]
    fits = _read(root / "fit_summary.csv")
    accuracy_by_size(fits, out / "1_gp_accuracy_by_training_size.png")
    decisions_by_size(fits, out / "2_decisions_by_training_size.png")
    decisions_by_accuracy(_read(root / "accuracy_conditioned_summary.csv"),
                          out / "3_decisions_by_accuracy_stratum.png")
    robust_curves(_read(root / "robust_curves_01.csv"), out / "4_robust_probability_curves.png")
    example_hearts(root, _read(root / "cases_01.csv.gz"), evaluation, delays,
                   out / "5_example_accurate_hearts.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_directory")
    make_figures(parser.parse_args().results_directory)
