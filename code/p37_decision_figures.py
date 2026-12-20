"""Version 06: figures for the decision-rule and certification analysis (ODE and PDE).

Made only from the saved summary files of p34:
    python p37_decision_figures.py ode_decision_analysis ODE
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8c5cc8", "#b9b8ad", "#d4a106"]


def _read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def make_decision_figures(folder, label):
    folder = Path(folder)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    summary = _read(folder / "rules_summary.csv")
    margin = _read(folder / "rules_by_margin.csv")
    cert = _read(folder / "certification_summary.csv")
    rules = list(dict.fromkeys(r["rule"] for r in summary))

    # 1. Consequential disagreement by rule and training size.
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for color, rule in zip(COLORS, rules):
        rows = [r for r in summary if r["rule"] == rule]
        ax.plot([int(r["training_size"]) for r in rows], [100 * _num(r["d2_consequential"]) for r in rows],
                marker="o", color=color, label=rule)
    ax.set(xscale="log", xlabel="GP training hearts", ylabel="consequential D2 disagreement (%)",
           title=f"{label}: consequential disagreement under six decision rules")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures / "rules_by_size.png", dpi=160); plt.close(fig)

    # 2. Accurate predictions: consequential rate by decision margin.
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for color, rule in zip(COLORS, rules):
        rows = [r for r in margin if r["rule"] == rule]
        x = np.arange(len(rows))
        ax.plot(x, [100 * _num(r["d2_consequential"]) for r in rows], marker="o", color=color, label=rule)
        labels = [f"{_num(r['margin_low_ms']):g}-{_num(r['margin_high_ms']):g}" for r in rows]
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set(xlabel="decision margin of the true sequence (ms)", ylabel="consequential (%)",
           title=f"{label}: accurate predictions (MAE < 1 ms) by decision margin")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures / "rules_by_margin.png", dpi=160); plt.close(fig)

    # 3. Certification (alpha = 0.05): certified fraction and wrong-among-all, by size.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for color, rule in zip(COLORS, rules):
        rows = [r for r in cert if r["rule"] == rule and abs(_num(r["alpha"]) - 0.05) < 1e-9]
        sizes = [int(r["training_size"]) for r in rows]
        axes[0].plot(sizes, [100 * _num(r["mean_d2_certified_fraction"]) for r in rows], marker="o",
                     color=color, label=rule)
        axes[1].plot(sizes, [100 * _num(r["mean_d2_certified_and_wrong_fraction"]) for r in rows],
                     marker="o", color=color, label=rule)
    axes[0].set(xscale="log", xlabel="GP training hearts", ylabel="decisions certified (%)",
                title="certified (no full-model run needed)")
    axes[1].set(xscale="log", xlabel="GP training hearts", ylabel="certified but wrong (%)",
                title="certified decisions that were wrong")
    axes[1].axhline(5.0, color="grey", ls="--", lw=0.8)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{label}: certification with a 95% conformal error bound", fontsize=10)
    fig.tight_layout(); fig.savefig(figures / "certification.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    make_decision_figures(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
