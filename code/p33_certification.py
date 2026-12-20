"""Version 06: decision certification with a calibration set (split conformal bound).

PROCEDURE (for one trained surrogate)
  1. Calibration. For each calibration heart (simulated with the full model but
     never used for training), record the surrogate's largest per-beat error,
     max_i |GP_i - FOM_i|.
  2. Bound. With n calibration hearts and risk level alpha, let k be
     ceil((n + 1)(1 - alpha)). The bound b_alpha is the k-th smallest of the n
     calibration errors (infinite if k > n). For a new heart drawn from the same
     population, Pr(max_i |GP_i - FOM_i| <= b_alpha) >= 1 - alpha. This is the
     standard split-conformal guarantee; it needs no assumption about the model
     or the surrogate, only that calibration and new hearts are drawn in the
     same way.
  3. Certify. A surrogate decision for a new heart is certified if it is
     certified (p32.certify) for every true sequence within b_alpha of the
     prediction. Since the mean absolute error never exceeds the largest error,
     b_alpha bounds both error measures used in the paper's Proposition 5.
  4. Use. Certified decisions are accepted; all others are re-computed with the
     full model.
  GUARANTEE: Pr(a decision is certified AND wrong) <= alpha, because a
  certified decision can only be wrong if the bound fails for that heart.
"""

import math

import numpy as np

from p32_decision_rules import certify, decide

ALPHAS = (0.05, 0.10)


def conformal_bound(calibration_scores, alpha):
    """Split-conformal (1 - alpha) bound from calibration scores."""
    scores = np.sort(np.asarray(calibration_scores, dtype=float))
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(scores[k - 1])


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def certification_rows(fom_test, gp_test, fom_cal, gp_cal, rules, alphas=ALPHAS,
                       consequential=None):
    """Evaluate the procedure for one surrogate on the test hearts.

    fom_test, gp_test : arrays (hearts, beats) for the test hearts
    fom_cal, gp_cal   : arrays (hearts, beats) for the calibration hearts
    consequential     : optional {rule: boolean array over test hearts} marking
                        consequential D2 disagreements (from p23 categories)
    Returns one row per (rule, alpha).
    """
    scores = np.max(np.abs(gp_cal - fom_cal), axis=1)
    test_errors = np.max(np.abs(gp_test - fom_test), axis=1)
    bounds = {alpha: conformal_bound(scores, alpha) for alpha in alphas}
    n = len(gp_test)
    rows = []
    for name, rule in rules.items():
        gp_decisions = [decide(g, rule) for g in gp_test]
        fom_decisions = [decide(f, rule) for f in fom_test]
        d2_wrong = np.array([not _same(gd["selected_delay_ms"], fd["selected_delay_ms"])
                             for gd, fd in zip(gp_decisions, fom_decisions)])
        d1_wrong = np.array([not np.array_equal(gd["acceptable"], fd["acceptable"])
                             for gd, fd in zip(gp_decisions, fom_decisions)])
        cons = consequential.get(name) if consequential else None
        for alpha in alphas:
            bound = bounds[alpha]
            covered = test_errors <= bound
            flags = np.array([certify(g, bound, rule, gd) for g, gd in zip(gp_test, gp_decisions)],
                             dtype=bool).reshape(n, 2)
            d1_cert, d2_cert = flags[:, 0], flags[:, 1]
            row = {
                "rule": name, "alpha": alpha, "calibration_hearts": len(scores),
                "test_hearts": n, "bound_ms": bound,
                "coverage": float(covered.mean()),
                "d2_certified_fraction": float(d2_cert.mean()),
                "d2_rerun_fraction": float(1 - d2_cert.mean()),
                "d2_wrong_overall_fraction": float(d2_wrong.mean()),
                "d2_certified_and_wrong": int((d2_cert & d2_wrong).sum()),
                "d2_certified_and_wrong_fraction": float((d2_cert & d2_wrong).mean()),
                "d2_wrong_caught_fraction": (float((~d2_cert & d2_wrong).sum() / d2_wrong.sum())
                                             if d2_wrong.any() else ""),
                "d1_certified_fraction": float(d1_cert.mean()),
                "d1_certified_and_wrong": int((d1_cert & d1_wrong).sum()),
            }
            if cons is not None:
                cons_arr = np.asarray(cons, bool)
                row["d2_consequential_overall_fraction"] = float(cons_arr.mean())
                row["d2_certified_and_consequential"] = int((d2_cert & cons_arr).sum())
            rows.append(row)
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Self-test of the conformal bound: coverage on fresh data should be >= 1 - alpha.
    hits = []
    for _ in range(2000):
        scores = rng.exponential(size=200)
        fresh = rng.exponential()
        hits.append(fresh <= conformal_bound(scores, 0.05))
    print(f"Conformal self-test: coverage {np.mean(hits):.3f} (should be about 0.95 or a little above)")
