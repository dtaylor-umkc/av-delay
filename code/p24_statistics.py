"""Uncertainty summaries for Version 05.

Kept deliberately simple (notebook Entry 33):
  * Wilson 95% interval for a proportion (e.g. a FOM probability of acceptability).
  * Paired bootstrap over hearts for the robust-decision probability regret:
    the same resampled hearts are used for the FOM's choice and the GP's
    choice, with both choices held fixed. If the interval includes 0, the
    GP's choice is not distinguishable from the FOM's within Monte Carlo error.
  * Across-repetition summaries. Each GP fit (repetition x training size) is
    one unit; cases sharing a fit are NOT treated as independent.
"""

import math

import numpy as np
from scipy import stats


def wilson_interval(successes, trials, confidence=0.95):
    if trials == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + confidence / 2)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap_difference(first, second, replicates=2000, seed=0, confidence=0.95):
    """CI for mean(first) - mean(second) resampling hearts (rows) jointly."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(first)
    index = rng.integers(0, n, size=(replicates, n))
    differences = first[index].mean(axis=1) - second[index].mean(axis=1)
    tail = (1 - confidence) / 2
    return float(np.quantile(differences, tail)), float(np.quantile(differences, 1 - tail))


def across_repetitions(values, confidence=0.95):
    """Mean, SD, min, max and a t-interval across independent GP repetitions."""
    x = np.asarray([v for v in values if v == v], dtype=float)   # drop NaN
    if len(x) == 0:
        return {"n": 0, "mean": "", "sd": "", "min": "", "max": "", "ci_low": "", "ci_high": ""}
    out = {"n": len(x), "mean": float(x.mean()), "min": float(x.min()), "max": float(x.max())}
    if len(x) >= 2:
        sd = float(x.std(ddof=1))
        half = stats.t.ppf(0.5 + confidence / 2, len(x) - 1) * sd / math.sqrt(len(x))
        out.update(sd=sd, ci_low=float(x.mean() - half), ci_high=float(x.mean() + half))
    else:
        out.update(sd="", ci_low="", ci_high="")
    return out
