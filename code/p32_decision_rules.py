"""Version 06: decision rules, the general decision margin, and interval certification.

1. DECISION RULES
   Every rule uses the same two measured outcomes for each candidate delay d
   (pacing burden P(d) and mean activation delay A(d)) and the same three
   decisions as before (p14). Rules differ only in their limits and weights:

     baseline              P <= 25%, A <= 175 ms, pacing weight 0.5   (the paper's rule)
     activation_priority   as baseline but pacing weight 0: among acceptable
                           delays choose the SHORTEST, i.e. keep activation
                           early as long as pacing stays within its limit. The
                           decision is then set by where the 25% pacing limit
                           is crossed (roughly the beat ranked 150th of 200),
                           not by "rounding up the longest beat". (Weights
                           down to 0.05 were checked on the saved ODE output
                           and still reduce to rounding up the longest beat.)
     pacing_limit_20/30    pacing limit 20% / 30%
     activation_limit_170/180   activation limit 170 / 180 ms

2. INTERVAL CERTIFICATION (works for any of these rules)
   Suppose every beat of the true sequence t lies within eps of a known
   sequence s (s may be the true sequence itself, or a surrogate prediction).
   For each delay, the code computes the smallest and largest values that
   P(d), A(d) and the cost differences between delays could take, and checks
   whether the decision computed from s is then the ONLY possible decision.
   If so, the decision is CERTIFIED for that eps: no true sequence within eps
   of s can give a different decision. The bounds are exact for each
   quantity separately and combined conservatively, so a certificate is a
   guarantee (a sufficient condition), never an approximation.

3. DECISION MARGIN
   The largest eps for which the decision of a sequence is certified: how far
   the beats can move before the decision could change. For the baseline
   rule it is essentially the distance from the longest beat to the nearest
   candidate delay (Lemma 3 of the paper); for other rules other beats matter.
"""

import math

import numpy as np

from p14_pacing_policies import evaluate_nominal

BASELINE = {
    "delays_ms": tuple(float(d) for d in range(120, 201, 5)),
    "maximum_pacing_fraction": 0.25,
    "maximum_mean_activation_ms": 175.0,
    "pacing_weight": 0.5,
    "activation_reference_ms": 200.0,
}

RULES = {
    "baseline": dict(BASELINE),
    "activation_priority": {**BASELINE, "pacing_weight": 0.0},
    "pacing_limit_20": {**BASELINE, "maximum_pacing_fraction": 0.20},
    "pacing_limit_30": {**BASELINE, "maximum_pacing_fraction": 0.30},
    "activation_limit_170": {**BASELINE, "maximum_mean_activation_ms": 170.0},
    "activation_limit_180": {**BASELINE, "maximum_mean_activation_ms": 180.0},
}

COST_TOLERANCE = 1e-12        # numerical tolerance only (same as p23)
MARGIN_CAP_MS = 50.0          # margins are reported up to this value
MARGIN_RESOLUTION_MS = 1e-4   # bisection stops at this resolution


def decide(sequence, rule):
    """Decisions 1 and 2 for one sequence under one rule (p14)."""
    return evaluate_nominal(sequence, rule["delays_ms"], rule["maximum_pacing_fraction"],
                            rule["maximum_mean_activation_ms"], rule["pacing_weight"],
                            rule["activation_reference_ms"])


def certify(sequence, eps, rule, nominal=None):
    """Return (D1 certified, D2 certified) for all true sequences within eps of `sequence`.

    `nominal` may pass the already computed decide(sequence, rule) to save time.
    """
    s = np.asarray(sequence, dtype=float)
    eps = float(eps)
    if not math.isfinite(eps):
        return False, False
    delays = np.asarray(rule["delays_ms"], dtype=float)
    p_max = rule["maximum_pacing_fraction"]
    a_max = rule["maximum_mean_activation_ms"]
    w = rule["pacing_weight"]
    scale = (1.0 - w) / rule["activation_reference_ms"]
    lo, hi = s - eps, s + eps
    n = len(s)

    # Exact bounds of P(d) and A(d) (A is non-decreasing in every beat).
    p_lo = (lo[None, :] > delays[:, None]).mean(axis=1)
    p_hi = (hi[None, :] > delays[:, None]).mean(axis=1)
    a_lo = np.minimum(lo[None, :], delays[:, None]).mean(axis=1)
    a_hi = np.minimum(hi[None, :], delays[:, None]).mean(axis=1)
    surely_ok = (p_hi <= p_max) & (a_hi <= a_max)
    surely_bad = (p_lo > p_max) | (a_lo > a_max)
    d1 = bool(np.all(surely_ok | surely_bad))

    if nominal is None:
        nominal = decide(s, rule)
    chosen = nominal["selected_delay_ms"]
    if math.isnan(chosen):
        return d1, bool(np.all(surely_bad))
    k = int(np.flatnonzero(delays == chosen)[0])
    if not surely_ok[k]:
        return d1, False
    dk = delays[k]
    for j, dj in enumerate(delays):
        if j == k or surely_bad[j]:
            continue
        if dj > dk:
            # P(j) - P(k) = -#(dk < t <= dj)/n ;  A(j) - A(k) = mean(clip(t, dk, dj) - dk) >= ...
            count_max = np.count_nonzero((hi > dk) & (lo <= dj))
            delta_a_lo = (np.clip(lo, dk, dj) - dk).mean()
            delta_j_lo = -w * count_max / n + scale * delta_a_lo
            if delta_j_lo < -COST_TOLERANCE:      # a tie is fine: the shorter delay k wins
                return d1, False
        else:
            # P(j) - P(k) = #(dj < t <= dk)/n ;  A(j) - A(k) = -mean(clip(t, dj, dk) - dj)
            count_min = np.count_nonzero((lo > dj) & (hi <= dk))
            delta_a_lo = -(np.clip(hi, dj, dk) - dj).mean()
            delta_j_lo = w * count_min / n + scale * delta_a_lo
            if delta_j_lo <= COST_TOLERANCE:      # j could tie or win, and shorter j wins ties
                return d1, False
    return d1, True


def decision_margins(sequence, rule):
    """Largest eps (ms) for which D1 and D2 of `sequence` are certified (bisection)."""
    nominal = decide(sequence, rule)
    out = []
    for which in (0, 1):
        if certify(sequence, MARGIN_CAP_MS, rule, nominal)[which]:
            out.append(MARGIN_CAP_MS)
            continue
        low, high = 0.0, MARGIN_CAP_MS
        while high - low > MARGIN_RESOLUTION_MS:
            middle = 0.5 * (low + high)
            if certify(sequence, middle, rule, nominal)[which]:
                low = middle
            else:
                high = middle
        out.append(low)
    return {"d1_margin_ms": out[0], "d2_margin_ms": out[1]}


def longest_beat_distance(sequence, rule):
    """Distance (ms) from the longest beat to the nearest candidate delay (paper, Section 6.2)."""
    delays = np.asarray(rule["delays_ms"], dtype=float)
    return float(np.min(np.abs(delays - float(np.max(sequence)))))


def _self_test():
    rng = np.random.default_rng(1)
    worst_violation, certified_checks = 0, 0
    for trial in range(300):
        base = rng.uniform(110, 190) + 6 * np.sin(np.linspace(0, 20, 200) + rng.uniform(0, 6))
        rule = list(RULES.values())[trial % len(RULES)]
        eps = rng.uniform(0.01, 2.0)
        nominal = decide(base, rule)
        d1_ok, d2_ok = certify(base, eps, rule, nominal)
        certified_checks += int(d1_ok) + int(d2_ok)
        # Random sequences inside the eps-box must not change a certified decision.
        for _ in range(30):
            other = base + rng.uniform(-eps, eps, size=base.size)
            if rng.random() < 0.5:     # also try extreme corners
                other = base + eps * rng.choice([-1.0, 1.0], size=base.size)
            alt = decide(other, rule)
            same_d2 = ((math.isnan(alt["selected_delay_ms"]) and math.isnan(nominal["selected_delay_ms"]))
                       or alt["selected_delay_ms"] == nominal["selected_delay_ms"])
            same_d1 = bool(np.array_equal(alt["acceptable"], nominal["acceptable"]))
            if (d2_ok and not same_d2) or (d1_ok and not same_d1):
                worst_violation += 1
    return worst_violation, certified_checks


if __name__ == "__main__":
    print("Certification self-test (a certified decision must never change inside its box)")
    violations, certified_checks = _self_test()
    print(f"  certified decisions tested: {certified_checks}; violations found: {violations} (must be 0)")
    seq = 140 + 4 * np.sin(np.linspace(0, 30, 200))
    for name, rule in RULES.items():
        d = decide(seq, rule)["selected_delay_ms"]
        m = decision_margins(seq, rule)
        print(f"  {name:22s} preferred {d:6.1f} ms; D2 margin {m['d2_margin_ms']:.4f} ms; "
              f"D1 margin {m['d1_margin_ms']:.4f} ms; longest-beat distance "
              f"{longest_beat_distance(seq, rule):.4f} ms")
