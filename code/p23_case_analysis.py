"""Compare FOM and GP decisions for one heart, and measure the consequence.

Decisions use the unchanged V04 policy functions (p14):
  Decision 1  acceptable delays:  P(d) <= P_max and A(d) <= A_max
  Decision 2  preferred delay:    minimum weighted cost J among acceptable delays
  Decision 3  robust delay:       maximum probability of acceptability across hearts

Every consequence is evaluated with the FOM, i.e. we ask what would actually
happen to this synthetic heart if the GP's recommendation were used.

Outcome categories for Decision 2 (one per heart and GP fit):
  agree                  same preferred delay, or both find no acceptable delay
  different_equal_cost   different delays with identical FOM cost (inconsequential)
  suboptimal             GP delay is FOM-acceptable but has higher FOM cost
  unacceptable           GP delay violates a FOM constraint
  missed_option          FOM has an acceptable delay; GP says none exists
The last three are CONSEQUENTIAL disagreements.
"""

import numpy as np

from p14_pacing_policies import evaluate_nominal, evaluate_robust

COST_TOLERANCE = 1e-12   # numerical tolerance only; not a scientific threshold

CATEGORIES = ("agree", "different_equal_cost", "suboptimal", "unacceptable", "missed_option")
CONSEQUENTIAL = ("suboptimal", "unacceptable", "missed_option")


def decide(intervals_ms, policy):
    """Apply Decisions 1 and 2 to one AV sequence."""
    return evaluate_nominal(intervals_ms, policy["delays_ms"],
                            policy["maximum_pacing_fraction"],
                            policy["maximum_mean_activation_ms"],
                            policy["pacing_weight"], policy["activation_reference_ms"])


def compare_case(fom_ms, gp_ms, policy):
    """Return accuracy, both decisions, the category and its FOM-evaluated consequence."""
    fom_ms = np.asarray(fom_ms, dtype=float)
    gp_ms = np.asarray(gp_ms, dtype=float)
    delays = list(policy["delays_ms"])
    error = gp_ms - fom_ms
    fom = decide(fom_ms, policy)
    gp = decide(gp_ms, policy)
    d_fom, d_gp = fom["selected_delay_ms"], gp["selected_delay_ms"]
    fom_has, gp_has = not np.isnan(d_fom), not np.isnan(d_gp)

    row = {
        "mae_ms": float(np.mean(np.abs(error))),
        "rmse_ms": float(np.sqrt(np.mean(error ** 2))),
        "max_abs_error_ms": float(np.max(np.abs(error))),
        "mean_error_ms": float(np.mean(error)),
        "fom_av_mean_ms": float(fom_ms.mean()), "fom_av_sd_ms": float(fom_ms.std()),
        "fom_preferred_ms": d_fom if fom_has else "",
        "gp_preferred_ms": d_gp if gp_has else "",
        "fom_acceptable_count": int(fom["acceptable"].sum()),
        "gp_acceptable_count": int(gp["acceptable"].sum()),
        "acceptability_mismatches": int(np.count_nonzero(fom["acceptable"] != gp["acceptable"])),
        "delay_difference_ms": abs(d_gp - d_fom) if (fom_has and gp_has) else "",
        "cost_regret": "", "pacing_change_pct": "", "activation_change_ms": "",
        "pacing_excess_pct": "", "activation_excess_ms": "",
    }

    if gp_has:
        j = delays.index(d_gp)
        p_at_gp = float(fom["paced_fractions"][j])
        a_at_gp = float(fom["mean_activation_ms"][j])
        gp_choice_ok = bool(fom["acceptable"][j])
        row["fom_pacing_at_gp_choice_pct"] = 100.0 * p_at_gp
        row["fom_activation_at_gp_choice_ms"] = a_at_gp
        if not gp_choice_ok:
            row["pacing_excess_pct"] = max(0.0, 100.0 * (p_at_gp - policy["maximum_pacing_fraction"]))
            row["activation_excess_ms"] = max(0.0, a_at_gp - policy["maximum_mean_activation_ms"])
    else:
        gp_choice_ok = None
        row["fom_pacing_at_gp_choice_pct"] = ""
        row["fom_activation_at_gp_choice_ms"] = ""

    if fom_has and gp_has:
        i, j = delays.index(d_fom), delays.index(d_gp)
        row["pacing_change_pct"] = 100.0 * float(fom["paced_fractions"][j] - fom["paced_fractions"][i])
        row["activation_change_ms"] = float(fom["mean_activation_ms"][j] - fom["mean_activation_ms"][i])
        if gp_choice_ok:
            row["cost_regret"] = max(0.0, float(fom["costs"][j] - fom["costs"][i]))

    # Category (exactly one applies).
    if not fom_has and not gp_has:
        category = "agree"
    elif gp_has and not gp_choice_ok:
        category = "unacceptable"          # includes GP-feasible / FOM-infeasible hearts
    elif fom_has and not gp_has:
        category = "missed_option"
    elif d_fom == d_gp:
        category = "agree"
    elif row["cost_regret"] > COST_TOLERANCE:
        category = "suboptimal"
    else:
        category = "different_equal_cost"
    row["category"] = category
    row["consequential"] = int(category in CONSEQUENTIAL)
    row["decision_disagreement"] = int(category != "agree")

    # Per-delay detail for later analysis (17 delays x 4 quantities x 2 models).
    for k, d in enumerate(delays):
        label = f"{d:g}"
        row[f"fom_P_{label}"] = float(fom["paced_fractions"][k])
        row[f"gp_P_{label}"] = float(gp["paced_fractions"][k])
        row[f"fom_A_{label}"] = float(fom["mean_activation_ms"][k])
        row[f"gp_A_{label}"] = float(gp["mean_activation_ms"][k])
        row[f"fom_ok_{label}"] = int(fom["acceptable"][k])
        row[f"gp_ok_{label}"] = int(gp["acceptable"][k])
    return row, fom, gp


def compare_robust(fom_acceptable, fom_costs, gp_acceptable, gp_costs, delays_ms):
    """Decision 3 for one GP fit across all evaluation hearts.

    Arrays have shape [heart, delay]. The same hearts are used for both models.
    """
    delays = list(delays_ms)
    fom = evaluate_robust(fom_acceptable, fom_costs, delays)
    gp = evaluate_robust(gp_acceptable, gp_costs, delays)
    i, j = delays.index(fom["selected_delay_ms"]), delays.index(gp["selected_delay_ms"])
    p_fom = fom["probability_of_acceptability"]
    p_gp = gp["probability_of_acceptability"]
    return {
        "fom_robust_ms": fom["selected_delay_ms"], "gp_robust_ms": gp["selected_delay_ms"],
        "robust_disagreement": int(i != j),
        "fom_probability_at_fom_choice": float(p_fom[i]),
        "fom_probability_at_gp_choice": float(p_fom[j]),
        "probability_regret": float(p_fom[i] - p_fom[j]),
        "gp_claimed_probability_at_gp_choice": float(p_gp[j]),
        "gp_overstatement": float(p_gp[j] - p_fom[j]),
        "max_abs_probability_error": float(np.max(np.abs(p_gp - p_fom))),
        "fom_choice_index": i, "gp_choice_index": j,
        "fom_probabilities": p_fom, "gp_probabilities": p_gp,
    }
