"""Fixed-delay synthetic pacing decisions with two competing measured outcomes.

All inputs are intrinsic AV intervals in milliseconds. For delay d, a beat is
paced when AV>d, and its ventricular activation delay is min(AV,d).

No clinical threshold is asserted. Settings are declared in p13 and the notebook.
"""
import numpy as np


def evaluate_nominal(intervals_ms, delays_ms, maximum_pacing_fraction,
                     maximum_mean_activation_ms, pacing_weight=0.5,
                     activation_reference_ms=200.0):
    """Compute two objectives, feasibility, weighted cost and preferred delay.

    Weight of activation cost is (1-pacing_weight). Ties choose shorter delay.
    An infeasible case has no preferred delay (NaN).
    """
    av = np.asarray(intervals_ms, dtype=float)
    delays = np.asarray(delays_ms, dtype=float)
    if av.ndim != 1 or not av.size or not np.isfinite(av).all():
        raise ValueError('AV intervals must be a finite, nonempty vector')
    if delays.ndim != 1 or not delays.size or not np.isfinite(delays).all():
        raise ValueError('Candidate delays must be a finite, nonempty vector')
    if not (0 <= pacing_weight <= 1) or activation_reference_ms <= 0:
        raise ValueError('Invalid weights or activation reference')
    paced = av[None, :] > delays[:, None]
    burden = paced.mean(axis=1)
    mean_activation = np.minimum(av[None, :], delays[:, None]).mean(axis=1)
    feasible = ((burden <= maximum_pacing_fraction) &
                (mean_activation <= maximum_mean_activation_ms))
    cost = (pacing_weight * burden +
            (1-pacing_weight) * mean_activation / activation_reference_ms)
    selected = float('nan')
    if feasible.any():
        feasible_indices = np.flatnonzero(feasible)
        # np.argmin preserves the first candidate on exact ties; sort delays.
        best = min(feasible_indices, key=lambda j: (cost[j], delays[j]))
        selected = float(delays[best])
    return {'paced_fractions': burden, 'mean_activation_ms': mean_activation,
            'acceptable': feasible, 'costs': cost,
            'selected_delay_ms': selected}


def evaluate_robust(acceptable_by_heart, costs_by_heart, delays_ms):
    """Choose delay with greatest MC acceptability probability.

    Tie-break by lowest expected combined cost, then shortest delay. Every
    candidate has a selection (even when all probabilities are zero); this
    avoids silently turning a probability-ranking task into a cutoff task.
    """
    acceptable = np.asarray(acceptable_by_heart, dtype=bool)
    costs = np.asarray(costs_by_heart, dtype=float)
    delays = np.asarray(delays_ms, dtype=float)
    if (acceptable.ndim != 2 or acceptable.shape != costs.shape or
            acceptable.shape[1] != len(delays) or not acceptable.shape[0] or
            not np.isfinite(costs).all()):
        raise ValueError('Expected finite [heart, delay] arrays')
    probability = acceptable.mean(axis=0)
    expected_cost = costs.mean(axis=0)
    best = min(range(len(delays)),
               key=lambda j: (-probability[j], expected_cost[j], delays[j]))
    return {'probability_of_acceptability': probability,
            'expected_cost': expected_cost,
            'selected_delay_ms': float(delays[best]),
            'selected_probability': float(probability[best])}


def decisions_disagree(first, second):
    if np.isnan(first) and np.isnan(second):
        return False
    if np.isnan(first) or np.isnan(second):
        return True
    return bool(first != second)


def selection_regret(fom_costs, fom_acceptable, delays_ms, fom_selected, gp_selected):
    """FOM cost regret only if both choices are FOM-feasible.

    Return NaN otherwise; separately report GP choice violating FOM criteria.
    """
    if np.isnan(fom_selected) or np.isnan(gp_selected):
        return float('nan')
    delays = np.asarray(delays_ms)
    a = np.flatnonzero(delays == fom_selected)
    b = np.flatnonzero(delays == gp_selected)
    if not len(a) or not len(b) or not fom_acceptable[b[0]]:
        return float('nan')
    return max(0.0, float(fom_costs[b[0]] - fom_costs[a[0]]))
