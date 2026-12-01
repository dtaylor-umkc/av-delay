"""Collect a dataset of accepted Version 05 hearts in parallel.

Candidates are generated in a fixed, seeded order. Workers integrate them in
parallel; accepted hearts are kept in candidate order, so the result does not
depend on which worker finishes first. Every attempt is recorded, including
rejections, for the audit trail.
"""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from p20_fom_heart import get_heart
from p21_population_sampling import sample_population


def _evaluate(task):
    candidate, cache_directory = task
    return get_heart(candidate["alpha_v"], candidate["coupling"], cache_directory)


def collect_hearts(count, damping_bounds, coupling_bounds, seed, cache_directory,
                   workers=6, candidate_factor=1.5, progress=print):
    """Return (first `count` accepted records, list of all attempts)."""
    candidates = sample_population(int(count * candidate_factor) + workers,
                                   damping_bounds, coupling_bounds, seed)
    accepted, attempted = [], []
    started = perf_counter()
    batch_size = 4 * workers   # larger batches keep all workers busy

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(candidates), batch_size):
            batch = candidates[offset:offset + batch_size]
            tasks = [(c, str(cache_directory)) for c in batch]
            for record in pool.map(_evaluate, tasks):
                attempted.append({k: record[k] for k in (
                    "alpha_v", "coupling", "status", "invalid_cycles",
                    "rhs_evaluations", "runtime_seconds")})
                if record["status"] == "accepted" and len(accepted) < count:
                    accepted.append(record)
            progress(f"    FOM: {len(accepted)}/{count} accepted, {len(attempted)} attempted, "
                     f"elapsed {perf_counter() - started:,.0f}s")
            if len(accepted) >= count:
                return accepted, attempted

    raise RuntimeError(f"Only {len(accepted)} of {count} hearts accepted after "
                       f"{len(attempted)} candidates (seed={seed}). Review the population.")
