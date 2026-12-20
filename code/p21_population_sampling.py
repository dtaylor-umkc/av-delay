"""Sample the Version 05 synthetic-heart population.

Population (notebook Entry 33):
    alpha_V  log-uniform on [3, 30]   (continuous, not discrete levels)
    K        uniform     on [0.18, 0.32]
    drawn independently.

Hearts are independent random draws (not a Latin hypercube) because:
  1. the Monte Carlo probabilities, Wilson intervals and bootstrap intervals
     all assume independently sampled hearts;
  2. with a fixed seed, the first N hearts of a longer sample are exactly the
     N hearts of a shorter one, so the small run's hearts are the first hearts
     of the full run and are reused from the shared FOM cache, and nested
     GP training sets are genuine random samples.
Hearts failing the strict 1:1 test are rejected afterwards, so the analysed
population is this distribution CONDITIONAL on 1:1 conduction; the number of
rejections is recorded.
"""

import math
import random


def sample_population(count, damping_bounds, coupling_bounds, seed):
    """Return `count` reproducible, independent candidate hearts."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    low_alpha, high_alpha = map(float, damping_bounds)
    low_k, high_k = map(float, coupling_bounds)
    if not 0 < low_alpha < high_alpha or not low_k < high_k:
        raise ValueError("Invalid sampling bounds")

    rng = random.Random(seed)
    hearts = []
    for _ in range(count):
        log_alpha = rng.uniform(math.log(low_alpha), math.log(high_alpha))
        coupling = rng.uniform(low_k, high_k)
        hearts.append({"alpha_v": math.exp(log_alpha), "coupling": coupling})
    return hearts


if __name__ == "__main__":
    hearts = sample_population(10, (3.0, 30.0), (0.18, 0.32), seed=1)
    for heart in hearts:
        print(f"  alpha_V = {heart['alpha_v']:7.3f}   K = {heart['coupling']:.4f}")
    longer = sample_population(20, (3.0, 30.0), (0.18, 0.32), seed=1)
    print("First 10 of a 20-heart sample equal the 10-heart sample:", longer[:10] == hearts)
