"""Atrial-rate variability for the Version 05 FOM.

The atrium's tempo is multiplied by a smooth, seeded factor

    rate(t) = 1 + amplitude * S(t),

where S(t) is a fixed sum of slow sinusoids scaled to root-mean-square 1.
Multiplying BOTH atrial derivatives by rate(t) is an exact time-warp of the
atrial oscillator: its waveform is unchanged, only its speed varies.

The SAME pattern (same seed) is used for every synthetic heart. Because the
coupling is one-way (atrium -> ventricle), every heart therefore sees the
same atrial beat times, and the GP target remains a deterministic function
of (alpha_V, K). This definition is identical to the one tested in the pilot
(p18_pilot_rate_variability.py, notebook Entry 32).

The ventricular equations and all model parameters in p01 are unchanged.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from p01_av_model import ModelParameters, fom_derivatives


# Values selected by the pilot's pre-specified rule (notebook Entry 32).
WOBBLE_AMPLITUDE = 0.005
WOBBLE_SEED = 20261120
WOBBLE_COMPONENTS = 5
WOBBLE_PERIOD_RANGE = (20.0, 150.0)   # time units, i.e. 2 s to 15 s


class RateWobble:
    """Smooth, seeded rate factor with RMS(S) = 1."""

    def __init__(self, amplitude=WOBBLE_AMPLITUDE, seed=WOBBLE_SEED,
                 components=WOBBLE_COMPONENTS, period_range=WOBBLE_PERIOD_RANGE):
        rng = np.random.default_rng(seed)
        periods = rng.uniform(*period_range, size=components)
        self.frequencies = [2.0 * math.pi / p for p in periods]
        self.phases = [float(x) for x in rng.uniform(0.0, 2.0 * math.pi, size=components)]
        # A sum of n unit-amplitude sinusoids has RMS sqrt(n/2).
        self.weight = math.sqrt(2.0 / components)
        self.amplitude = float(amplitude)

    def rate(self, t):
        s = sum(math.sin(w * t + p) for w, p in zip(self.frequencies, self.phases))
        return 1.0 + self.amplitude * self.weight * s

    def description(self):
        return {"amplitude_rms": self.amplitude,
                "angular_frequencies": self.frequencies,
                "phases": self.phases, "component_weight": self.weight}


@dataclass
class RateVaryingParameters(ModelParameters):
    """ModelParameters plus the atrial-rate pattern.

    Being a subclass, it can be passed to the unchanged p01 derivatives and
    p03 event functions, which only read the ModelParameters fields.
    """
    wobble: RateWobble = field(default_factory=RateWobble)


def rate_varying_derivatives(t, state, parameters):
    """p01 FOM derivatives with the two atrial equations time-warped."""
    derivatives = fom_derivatives(t, state, parameters)
    r = parameters.wobble.rate(t)
    derivatives[0] *= r
    derivatives[1] *= r
    return derivatives


if __name__ == "__main__":
    wobble = RateWobble()
    times = np.linspace(0.0, 2000.0, 20001)
    rates = np.array([wobble.rate(t) for t in times])
    print("Atrial-rate factor over 0-2000 time units")
    print(f"  amplitude (RMS): {wobble.amplitude}")
    print(f"  measured RMS of rate-1: {np.sqrt(np.mean((rates - 1) ** 2)):.5f}")
    print(f"  min/max rate factor: {rates.min():.4f} / {rates.max():.4f}")
    print(f"  approx. atrial rate range: {85.7 * rates.min():.1f}-{85.7 * rates.max():.1f} bpm")
