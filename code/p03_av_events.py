# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 15:48:22 2026

@author: dtmsa
"""


"""
Detect upward zero crossings in the atrial-ventricular model.

This module identifies event times only.
It does not calculate AV intervals.
"""

from p01_av_model import ModelParameters
from p02_av_solver import solve_av_model


# ------------------------------------------------------------
# EVENT DEFINITIONS
# ------------------------------------------------------------

def atrial_upward_crossing(t, state, parameters):
    """
    Return atrial position for zero-crossing detection.
    """

    x_a = state[0]

    return x_a


def ventricular_upward_crossing(t, state, parameters):
    """
    Return ventricular position for zero-crossing detection.
    """

    x_v = state[2]

    return x_v


# Configure how SciPy detects the events.
#
# direction = 1:
#     Detect negative-to-positive crossings only.
#
# terminal = False:
#     Continue integration after detecting an event.

atrial_upward_crossing.direction = 1
atrial_upward_crossing.terminal = False

ventricular_upward_crossing.direction = 1
ventricular_upward_crossing.terminal = False


# ------------------------------------------------------------
# BASIC EVENT-DETECTION TEST
# ------------------------------------------------------------

if __name__ == "__main__":

    parameters = ModelParameters()

    initial_state = [0.1, 0.1, -0.1, 0.1]

    # Use the same numerical solver as before.
    #
    # The only difference is that we now request
    # detection of atrial and ventricular crossings.

    solution = solve_av_model(
        parameters=parameters,
        initial_state=initial_state,
        events=[
            atrial_upward_crossing,
            ventricular_upward_crossing
        ]
    )

    print()
    print("Atrial-ventricular upward zero crossings")
    print("----------------------------------------")

    print(f"Solver successful: {solution.success}")
    print(f"Final recorded time: {solution.t[-1]:.6f}")

    # SciPy stores event times in solution.t_events.
    #
    # Index 0 corresponds to our first event function.
    # Index 1 corresponds to our second event function.

    atrial_times = solution.t_events[0]
    ventricular_times = solution.t_events[1]

    print()
    print(f"Atrial upward crossings:      {len(atrial_times)}")
    print(f"Ventricular upward crossings: {len(ventricular_times)}")

    # Display the first five events of each type.

    print()
    print("First five atrial crossing times:")

    for crossing_time in atrial_times[:5]:
        print(f"  {crossing_time:.8f}")

    print()
    print("First five ventricular crossing times:")

    for crossing_time in ventricular_times[:5]:
        print(f"  {crossing_time:.8f}")
