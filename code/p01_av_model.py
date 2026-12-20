# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 12:39:41 2026

@author: dtmsa
"""


from dataclasses import dataclass


# ------------------------------------------------------------
# MODEL PARAMETERS
# ------------------------------------------------------------

@dataclass
class ModelParameters:
    """
    Parameters defining the coupled modified Van der Pol model.

    The default values are taken from our previous experiment.
    """

    alpha_a: float = 2.0
    alpha_v: float = 2.3
    coupling: float = 0.3

    v1: float = -0.2
    v2: float = 0.2

    d: float = 1.0
    e: float = 3.0


# ------------------------------------------------------------
# DIFFERENTIAL EQUATIONS
# ------------------------------------------------------------

def fom_derivatives(t, state, parameters):
    """
    Calculate the derivatives of the four FOM state variables.

    Parameters
    ----------
    t : float
        Current simulation time.

    state : array-like
        Current state in the following order:

            [x_a, v_a, x_v, v_v]

    parameters : ModelParameters
        Parameters defining the model.

    Returns
    -------
    list of float
        Derivatives in the same order as the state variables:

            [dx_a/dt, dv_a/dt, dx_v/dt, dv_v/dt]
    """

    # Extract the four state variables.

    x_a, v_a, x_v, v_v = state

    # Extract the model parameters.

    alpha_a = parameters.alpha_a
    alpha_v = parameters.alpha_v
    coupling = parameters.coupling

    v1 = parameters.v1
    v2 = parameters.v2

    d = parameters.d
    e = parameters.e

    # --------------------------------------------------------
    # ATRIAL OSCILLATOR
    # --------------------------------------------------------

    # The derivative of position is velocity.

    dx_a_dt = v_a

    # Modified Van der Pol damping term.

    atrial_damping = (
        -alpha_a
        * (x_a - v1)
        * (x_a - v2)
        * v_a
    )

    # Nonlinear restoring-force term.

    atrial_restoring = (
        -x_a
        * (x_a + d)
        * (x_a + e)
        / (d * e)
    )

    # Total atrial acceleration.

    dv_a_dt = atrial_damping + atrial_restoring

    # --------------------------------------------------------
    # VENTRICULAR OSCILLATOR
    # --------------------------------------------------------

    dx_v_dt = v_v

    ventricular_damping = (
        -alpha_v
        * (x_v - v1)
        * (x_v - v2)
        * v_v
    )

    ventricular_restoring = (
        -x_v
        * (x_v + d)
        * (x_v + e)
        / (d * e)
    )

    # Coupling from the atrial oscillator.

    ventricular_coupling = coupling * (x_a - x_v)

    # Total ventricular acceleration.

    dv_v_dt = (
        ventricular_damping
        + ventricular_restoring
        + ventricular_coupling
    )

    # Return derivatives in the same order as the input state.

    return [
        dx_a_dt,
        dv_a_dt,
        dx_v_dt,
        dv_v_dt
    ]


# ------------------------------------------------------------
# BASIC VERIFICATION
# ------------------------------------------------------------

if __name__ == "__main__":

    # Create a parameter object using the default values.

    parameters = ModelParameters()

    # Initial state used in our previous experiment.

    initial_state = [0.1, 0.1, -0.1, 0.1]

    # Evaluate the derivatives at simulation time zero.

    derivatives = fom_derivatives(
        t=0.0,
        state=initial_state,
        parameters=parameters
    )

    # Display the results.

    variable_names = [
        "dx_a/dt",
        "dv_a/dt",
        "dx_v/dt",
        "dv_v/dt"
    ]

    print("FOM derivative verification")
    print("---------------------------")

    for name, value in zip(variable_names, derivatives):
        print(f"{name:10s} = {value: .8f}")
