# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 15:37:36 2026

@author: dtmsa
"""


from scipy.integrate import solve_ivp

from p01_av_model import ModelParameters, fom_derivatives


# ------------------------------------------------------------
# NUMERICAL INTEGRATION
# ------------------------------------------------------------

def solve_av_model(
    parameters,
    initial_state,
    start_time=0.0,
    end_time=240.0,
    relative_tolerance=1e-8,
    absolute_tolerance=1e-10,
    maximum_step=0.04,
    events=None
):
    """
    Numerically integrate the atrial-ventricular model.

    Parameters
    ----------
    parameters : ModelParameters
        Parameters defining the differential equations.

    initial_state : list of float
        Initial values of the four state variables:

            [x_a, v_a, x_v, v_v]

    start_time : float
        Time at which integration begins.

    end_time : float
        Time at which integration ends.

    relative_tolerance : float
        Relative error tolerance requested from the solver.

    absolute_tolerance : float
        Absolute error tolerance requested from the solver.

    maximum_step : float
        Maximum time increment permitted for one solver step.

    Returns
    -------
    scipy.integrate.OdeResult
        The result returned by SciPy's solve_ivp.

        Important attributes include:

            success : whether integration succeeded
            message : solver termination message
            t       : recorded time values
            y       : calculated state values
            nfev    : derivative-function evaluations
            njev    : Jacobian evaluations
            nlu     : LU decompositions
    """

    # The solver integrates the model from start_time to end_time.

    time_interval = (start_time, end_time)

    # Call SciPy's numerical integration routine.
    #
    # The function fom_derivatives was defined in av_model.py.
    #
    # The args argument passes our model parameters to that
    # function whenever the solver evaluates the derivatives.

    solution = solve_ivp(
        fun=fom_derivatives,
        t_span=time_interval,
        y0=initial_state,
        args=(parameters,),
        method="BDF",
        rtol=relative_tolerance,
        atol=absolute_tolerance,
        max_step=maximum_step,
        events=events
    )

    return solution


# ------------------------------------------------------------
# BASIC SOLVER VERIFICATION
# ------------------------------------------------------------

if __name__ == "__main__":

    # Use the default parameters from av_model.py.

    parameters = ModelParameters()

    # Use the initial state from our previous experiment.

    initial_state = [0.1, 0.1, -0.1, 0.1]

    # Integrate the model.

    solution = solve_av_model(
        parameters=parameters,
        initial_state=initial_state
    )

    # --------------------------------------------------------
    # DISPLAY SOLVER STATUS
    # --------------------------------------------------------

    print()
    print("Atrial-ventricular model integration")
    print("------------------------------------")

    print(f"Solver successful: {solution.success}")
    print(f"Solver message:    {solution.message}")

    print()
    print("Integration interval")
    print("--------------------")

    print(f"Starting time: {solution.t[0]:.6f}")
    print(f"Final time:    {solution.t[-1]:.6f}")

    # --------------------------------------------------------
    # DISPLAY SOLVER DIAGNOSTICS
    # --------------------------------------------------------

    print()
    print("Solver diagnostics")
    print("------------------")

    # Each successful solver step adds a new recorded time.
    # Therefore, the number of recorded steps is len(t) - 1.

    number_of_steps = len(solution.t) - 1

    print(f"Recorded solver steps: {number_of_steps}")
    print(f"Derivative evaluations: {solution.nfev}")
    print(f"Jacobian evaluations:   {solution.njev}")
    print(f"LU decompositions:      {solution.nlu}")

    # --------------------------------------------------------
    # DISPLAY FINAL STATE
    # --------------------------------------------------------

    print()
    print("Final state variables")
    print("---------------------")

    variable_names = [
        "x_a",
        "v_a",
        "x_v",
        "v_v"
    ]

    # The final column of solution.y contains the final state.
    #
    # solution.y has four rows, one for each state variable.

    final_state = solution.y[:, -1]

    for name, value in zip(variable_names, final_state):
        print(f"{name:5s} = {value: .8f}")
