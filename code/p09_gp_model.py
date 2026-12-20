"""Train a Gaussian process to predict sequences of AV intervals.

Each training row represents one FOM configuration:
    inputs:  [ventricular damping, coupling]
    outputs: [AV interval 1, AV interval 2, ..., AV interval N] in ms

This module does not generate FOM data or make pacing decisions.
"""

import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------
# TRAIN A GP SURROGATE
# ------------------------------------------------------------

def train_gp(configurations, av_intervals, random_seed=12345, optimizer_restarts=0):
    """Fit one multi-output GP using a shared kernel for all AV intervals.

    configurations: array-like, shape (number_of_runs, 2)
        Column 0: ventricular damping; column 1: coupling.

    av_intervals: array-like, shape (number_of_runs, number_of_intervals)
        Every row must contain the same number of valid AV intervals.

    optimizer_restarts: extra hyperparameter optimizations from random
        starting points (added in V05; the default 0 reproduces V04 exactly).
        The fit with the highest log marginal likelihood is kept.

    Returns a dictionary containing the fitted scaler and GP model.
    """

    # Convert input lists to NumPy arrays so their shapes can be checked.
    x = np.asarray(configurations, dtype=float)
    y = np.asarray(av_intervals, dtype=float)

    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("configurations must have two columns: damping, coupling")

    if y.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("av_intervals must have one row per configuration")

    if x.shape[0] < 2 or y.shape[1] < 1:
        raise ValueError("At least two configurations and one interval are required")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training inputs and AV intervals must all be finite")

    # Damping spans 1..500 and is sampled at logarithmically separated levels.
    # Using log(damping) makes equal multiplicative changes comparable.
    # Coupling remains in its original units. Transform training and prediction
    # inputs identically, and fit the scaler ONLY on training configurations.
    if np.any(x[:, 0] <= 0):
        raise ValueError('Damping must be positive for log transformation')
    x = x.copy()
    x[:, 0] = np.log(x[:, 0])

    # Scale each input column using ONLY the training configurations.
    # This avoids one input dominating simply because of its units.
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    # The kernel measures similarity between parameter configurations.
    # Its length scales and amplitude are fitted from the training data.
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=[1.0, 1.0],
        length_scale_bounds=(1e-3, 1e3)
    )

    # One fitted kernel is shared across all interval positions.
    # The GP learns a separate predictive mean for each output column.
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,
        normalize_y=True,
        n_restarts_optimizer=optimizer_restarts,
        random_state=random_seed
    )

    gp.fit(x_scaled, y)

    return {"scaler": scaler, "gp": gp, "interval_count": y.shape[1]}


# ------------------------------------------------------------
# PREDICT AV INTERVALS FOR NEW CONFIGURATIONS
# ------------------------------------------------------------

def predict_av_intervals(trained_model, configurations):
    """Predict AV intervals in milliseconds for held-out configurations."""

    x = np.asarray(configurations, dtype=float)

    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("configurations must have two columns: damping, coupling")

    if not np.isfinite(x).all():
        raise ValueError("Prediction inputs must all be finite")

    if np.any(x[:, 0] <= 0):
        raise ValueError('Damping must be positive for log transformation')
    x = x.copy()
    x[:, 0] = np.log(x[:, 0])
    # Reuse the TRAINING scaler. Never refit it on held-out data.
    x_scaled = trained_model["scaler"].transform(x)

    # Rows correspond to configurations; columns to AV intervals.
    predictions = trained_model["gp"].predict(x_scaled)

    return predictions


# ------------------------------------------------------------
# SMALL EXECUTABLE CHECK (SYNTHETIC VALUES, NOT FOM RESULTS)
# ------------------------------------------------------------

if __name__ == "__main__":

    # This tiny demonstration tests the GP interface only.
    # These intervals are made-up arithmetic values, not model output.
    training_parameters = [
        [1.0, 0.20], [1.0, 0.40],
        [2.0, 0.20], [2.0, 0.40],
        [3.0, 0.20], [3.0, 0.40],
        [4.0, 0.20], [4.0, 0.40]
    ]

    training_intervals = []

    for damping, coupling in training_parameters:
        first = 150.0 + 3.0 * np.sin(damping) + 10.0 * coupling
        training_intervals.append([first, first + 1.0, first + 2.0])

    model = train_gp(training_parameters, training_intervals)

    test_parameters = [[1.5, 0.30], [3.5, 0.30]]
    predicted = predict_av_intervals(model, test_parameters)

    print("Gaussian process training and prediction")
    print("----------------------------------------")
    print(f"Training configurations: {len(training_parameters)}")
    print(f"AV intervals per configuration: {model['interval_count']}")
    print(f"Prediction array shape: {predicted.shape}")
    print(f"Fitted kernel: {model['gp'].kernel_}")
    print()
    print("Predictions for two example configurations (ms):")

    for parameters, intervals in zip(test_parameters, predicted):
        print(f"  damping={parameters[0]:.1f}, coupling={parameters[1]:.2f}: "
              f"{np.round(intervals, 4)}")
