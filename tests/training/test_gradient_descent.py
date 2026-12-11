"""Tests for the AGD gradient descent training (training/gradient_descent.py)."""

import numpy as np
import pytest

from gausspyplus.training.gradient_descent import (
    GradientDescent,
    compare_parameters,
    count_ones_in_row,
    objective_function,
    single_training_example,
    train,
)
from tests.helpers import SerialPool, make_training_set_dict

# regularization strengths of the first AGD phase on the synthetic training
# set: components are recovered perfectly at 2.0, found but too broad to
# count as a match at 7.0
ALPHA_RECOVERING = 2.0
ALPHA_OVERBROAD = 7.0
# minima of the quadratic stub objective used to test the descent mechanics
ALPHA_MINIMUM_1 = 2.5
ALPHA_MINIMUM_2 = 1.5
ALPHA_TOLERANCE = 0.1  # window-mean estimate of the minimum of the stub objective
# accuracy of a training set in which one of two truth components is matched
ACCURACY_TWO_THIRDS = 2.0 / 3.0


def _example_kwargs(training_set, alpha, j, phase="one"):
    """Keyword-argument bundle as constructed by objective_function for one spectrum."""
    length = len(training_set["data_list"][0])
    errors = [np.ones(length) * error for error in training_set["error"]]
    return {
        "j": j,
        "vel": training_set["x_values"],
        "data": training_set["data_list"],
        "errors": errors,
        "alpha1": alpha,
        "alpha2": None,
        "plot": False,
        "verbose": False,
        "SNR_thresh": 5.0,
        "SNR2_thresh": 0.0,
        "phase": phase,
        "amps": training_set["amplitudes"],
        "FWHMs": training_set["fwhms"],
        "means": training_set["means"],
        "training_data": training_set,
    }


def _objective_arguments(training_set, alpha, phase="one"):
    """Arguments as passed by the train loop to the objective function."""
    length = len(training_set["data_list"][0])
    return {
        "alpha1": alpha,
        "alpha2": None,
        "training_data": training_set,
        "phase": phase,
        "data": training_set["data_list"],
        "errors": [np.ones(length) * error for error in training_set["error"]],
        "means": training_set["means"],
        "vel": training_set["x_values"],
        "FWHMs": training_set["fwhms"],
        "amps": training_set["amplitudes"],
        "SNR_thresh": 5.0,
        "SNR2_thresh": 0.0,
    }


def test_count_ones_in_row():
    """Each element counts the length of the run of ones ending at it."""
    np.testing.assert_array_equal(count_ones_in_row([0, 1, 1, 1, 0, 1]), [0, 1, 2, 3, 0, 1])
    # runs of '1's that reach back to the first element of the array are counted correctly
    np.testing.assert_array_equal(count_ones_in_row([0, 1, 1]), [0, 1, 2])
    np.testing.assert_array_equal(count_ones_in_row([0, 1]), [0, 1])


def test_count_ones_in_row_edge_cases():
    """All-zero arrays count zero everywhere; an empty array stays empty."""
    np.testing.assert_array_equal(count_ones_in_row([0, 0, 0]), [0, 0, 0])
    np.testing.assert_array_equal(count_ones_in_row([]), [])


def test_count_ones_in_row_leading_ones():
    """A run of ones starting at the first element counts correctly regardless of the array tail."""
    # the first element is its own run: a single leading '1' counts as 1, regardless of the array tail
    np.testing.assert_array_equal(count_ones_in_row([1, 0, 0, 1]), [1, 0, 0, 1])
    np.testing.assert_array_equal(count_ones_in_row([1]), [1])
    np.testing.assert_array_equal(count_ones_in_row([1, 1]), [1, 2])


def test_compare_parameters_correct_match():
    """Guess components matching the true components within the tolerances count towards the accuracy."""
    # guess parameters identical to the true parameters
    assert compare_parameters([1, 10, 50], [1, 10, 50]) == (1.0, 1, 1)
    # two guesses and two true components that match with swapped mean positions
    assert compare_parameters([1, 1, 10, 10, 80, 50], [1, 1, 10, 10, 50, 80]) == (2.0, 2, 2)


def test_compare_parameters_no_match():
    """Mean, FWHM or amplitude outside the tolerance leaves a component unmatched."""
    # mean position too far away (more than 1 sigma)
    assert compare_parameters([1, 10, 60], [1, 10, 50]) == (0.0, 1, 1)
    # FWHM outside the allowed range (0.3 x - 2.5 x the true FWHM)
    assert compare_parameters([1, 30, 50], [1, 10, 50]) == (0.0, 1, 1)
    # non-positive amplitude guesses are never matched
    assert compare_parameters([0, 10, 50], [1, 10, 50]) == (0.0, 1, 1)


def test_compare_parameters_unique_matches():
    """A true component is matched at most once; duplicate guesses count only once."""
    # a true component can only be matched by a single guess component
    # (two identical guesses for the same true component count only once)
    assert compare_parameters([1, 1, 10, 10, 50, 50], [1, 1, 10, 10, 50, 80]) == (1.0, 2, 2)


def test_gradient_descent_bookkeeping():
    """The traces are pre-allocated with one slot per iteration and start NaN; the convergence iteration is unset."""
    gd = GradientDescent(iterations=3)
    assert gd.alpha1_trace.shape == (4,)
    assert gd.alpha2_trace.shape == (4,)
    assert gd.accuracy_trace.shape == (3,)
    assert gd.D_alpha1_trace.shape == (3,)
    assert gd.D_alpha2_trace.shape == (3,)
    assert np.isnan(gd.iter_of_convergence)
    assert np.all(np.isnan(gd.alpha1_trace))


def test_single_training_example_recovers_component():
    """AGD with a suitable alpha finds the true component of every spectrum."""
    training_set = make_training_set_dict()
    results = [single_training_example(_example_kwargs(training_set, ALPHA_RECOVERING, j)) for j in range(2)]
    assert results == [(1.0, 1, 1), (1.0, 1, 1)]


def test_single_training_example_overbroad_guess():
    """An overly strong regularization yields guesses too broad to count as matches."""
    training_set = make_training_set_dict()
    results = [single_training_example(_example_kwargs(training_set, ALPHA_OVERBROAD, j)) for j in range(2)]
    assert results == [(0.0, 1, 1), (0.0, 1, 1)]


def test_objective_function_perfect_accuracy(monkeypatch):
    """All components matched: the objective value is -log(1) = 0."""
    monkeypatch.setattr("gausspyplus.training.gradient_descent.multiprocessing.Pool", SerialPool)
    training_set = make_training_set_dict()
    obj = objective_function(**_objective_arguments(training_set, ALPHA_RECOVERING))
    assert obj == pytest.approx(0.0, abs=1e-12)


def test_objective_function_perfect_accuracy_pool():
    """All components matched through a real process pool: the workers
    receive their training examples as pickled arguments, so the objective
    value matches the serial computation.

    Skipped where the operating system denies the semaphores the pool needs.
    """
    training_set = make_training_set_dict()
    try:
        obj = objective_function(**_objective_arguments(training_set, ALPHA_RECOVERING))
    except PermissionError:
        pytest.skip("process pools are unavailable in this environment")
    assert obj == pytest.approx(0.0, abs=1e-12)


def test_objective_function_partial_accuracy(monkeypatch):
    """One of two truth components matched: the objective value is -log(2/3).

    The second spectrum is replaced by pure noise, so its known truth
    component has no counterpart in the data and is never matched.
    """
    monkeypatch.setattr("gausspyplus.training.gradient_descent.multiprocessing.Pool", SerialPool)
    training_set = make_training_set_dict()
    n_channels = len(training_set["data_list"][0])
    rng = np.random.default_rng(99)
    training_set["data_list"][1] = 0.05 * rng.normal(size=n_channels)
    obj = objective_function(**_objective_arguments(training_set, ALPHA_RECOVERING))
    assert obj == pytest.approx(-np.log(ACCURACY_TWO_THIRDS), rel=1e-12)


def test_objective_function_no_match_is_infinite(monkeypatch):
    """Nothing matched: accuracy is zero and the objective value is infinite."""
    monkeypatch.setattr("gausspyplus.training.gradient_descent.multiprocessing.Pool", SerialPool)
    training_set = make_training_set_dict()
    with np.errstate(divide="ignore"):
        obj = objective_function(**_objective_arguments(training_set, ALPHA_OVERBROAD))
    assert np.isinf(obj)


def test_train_phase_validation():
    """Two-phase training requires alpha2_initial; one-phase training forbids it."""
    training_set = make_training_set_dict()

    def stub_objective(alpha1, alpha2, training_data, **kwargs):
        return 0.0

    assert (
        train(objective_function=stub_objective, training_data=training_set, alpha1_initial=3.0, phase="two") is None
    )
    assert (
        train(
            objective_function=stub_objective,
            training_data=training_set,
            alpha1_initial=3.0,
            alpha2_initial=6.0,
            phase="one",
        )
        is None
    )


def test_train_recovers_minimum_of_quadratic_objective():
    """Descent with momentum finds the minimum of a quadratic objective."""

    def quadratic_objective(alpha1, alpha2, training_data, **kwargs):
        return (alpha1 - ALPHA_MINIMUM_1) ** 2 + (alpha2 - ALPHA_MINIMUM_2) ** 2

    alpha1, alpha2, gd = train(
        objective_function=quadratic_objective,
        training_data=make_training_set_dict(),
        alpha1_initial=0.0,
        alpha2_initial=0.0,
        phase="two",
        learning_rate=0.3,
        eps=0.5,
        MAD=0.2,
        window_size=5,
        iterations=200,
        iterations_for_convergence=5,
    )
    assert alpha1 == pytest.approx(ALPHA_MINIMUM_1, abs=ALPHA_TOLERANCE)
    assert alpha2 == pytest.approx(ALPHA_MINIMUM_2, abs=ALPHA_TOLERANCE)
    # characterization test (deterministic function; any change here indicates
    # a bug, not dependency drift): convergence iteration recorded from the
    # current implementation on the reference stack
    assert gd.iter_of_convergence == 37
    # derivative estimates are recorded for every iteration; the trailing window
    # means only from the first tested iteration (2 x window_size + 1) onward
    assert np.all(np.isfinite(gd.D_alpha1_trace[: int(gd.iter_of_convergence) + 1]))
    assert np.all(np.isfinite(gd.D_alpha2_trace[: int(gd.iter_of_convergence) + 1]))
    assert np.all(np.isfinite(gd.alpha1means1[2 * 5 + 1 : int(gd.iter_of_convergence) + 1]))


def test_train_one_phase_returns_nan_alpha2():
    """One-phase training only optimizes alpha1; the returned alpha2 is NaN."""

    def quadratic_objective(alpha1, alpha2, training_data, **kwargs):
        return (alpha1 - ALPHA_MINIMUM_1) ** 2

    alpha1, alpha2, gd = train(
        objective_function=quadratic_objective,
        training_data=make_training_set_dict(),
        alpha1_initial=0.0,
        phase="one",
        learning_rate=0.3,
        eps=0.5,
        MAD=0.2,
        window_size=5,
        iterations=200,
        iterations_for_convergence=5,
    )
    assert alpha1 == pytest.approx(ALPHA_MINIMUM_1, abs=ALPHA_TOLERANCE)
    assert np.isnan(alpha2)
    assert not np.isnan(gd.iter_of_convergence)


def test_train_clamps_alpha_at_zero():
    """The regularization strength never becomes negative."""

    def linear_objective(alpha1, alpha2, training_data, **kwargs):
        return alpha1

    alpha1, _, gd = train(
        objective_function=linear_objective,
        training_data=make_training_set_dict(),
        alpha1_initial=0.5,
        phase="one",
        learning_rate=1.0,
        eps=0.5,
        MAD=0.2,
        window_size=5,
        iterations=40,
        iterations_for_convergence=5,
    )
    assert alpha1 == 0.0
    # the trace keeps the initial value and is clamped to zero for all
    # subsequent iterations
    filled = gd.alpha1_trace[~np.isnan(gd.alpha1_trace)]
    assert filled[0] == 0.5
    np.testing.assert_array_equal(filled[1:], 0.0)


def test_train_default_hyperparameters():
    """A flat objective leaves alpha unchanged and training converges on the defaults."""

    def flat_objective(alpha1, alpha2, training_data, **kwargs):
        return 0.0

    alpha1, alpha2, gd = train(
        objective_function=flat_objective,
        training_data=make_training_set_dict(),
        alpha1_initial=3.0,
        phase="one",
        window_size=2,
        iterations=20,
        iterations_for_convergence=2,
    )
    assert alpha1 == 3.0
    assert np.isnan(alpha2)
    # characterization test (deterministic function; any change here indicates
    # a bug, not dependency drift): convergence iteration recorded from the
    # current implementation on the reference stack
    assert gd.iter_of_convergence == 7


def test_train_with_real_objective_converges(monkeypatch):
    """End-to-end one-phase training on the synthetic set: a perfect and flat
    accuracy keeps alpha1 at its initial value and training converges."""
    monkeypatch.setattr("gausspyplus.training.gradient_descent.multiprocessing.Pool", SerialPool)
    alpha1, alpha2, gd = train(
        training_data=make_training_set_dict(),
        alpha1_initial=3.0,
        phase="one",
    )
    assert alpha1 == 3.0
    assert np.isnan(alpha2)
    # convergence testing starts after 2 x window_size iterations and requires
    # more than iterations_for_convergence stable iterations;
    # characterization test (deterministic function; any change here indicates
    # a bug, not dependency drift): value recorded from the current
    # implementation on the reference stack
    assert gd.iter_of_convergence == 31
