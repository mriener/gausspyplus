"""Tests for the GaussPy training stage (training/training.py)."""

import logging
import sys

import numpy as np
import pytest

import gausspyplus.decomposition.gp as gp
from gausspyplus.definitions.checks import AttributeIsNoneException
from gausspyplus.training.training import GaussPyTraining
from tests.helpers import SerialPool, dump_pickle, make_training_set_dict

DEFAULT_ALPHA1_INITIAL = 3.0  # fallback applied when no initial guess is given
DEFAULT_ALPHA2_INITIAL = 6.0  # fallback applied when no initial guess is given

PY313_XFAIL = pytest.mark.xfail(
    sys.version_info >= (3, 13),
    reason="objective_function deletes a key from the frame-locals mapping, which is a "
    "read-only proxy since Python 3.13 (PEP 667), so training raises ValueError",
    strict=True,
)


@pytest.fixture
def path_to_training_set(tmp_path):
    """Pickled synthetic training set as written by the training-set generation stage.

    One directory level below tmp_path so that the logger (which writes next to
    the training set's parent directory) stays inside tmp_path.
    """
    directory = tmp_path / "gpy"
    directory.mkdir()
    path = directory / "cube-training_set-2_spectra.pickle"
    dump_pickle(make_training_set_dict(), path)
    return path


def make_training(path_to_training_set, two_phase=True):
    training = GaussPyTraining()
    training.path_to_training_set = path_to_training_set
    training.verbose = False
    training.log_output = False
    if not two_phase:
        training.two_phase_decomposition = False
    return training


def test_training_requires_path_to_training_set():
    """Calling the training stage without a training set path raises."""
    with pytest.raises(AttributeIsNoneException, match="path_to_training_set"):
        GaussPyTraining().training()


def test_training_two_phase(monkeypatch, path_to_training_set):
    """Training loads the pickle, applies the default initial guesses and threshold
    settings, and runs the decomposer in two-phase mode."""
    recorded = {}

    def fake_train(self, alpha1_initial=None, alpha2_initial=None, **kwargs):
        recorded["decomposer_settings"] = dict(self.p)
        recorded["alpha1_initial"] = alpha1_initial
        recorded["alpha2_initial"] = alpha2_initial
        recorded["logger"] = kwargs.get("logger")

    monkeypatch.setattr(gp.GaussianDecomposer, "train", fake_train)

    training = make_training(path_to_training_set, two_phase=True)
    training.snr_thresh = 4.5  # explicit threshold overrides the default snr value
    training.training()

    settings = recorded["decomposer_settings"]
    assert settings["phase"] == "two"
    assert settings["SNR_thresh"] == 4.5
    assert settings["SNR2_thresh"] == training.snr  # unset thresholds fall back to snr
    expected_spectra = make_training_set_dict()["data_list"]
    loaded_spectra = settings["training_data"]["data_list"]
    assert len(loaded_spectra) == len(expected_spectra)
    assert all(np.array_equal(a, b) for a, b in zip(loaded_spectra, expected_spectra))
    assert recorded["alpha1_initial"] == DEFAULT_ALPHA1_INITIAL
    assert recorded["alpha2_initial"] == DEFAULT_ALPHA2_INITIAL
    assert recorded["logger"] is False


def test_training_one_phase(monkeypatch, path_to_training_set):
    """One-phase training configures the decomposer accordingly and passes no
    initial guess for alpha2."""
    recorded = {}

    def fake_train(self, alpha1_initial=None, alpha2_initial=None, **kwargs):
        recorded["decomposer_settings"] = dict(self.p)
        recorded["alpha1_initial"] = alpha1_initial
        recorded["alpha2_initial"] = alpha2_initial

    monkeypatch.setattr(gp.GaussianDecomposer, "train", fake_train)

    training = make_training(path_to_training_set, two_phase=False)
    training.training()

    settings = recorded["decomposer_settings"]
    assert settings["phase"] == "one"
    assert settings["SNR_thresh"] == training.snr
    assert settings["SNR2_thresh"] == training.snr
    assert recorded["alpha1_initial"] == DEFAULT_ALPHA1_INITIAL
    assert recorded["alpha2_initial"] is None


def test_training_writes_log_file(monkeypatch, tmp_path, path_to_training_set):
    """With log_output enabled, the stage provides a logger; disabled, it does not."""

    def fake_train(self, **kwargs):
        pass

    monkeypatch.setattr(gp.GaussianDecomposer, "train", fake_train)

    training = make_training(path_to_training_set, two_phase=False)
    training.log_output = True
    assert isinstance(training.logger, logging.Logger)
    training.training()
    training = make_training(path_to_training_set, two_phase=False)
    assert training.logger is False


@PY313_XFAIL
def test_training_runs_end_to_end(monkeypatch, path_to_training_set):
    """The full one-phase training chain runs on the synthetic training set and
    converges (the flat, perfect accuracy keeps alpha1 at its initial value)."""
    monkeypatch.setattr("gausspyplus.training.gradient_descent.multiprocessing.Pool", SerialPool)
    training = make_training(path_to_training_set, two_phase=False)
    training.training()
