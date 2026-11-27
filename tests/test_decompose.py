"""Tests for the decomposition stage (decomposition/decompose.py).

The single-spectrum path of the stage enables testing mode, which makes the
decomposition verbose and plots the fit stages; the tests therefore force the
non-interactive Agg backend so no window can block the run.
"""

import matplotlib

matplotlib.use("Agg")

import pickle

import numpy as np
import pytest

from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.decomposition.gaussian_functions import single_component_gaussian_model
from tests.helpers import LINE_AMP, LINE_FWHM, LINE_MEAN, LINE_N_CHANNELS, dump_pickle

N_CHANNELS = LINE_N_CHANNELS
NOISE_RMS = 0.05
ALPHA1, ALPHA2 = 2.0, 6.0
FIT_RTOL = 1e-3  # relative tolerance for recovered fit values of the noise-free line


def _spectrum_dict(testing=False):
    """Single noise-free spectrum with a known Gaussian line, in the format of
    the preparation stage's pickled output."""
    channels = np.arange(N_CHANNELS, dtype=float)
    line = single_component_gaussian_model(LINE_AMP, LINE_FWHM, LINE_MEAN, channels)
    dct = {"data_list": [line], "x_values": channels, "error": [NOISE_RMS], "index": [0]}
    if testing:
        dct["testing"] = True
    return dct


def _prepared_pickle(tmp_path, name="prepared.pickle", **kwargs):
    """Write a prepared-spectra pickle one level below tmp_path (the stage
    places its output directory next to the pickle's parent directory)."""
    directory = tmp_path / "gpy_prepared"
    directory.mkdir(exist_ok=True)
    path = directory / name
    dump_pickle(_spectrum_dict(**kwargs), path)
    return path


def _decomposer(path_to_pickle_file=None):
    stage = GaussPyDecompose(path_to_pickle_file=path_to_pickle_file)
    stage.alpha1 = ALPHA1
    stage.alpha2 = ALPHA2
    stage.use_ncpus = 1
    stage.verbose = False
    stage.log_output = False
    return stage


def _assert_recovered_line(results):
    assert results["index_fit"] == [0]
    assert results["N_components"] == [1]
    np.testing.assert_allclose(results["amplitudes_fit"][0], [LINE_AMP], rtol=FIT_RTOL)
    np.testing.assert_allclose(results["fwhms_fit"][0], [LINE_FWHM], rtol=FIT_RTOL)
    np.testing.assert_allclose(results["means_fit"][0], [LINE_MEAN], rtol=FIT_RTOL)


def test_settings_from_config_file(tmp_path):
    """Values from a configuration file override the stage defaults."""
    config_file = tmp_path / "config.ini"
    config_file.write_text("[decomposition]\nsnr = 7.5\nmin_fwhm = 2.5\n")
    stage = GaussPyDecompose(config_file=config_file)
    assert stage.snr == 7.5
    assert stage.min_fwhm == 2.5


def test_single_spectrum_two_phase():
    """The single-spectrum path runs in testing mode and decomposes the
    spectrum; two-phase mode requires and uses both regularization strengths."""
    stage = _decomposer()
    stage.single_prepared_spectrum = _spectrum_dict()

    results = stage.decompose()

    assert stage.testing
    assert stage.use_ncpus == 1
    assert stage.logger is False
    _assert_recovered_line(results)


@pytest.mark.xfail(
    reason="the fit-stage plot of a one-phase decomposition references a variable that is "
    "only assigned during two-phase decomposition, so the single-spectrum path (which "
    "enables plotting) raises UnboundLocalError",
    strict=True,
)
def test_single_spectrum_one_phase():
    """The single-spectrum path in one-phase mode decomposes the spectrum."""
    stage = _decomposer()
    stage.single_prepared_spectrum = _spectrum_dict()
    stage.two_phase_decomposition = False

    results = stage.decompose()

    _assert_recovered_line(results)


def test_pickle_input_one_phase(tmp_path, monkeypatch):
    """Spectra read from a pickle file are decomposed serially and the results
    are pickled next to the input directory; the temporary batch file is removed."""
    pickle_path = _prepared_pickle(tmp_path)
    stage = _decomposer(pickle_path)
    stage.two_phase_decomposition = False
    monkeypatch.chdir(tmp_path)

    stage.decompose()

    results_path = tmp_path / "gpy_decomposed" / "prepared_fit_fin.pickle"
    with open(results_path, "rb") as results_file:
        results = pickle.load(results_file)
    _assert_recovered_line(results)
    assert not (tmp_path / "batchdecomp_temp.pickle").exists()


def test_pickle_input_testing_key(tmp_path, monkeypatch):
    """A pickle file flagged for testing switches the stage to testing mode
    and serial processing."""
    pickle_path = _prepared_pickle(tmp_path, name="prepared_testing.pickle", testing=True)
    stage = _decomposer(pickle_path)
    monkeypatch.chdir(tmp_path)

    stage.decompose()

    assert stage.testing
    assert stage.use_ncpus == 1
