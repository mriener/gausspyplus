"""Tests for the GaussPy decomposer wrapper (decomposition/gp.py)."""

import numpy as np
import pytest

from gausspyplus.decomposition.gp import GaussianDecomposer
from tests.helpers import dump_pickle, make_training_set_dict

ALPHA1 = 2.0  # regularization strength recovering the components of the synthetic spectra
FIT_RTOL = 0.05  # relative tolerance for recovered fit values (loose: the seeded noise of the training spectra)


@pytest.fixture
def decomposer():
    instance = GaussianDecomposer()
    instance.set("alpha1", ALPHA1)
    instance.set("use_ncpus", 1)
    return instance


def test_load_pickled_decomposer(tmp_path):
    """A pickled decomposer is restored with its settings."""
    instance = GaussianDecomposer()
    instance.set("alpha1", 2.5)
    path = tmp_path / "decomposer.pickle"
    dump_pickle(instance, path, protocol=None)

    loaded = GaussianDecomposer(filename=path)
    assert loaded.p["alpha1"] == 2.5


def test_set_rejects_unknown_key(capsys):
    """Setting an unknown key prints a message and leaves the settings unchanged."""
    instance = GaussianDecomposer()
    instance.set("no_such_key", 1)
    assert "no_such_key" not in instance.p
    assert "Given key does not exist." in capsys.readouterr().out


def test_single_spectrum_decomposition(decomposer):
    """The single-spectrum path decomposes a spectrum with known parameters."""
    training_set = make_training_set_dict()
    dct = {
        "data_list": training_set["data_list"][:1],
        "x_values": training_set["x_values"],
        "error": training_set["error"][:1],
        "index": [0],
    }
    results = decomposer.batch_decomposition(dct=dct)

    assert results["index_fit"] == [0]
    assert results["N_components"] == [1]
    #  the fit recovers the truth values of the synthetic component (the
    #  seeded noise of the training set limits the achievable precision)
    np.testing.assert_allclose(results["amplitudes_fit"][0], training_set["amplitudes"][0], rtol=FIT_RTOL)
    np.testing.assert_allclose(results["fwhms_fit"][0], training_set["fwhms"][0], rtol=FIT_RTOL)
    np.testing.assert_allclose(results["means_fit"][0], training_set["means"][0], rtol=FIT_RTOL)


def test_failed_decomposition_is_reported(decomposer, monkeypatch, capsys):
    """A decomposition result that cannot be unpacked is replaced by None
    entries and reported."""
    monkeypatch.setattr(
        "gausspyplus.parallel_processing.parallel_processing.decompose_one",
        lambda i: "some error message",
    )
    dct = {"data_list": [None], "x_values": [0.0, 1.0], "error": [0.1], "index": [0]}
    results = decomposer.batch_decomposition(dct=dct)

    assert results["index_fit"] == [0]
    for key in results:
        if key != "index_fit":
            assert results[key] == [None]
    out = capsys.readouterr().out
    assert "Could not fit the following spectra" in out
    assert "index 0" in out


def test_none_result_is_silently_skipped(decomposer, monkeypatch, capsys):
    """A decomposition result of None is replaced by None entries without a report."""
    monkeypatch.setattr(
        "gausspyplus.parallel_processing.parallel_processing.decompose_one",
        lambda i: None,
    )
    dct = {"data_list": [None], "x_values": [0.0, 1.0], "error": [0.1], "index": [0]}
    results = decomposer.batch_decomposition(dct=dct)

    assert results["index_fit"] == [0]
    assert all(results[key] == [None] for key in results if key != "index_fit")
    assert "Could not fit" not in capsys.readouterr().out
