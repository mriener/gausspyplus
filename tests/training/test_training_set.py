"""Unit tests for methods of the GaussPyTrainingSet class."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import modeling
from astropy.io import fits

from gausspyplus.definitions.definitions import FitResults
from gausspyplus.decomposition.gaussian_functions import (
    CONVERSION_STD_TO_FWHM,
    single_component_gaussian_model,
)
from gausspyplus.training.training_set import GaussPyTrainingSet
from tests.helpers import (
    GRS_RMS_NOISE,
    LINE_AMP,
    LINE_FWHM,
    LINE_MEAN,
    RTOL_EXACT,
    RTOL_FIT,
    SerialPool,
    assert_close,
    dump_pickle,
    make_ppv_header,
    make_training_set_dict,
)

NCHAN, NY, NX = 100, 2, 2  # dimensions of the synthetic training-set cube
NOISE_RMS = 0.05  # rms of the seeded noise added to the synthetic spectra
CUBE_SEED = 1234  # seed of the noise added to the synthetic cube
STD_AMP = 2.0  # stddev of the Gaussian used in the fit-parameter checks


def make_training_cube(tmp_path):
    """Synthetic FITS cube in which every spectrum contains a known Gaussian
    line plus seeded noise; returns (cube_path, noise_map_path).

    The line position varies with the x coordinate so that spectra remain
    distinguishable through the random sampling of the generation stage.
    """
    channels = np.arange(NCHAN, dtype=float)
    rng = np.random.default_rng(CUBE_SEED)
    data = NOISE_RMS * rng.normal(size=(NCHAN, NY, NX))
    for x in range(NX):
        mean = LINE_MEAN - 10.0 * x
        data[:, :, x] += single_component_gaussian_model(LINE_AMP, LINE_FWHM, mean, channels)[:, None]
    cube_path = tmp_path / "cube.fits"
    fits.writeto(cube_path, data, header=make_ppv_header(nchan=NCHAN, ny=NY, nx=NX), overwrite=True)
    noise_map_path = tmp_path / "noise_map.fits"
    fits.writeto(noise_map_path, np.full((NY, NX), NOISE_RMS), overwrite=True)
    return cube_path, noise_map_path


def make_training_set(tmp_path, **overrides):
    """GaussPyTrainingSet reading the synthetic cube, with serial noise handling."""
    cube_path, noise_map_path = make_training_cube(tmp_path)
    instance = GaussPyTrainingSet()
    instance.path_to_file = cube_path
    instance.path_to_noise_map = noise_map_path
    instance.rchi2_limit = 10.0
    instance.verbose = False
    instance.use_ncpus = 1  # serial processing (pools are unavailable in some environments)
    instance.random_seed = 1
    for attribute, value in overrides.items():
        setattr(instance, attribute, value)
    return instance


def test_get_maxima(grs_test_field):
    """The peak channels of the GRS test spectrum are determined."""
    # characterization test (deterministic function; any change here indicates a bug, not dependency drift)
    spectrum = grs_test_field[:, 31, 40]
    training_set = GaussPyTrainingSet()
    maxima = training_set._get_maxima(spectrum, GRS_RMS_NOISE)
    assert np.array_equal(maxima, np.array([155, 187, 232]))


def test_gaussian_fitting(grs_test_field):
    """The GRS test spectrum is decomposed into the recorded fit values."""
    spectrum = grs_test_field[:, 31, 40]
    training_set = GaussPyTrainingSet()
    training_set.n_channels = spectrum.size
    fit_values = training_set.gaussian_fitting(spectrum, GRS_RMS_NOISE)
    # characterization test: fit values recorded from the current
    # implementation on the reference dependency stack; compared with a
    # tolerance since fitting results drift in the low digits between
    # dependency versions (see tests/test_pipeline.py for details)
    assert_close(
        fit_values,
        [
            [0.49323248704016304, 182.4598447452132, 16.670207796744403],
            [0.6966674945382034, 232.65252631359184, 5.672850108091679],
        ],
    )


def test_cached_properties_fits_input(tmp_path):
    """FITS input: data, header, channel grid and spectrum locations derive from the file."""
    training_set = make_training_set(tmp_path)
    assert training_set.input_file_type == ".fits"
    assert training_set.data.shape == (NCHAN, NY, NX)
    assert training_set.header is not None
    assert training_set.n_channels == NCHAN
    np.testing.assert_array_equal(training_set.channels, np.arange(NCHAN))
    assert training_set.n_available_spectra == NY * NX
    assert training_set.locations == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert training_set.filename_in == "cube"
    assert training_set.dirpath == tmp_path
    assert training_set.max_consecutive_channels > 0
    assert training_set.noise_map.shape == (NY, NX)
    np.testing.assert_allclose(training_set.noise_map, NOISE_RMS)


def test_cached_properties_pickle_input(tmp_path):
    """Pickle input: spectra are read from the data_list; header and locations stay unset."""
    path = tmp_path / "training_set.pickle"
    dump_pickle(make_training_set_dict(), path)
    training_set = GaussPyTrainingSet()
    training_set.path_to_file = path
    assert training_set.input_file_type == ".pickle"
    expected_spectra = make_training_set_dict()["data_list"]
    assert len(training_set.data) == len(expected_spectra)
    assert all(np.array_equal(a, b) for a, b in zip(training_set.data, expected_spectra, strict=True))
    assert training_set.header is None
    assert training_set.locations is None
    assert training_set.n_available_spectra == 2
    assert training_set.n_channels == NCHAN
    assert training_set.noise_map is None


def test_stddev_and_threshold_properties(tmp_path):
    """min/max_stddev convert the FWHM limits; the amplitude threshold defaults to zero."""
    training_set = make_training_set(tmp_path)
    # defaults: min_fwhm = 1.0 channels, max_fwhm and amp_threshold unset
    np.testing.assert_allclose(training_set.min_stddev, 1.0 / CONVERSION_STD_TO_FWHM, rtol=RTOL_EXACT)
    assert training_set.max_stddev is None
    assert training_set.threshold_amplitude == 0

    training_set = make_training_set(tmp_path, min_fwhm=4.7, max_fwhm=47.0, amp_threshold=0.2)
    np.testing.assert_allclose(training_set.min_stddev, 4.7 / CONVERSION_STD_TO_FWHM, rtol=RTOL_EXACT)
    np.testing.assert_allclose(training_set.max_stddev, 47.0 / CONVERSION_STD_TO_FWHM, rtol=RTOL_EXACT)
    assert training_set.threshold_amplitude == 0.2


def test_get_spectrum(tmp_path):
    """Spectra are extracted per location; masked-out ranges are set to NaN."""
    training_set = make_training_set(tmp_path)
    np.testing.assert_array_equal(training_set._get_spectrum(2), training_set.data[:, 1, 0])
    training_set.mask_out_ranges = [(10, 20)]
    spectrum = training_set._get_spectrum(0)
    assert np.isnan(spectrum).any() and not np.all(np.isnan(spectrum))

    path = tmp_path / "training_set.pickle"
    dump_pickle(make_training_set_dict(), path)
    training_set = GaussPyTrainingSet()
    training_set.path_to_file = path
    np.testing.assert_array_equal(training_set._get_spectrum(1), training_set.data[1])


def test_get_rms_noise(tmp_path):
    """The noise map supplies the rms directly; without one it is determined from the spectrum."""
    training_set = make_training_set(tmp_path)
    assert training_set._get_rms_noise(0, training_set._get_spectrum(0)) == NOISE_RMS

    path = tmp_path / "training_set.pickle"
    dump_pickle(make_training_set_dict(), path)
    training_set = GaussPyTrainingSet()
    training_set.path_to_file = path
    rms_noise = training_set._get_rms_noise(1, training_set._get_spectrum(1))
    assert np.isfinite(rms_noise) and 0.0 < rms_noise < 1.0


def test_decompose_returns_fit_results(tmp_path):
    """A clean single-component spectrum is decomposed into its known parameters."""
    training_set = make_training_set(tmp_path)
    result = training_set.decompose(index=0)
    assert isinstance(result, FitResults)
    np.testing.assert_allclose(result.amplitude_values, [LINE_AMP], rtol=RTOL_FIT)
    np.testing.assert_allclose(result.mean_values, [LINE_MEAN], rtol=RTOL_FIT)
    np.testing.assert_allclose(result.fwhm_values, [LINE_FWHM], rtol=2 * RTOL_FIT)
    assert result.rms_noise == NOISE_RMS
    assert result.position_yx == (0, 0)
    assert result.index == 0
    assert np.isfinite(result.reduced_chi2_value) and result.reduced_chi2_value < training_set.rchi2_limit
    np.testing.assert_array_equal(result.intensity_values, training_set.data[:, 0, 0])


def test_decompose_skips_spectrum_without_noise(tmp_path):
    """A spectrum whose rms cannot be determined is skipped."""
    training_set = make_training_set(tmp_path)
    training_set.noise_map = np.array([[np.nan, NOISE_RMS], [NOISE_RMS, NOISE_RMS]])
    assert training_set.decompose(index=0) is None


def test_decompose_rejects_poor_fits(tmp_path):
    """Fits above the rchi2 limit or below the amplitude threshold are rejected."""
    training_set = make_training_set(tmp_path, rchi2_limit=1e-3)
    assert training_set.decompose(index=0) is None
    training_set = make_training_set(tmp_path, amp_threshold=10.0)
    assert training_set.decompose(index=0) is None
    # use_all accepts every fit regardless of the quality criteria
    training_set.use_all = True
    assert isinstance(training_set.decompose(index=0), FitResults)


def test_decompose_excludes_empty_fits_under_use_all(tmp_path):
    """A spectrum without a fitted component stays excluded even with use_all.

    An empty decomposition is not a verified absence of signal, so it must not
    enter the training data as zero-component ground truth.
    """
    training_set = make_training_set(tmp_path)
    training_set.use_all = True
    training_set.gaussian_fitting = lambda spectrum, rms: []
    assert training_set.decompose(index=0) is None


def _fit_parameter_cases():
    """(fit values, max_fwhm, min_fwhm) triples; each triggers one removal criterion."""
    return [
        # amplitude below the snr x rms threshold
        ([0.1, LINE_MEAN, STD_AMP], None, None),
        # significance below the required minimum (amplitude barely above the
        # threshold on a very narrow component)
        ([0.16, LINE_MEAN, 0.05], None, None),
        # stddev above the maximum
        ([LINE_AMP, LINE_MEAN, 3.0], 4.7, None),
        # stddev below the minimum
        ([LINE_AMP, LINE_MEAN, 1.0], None, 4.7),
    ]


@pytest.mark.parametrize(
    "fit_values, max_fwhm, min_fwhm",
    _fit_parameter_cases(),
    ids=["low_amplitude", "low_significance", "stddev_too_broad", "stddev_too_narrow"],
)
def test_check_fit_parameters_removals(tmp_path, fit_values, max_fwhm, min_fwhm):
    """Guesses failing the amplitude, significance or width criteria are removed."""
    training_set = make_training_set(tmp_path, max_fwhm=max_fwhm, min_fwhm=min_fwhm)
    gaussian = modeling.models.Gaussian1D(amplitude=LINE_AMP, mean=LINE_MEAN, stddev=STD_AMP)
    improve, gaussians = training_set.check_fit_parameters([fit_values], [gaussian], NOISE_RMS)
    assert improve
    assert gaussians == []


def test_check_fit_parameters_accepts_valid_guesses(tmp_path):
    """Fit parameters within the tolerated ranges are accepted without requesting improvement."""
    training_set = make_training_set(tmp_path)
    gaussian = modeling.models.Gaussian1D(amplitude=LINE_AMP, mean=LINE_MEAN, stddev=STD_AMP)
    improve, gaussians = training_set.check_fit_parameters([[LINE_AMP, LINE_MEAN, STD_AMP]], [gaussian], NOISE_RMS)
    assert not improve
    assert len(gaussians) == 1 and gaussians[0] is gaussian


def test_get_fit_parameters_single_model():
    """A single (non-compound) fitted model is reported as one parameter triplet."""
    model = modeling.models.Gaussian1D(amplitude=LINE_AMP, mean=LINE_MEAN, stddev=3.0)
    assert GaussPyTrainingSet._get_fit_parameters(model) == [[LINE_AMP, LINE_MEAN, 3.0]]


def test_determine_gaussian_fit_models_without_guesses(tmp_path):
    """Without initial guesses and without signal no fit models are determined."""
    training_set = make_training_set(tmp_path)
    assert training_set.determine_gaussian_fit_models([], np.zeros(NCHAN)) == []


def test_save_as_pickled_file_naming(tmp_path):
    """Output filename composes the input name, spectrum count, suffix and extension."""
    training_set = make_training_set(tmp_path)
    directory = tmp_path / "gpy_training"
    training_set._save_as_pickled_file({})
    assert (directory / "cube-training_set-100_spectra.pickle").exists()

    training_set.filename_out = "custom"
    training_set._save_as_pickled_file({})
    assert (directory / "custom.pickle").exists()

    training_set.filename_out = "custom.txt"
    training_set._save_as_pickled_file({})
    assert (directory / "custom.txt.pickle").exists()

    training_set.filename_out = None
    training_set.suffix = "_test"
    training_set._save_as_pickled_file({})
    assert (directory / "cube-training_set-100_spectra_test.pickle").exists()


def _assert_recovered_training_set(path):
    """Assert the pickled training set contains all spectra with their truth parameters."""
    with open(path, "rb") as file:
        training_set_out = pickle.load(file)

    assert len(training_set_out["data_list"]) == NY * NX
    assert sorted(training_set_out["location"]) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert training_set_out["error"] == [NOISE_RMS] * (NY * NX)
    np.testing.assert_array_equal(training_set_out["x_values"], np.arange(NCHAN))
    assert training_set_out["header"] is not None
    # every recovered line matches the truth parameters of its spectrum
    for location, amplitudes, means, fwhms in zip(
        training_set_out["location"],
        training_set_out["amplitudes"],
        training_set_out["means"],
        training_set_out["fwhms"],
        strict=True,
    ):
        np.testing.assert_allclose(amplitudes, [LINE_AMP], rtol=RTOL_FIT)
        np.testing.assert_allclose(means, [LINE_MEAN - 10.0 * location[1]], rtol=RTOL_FIT)
        np.testing.assert_allclose(fwhms, [LINE_FWHM], rtol=2 * RTOL_FIT)


def test_decompose_spectra_serial(tmp_path, monkeypatch):
    """End-to-end training-set generation on the synthetic cube: every spectrum
    is decomposed and the aggregated training set is pickled."""
    monkeypatch.setattr(
        "gausspyplus.parallel_processing.parallel_processing._mp_context", SimpleNamespace(Pool=SerialPool)
    )
    training_set = make_training_set(tmp_path)
    training_set.use_all = True
    training_set.decompose_spectra()

    _assert_recovered_training_set(tmp_path / "gpy_training" / f"cube-training_set-{NY * NX}_spectra.pickle")


def test_decompose_spectra_pool(tmp_path):
    """End-to-end training-set generation through a real process pool: the
    fork context hands the module state set by the parent to the workers.

    Skipped where the operating system denies the semaphores the pool needs.
    """
    training_set = make_training_set(tmp_path, use_ncpus=2)
    training_set.use_all = True
    try:
        training_set.decompose_spectra()
    except PermissionError:
        pytest.skip("process pools are unavailable in this environment")

    _assert_recovered_training_set(tmp_path / "gpy_training" / f"cube-training_set-{NY * NX}_spectra.pickle")
