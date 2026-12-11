"""Shared helper functions for the GaussPy+ test suite."""

import pickle

import numpy as np
from astropy import units as u
from astropy.wcs import WCS

# Conventions used in this test suite:
# - Every test carries a one-line docstring describing the asserted behavior.
# - Analytically derived expected values are compared with the numpy.testing
#   assertions and the shared tolerance constants (RTOL_EXACT, RTOL_CLOSE);
#   recorded regression goldens are compared with assert_close/assert_count,
#   which document their drift tolerance in place.
# - "characterization test" comments mark assertions whose expected values were
#   recorded from the current implementation on the reference dependency stack
#   (real-data results have no independently computable ground truth). They
#   detect regressions; they do not verify correctness.
#   The comment includes the drift-risk class:
#     * deterministic functions -> any change indicates a bug, not dependency drift
#     * fitting-dependent values -> may legitimately drift between dependency versions
# - All other golden values are either analytically derived or follow from
#   synthetic inputs whose expected output is determined by the code contract.


def is_not_none(x):
    return x is not None


def is_finite(x):
    return x is not None and np.isfinite(x)


def sum_nested(values):
    """Sum over per-spectrum lists/arrays, skipping None and non-finite entries.

    Non-finite entries occur legitimately in the error-value lists: a
    parameter uncertainty that LMFIT could not estimate is reported as NaN.
    """
    return sum(v for sublist in filter(is_not_none, values) for v in sublist if is_finite(v))


def sum_flat(values):
    """Sum a flat list, skipping None and non-finite entries."""
    return sum(filter(is_finite, values))


def load_pickle(path):
    """Load a pickled file (with the file handle properly closed)."""
    with open(path, "rb") as pfile:
        return pickle.load(pfile)


def assert_close(actual, expected, rtol=1e-3, msg=""):
    """Compare float regression values with a tolerance for dependency-version drift.

    Golden values in these tests are regression baselines recorded on a
    reference dependency stack; fitting results legitimately shift in the
    last digits between dependency versions, so exact comparisons are
    intentionally avoided.
    """
    assert np.allclose(actual, expected, rtol=rtol), f"{msg}: {actual} differs from expected {expected} (rtol={rtol})"


def assert_count(actual, expected, tol, msg=""):
    """Compare integer counts allowing small drift.

    Discrete values (component counts, refit iterations, ...) can legitimately
    shift by a small amount between dependency versions when marginal fits flip
    a decision threshold. ``tol=0`` enforces an exact match.
    """
    assert abs(actual - expected) <= tol, f"{msg}: {actual} differs from expected {expected} (tol={tol})"


# Shared numeric constants of the test suite, so test files avoid re-deriving
# or re-typing recurring magic numbers:
# - RTOL_EXACT: agreement of values computed by the identical formula in two
#   places (e.g. a value round-tripped through a header).
RTOL_EXACT = 1e-12
# - RTOL_CLOSE: agreement of values that pass through an astropy WCS/FITS
#   round-trip, which introduces small floating-point differences.
RTOL_CLOSE = 1e-6
# - RTOL_FIT: fitted values recovered through the real least-squares
#   machinery, where seeded noise and platform-level floating-point
#   differences loosen the agreement with the known true parameters.
RTOL_FIT = 5e-2


# Default spectral channel width of the synthetic PPV header, in the FITS
# canonical m/s and in the km/s unit the finalize stage works with.
CHANNEL_WIDTH_MS = 500.0
CHANNEL_WIDTH_KMS = (CHANNEL_WIDTH_MS * u.m / u.s).to_value(u.km / u.s)


def make_ppv_header(nchan=10, ny=5, nx=5, cdelt3=CHANNEL_WIDTH_MS):
    """Synthetic 3D PPV FITS header with distinct pixel scales along all axes.

    The spectral axis uses the FITS-canonical unit m/s (astropy normalizes
    velocity axes to m/s in WCS round-trips, so the fixture adopts it directly).
    Channel i maps to a velocity of CRVAL3 + CDELT3 * i in m/s.
    """
    w = WCS(naxis=3)
    w.wcs.crpix = [3.0, 3.0, 1.0]
    w.wcs.cdelt = [0.01, 0.02, cdelt3]
    w.wcs.crval = [49.5, 0.0, 10000.0]
    w.wcs.ctype = ["GLON-CAR", "GLAT-CAR", "VELO-LSR"]
    w.wcs.cunit = ["deg", "deg", "m / s"]
    header = w.to_header()
    # keywords of a FITS primary header that live in files but not in wcs.to_header()
    header["SIMPLE"] = True
    header["BITPIX"] = -32
    header["EXTEND"] = False
    header["NAXIS"] = 3
    header["NAXIS1"] = nx
    header["NAXIS2"] = ny
    header["NAXIS3"] = nchan
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CUNIT3"] = "m/s"
    header["CRVAL3"] = 10000.0
    header["CDELT3"] = cdelt3
    header["BUNIT"] = "K"
    return header


def make_ppv_data(nchan=10, ny=5, nx=5, seed=1234):
    """Deterministic synthetic 3D data array in FITS axis order (nchan, ny, nx)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nchan, ny, nx))


def dump_pickle(obj, path, protocol=2):
    """Pickle obj to path, using the protocol of the pipeline's stage intermediates."""
    with open(path, "wb") as pickle_file:
        pickle.dump(obj, pickle_file, protocol=protocol)


class SerialPool:
    """Minimal stand-in for multiprocessing.Pool that maps serially in-process.

    Lets tests exercise pool-based code paths deterministically and in
    environments where the kernel forbids creating POSIX semaphores. Pool
    initializers are intentionally not run: they only adjust signal handling
    of worker processes.
    """

    def __init__(self, *args, **kwargs):
        pass

    def map(self, function, iterable):
        return [function(item) for item in iterable]

    def imap_unordered(self, func, iterable):
        return iter([func(item) for item in iterable])

    def close(self):
        pass

    def terminate(self):
        pass


# characterization test value (deterministic function; any change here
# indicates a bug, not dependency drift): rms noise level of the GRS test
# field spectrum at position (31, 40), recorded from determine_noise on the
# reference stack.
GRS_RMS_NOISE = 0.10634302494716603

# Synthetic single-component emission line shared by the decomposition,
# training-set and plotting tests: a Gaussian of unit amplitude on a
# 100-channel grid.
LINE_AMP = 1.0
LINE_FWHM = 8.0
LINE_MEAN = 50.0
LINE_N_CHANNELS = 100

# Synthetic spectrum of the dataclass tests: a Gaussian component
# (amp=1, fwhm=12, mean=50) plus a deterministic alternating +/-0.05
# fake-noise pattern on a 100-channel grid with rms noise 1.0.
SPECTRUM_N_CHANNELS = 100
SPECTRUM_RMS_NOISE = 1.0
SPECTRUM_GAUSSIAN = np.exp(-4.0 * np.log(2) * (np.arange(SPECTRUM_N_CHANNELS) - 50) ** 2 / 12**2)
SPECTRUM_RESIDUAL_NOISE = 0.05 * np.where(np.arange(SPECTRUM_N_CHANNELS) % 2 == 0, 1.0, -1.0)


def make_spectrum(intensity_values=None, channels=None, rms_noise=SPECTRUM_RMS_NOISE, **kwargs):
    """Spectrum on the synthetic dataclass grid, with the Gaussian-plus-noise
    intensity values by default."""
    from gausspyplus.definitions.spectrum import Spectrum

    if intensity_values is None:
        intensity_values = SPECTRUM_GAUSSIAN + SPECTRUM_RESIDUAL_NOISE
    if channels is None:
        channels = np.arange(SPECTRUM_N_CHANNELS)
    return Spectrum(intensity_values=intensity_values, channels=channels, rms_noise=rms_noise, **kwargs)


def make_training_set_dict(n_spectra=2, n_channels=100, rms=0.05, seed=1234):
    """Synthetic AGD training set: single-component spectra with known truth values.

    Returns the dictionary format written by the training-set generation stage;
    each spectrum is a Gaussian of known amplitude/FWHM/mean plus seeded noise.
    """
    from gausspyplus.decomposition.gaussian_functions import single_component_gaussian_model

    channels = np.arange(n_channels, dtype=float)
    rng = np.random.default_rng(seed)
    spectra, amplitudes, fwhms, means = [], [], [], []
    for i in range(n_spectra):
        amp = 1.0 - 0.1 * i
        fwhm = 8.0 + 2.0 * i
        mean = 40.0 + 10.0 * i
        spectrum = single_component_gaussian_model(amp, fwhm, mean, channels)
        spectra.append(spectrum + rms * rng.normal(size=n_channels))
        amplitudes.append([amp])
        fwhms.append([fwhm])
        means.append([mean])
    return {
        "data_list": spectra,
        "location": [(0, i) for i in range(n_spectra)],
        "index": list(range(n_spectra)),
        "error": [[rms] for _ in range(n_spectra)],
        "amplitudes": amplitudes,
        "fwhms": fwhms,
        "means": means,
        "x_values": channels,
        "header": None,
    }


# Synthetic field of the spatial refitting stage: a single noisy Gaussian per
# pixel, with the signal-to-noise regime of a normal decomposition input.
REFIT_N_CHANNELS = 30
REFIT_AMP = 5.0
REFIT_FWHM = 4.0
REFIT_MEAN = 15.0
REFIT_RMS = 0.1
REFIT_NOISE_SEED = 42
# The blended center fit of the field splits the true component into a pair
# of narrower, overlapping components (blended per the separation criterion).
# The pair's FWHM values are wide enough that the interval fit of the refit
# has more data points than fit parameters.
BLENDED_FWHMS = [3.0, 3.0]
BLENDED_MEANS = [14.2, 15.5]
BLENDED_AMPS = [3.0, 3.0]


# Separation factor of the GaussPy+ stage defaults: the minimum mean
# separation at which two identical Gaussian peaks are still distinguishable
# (2 sigma), expressed in FWHM units: 2 / (2 * sqrt(2 * ln(2))).
SEPARATION_FACTOR = 0.8493218


def make_improve_fit_settings(**overrides):
    """Fit-improvement settings of the decomposition stage, with the stage defaults.

    The spatial refitting stage reads these settings from the decomposition
    pickle; the values mirror the normalization the decomposition stage applies
    to its settings before pickling (snr_fit = snr / 2, snr_negative = snr).
    """
    from gausspyplus.definitions.definitions import SettingsImproveFit

    values = {
        "improve_fitting": True,
        "min_fwhm": 1.0,
        "max_fwhm": None,
        "snr": 3.0,
        "snr_fit": 1.5,
        "significance": 5.0,
        "snr_negative": 3.0,
        "rchi2_limit": 1.5,
        "max_amp_factor": 1.1,
        "refit_neg_res_peak": True,
        "refit_broad": True,
        "refit_blended": True,
        "fwhm_factor": 2.0,
        "separation_factor": SEPARATION_FACTOR,
        "exclude_means_outside_channel_range": True,
        "min_pvalue": 0.01,
        "max_ncomps": None,
    }
    values.update(overrides)
    return SettingsImproveFit(**values)


def make_refitting_field(
    size=5, fwhm=REFIT_FWHM, blended_center=False, center_mean=None, all_blended=False, noise=True
):
    """Synthetic dense field consumed by the spatial refitting stage.

    Every pixel contains the same single-component spectrum (noisy unless
    ``noise=False``) and claims a matching single-component fit. The center
    pixel can instead claim a blended two-component fit (``blended_center``),
    a fit at an incoherent centroid position (``center_mean``), or every pixel
    can claim the same blended fit (``all_blended``).

    Returns the pickled-data and decomposition dictionaries in the format of
    the stage input files.
    """
    from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model

    n_pixels = size * size
    center = n_pixels // 2
    locations = [(y, x) for y in range(size) for x in range(size)]
    channels = np.arange(REFIT_N_CHANNELS, dtype=float)
    rng = np.random.RandomState(REFIT_NOISE_SEED)
    noise_values = rng.normal(0.0, REFIT_RMS, REFIT_N_CHANNELS) if noise else 0.0
    spectra = [
        multi_component_gaussian_model([REFIT_AMP], [fwhm], [REFIT_MEAN], channels) + noise_values for _ in locations
    ]
    data = {
        "index": list(range(n_pixels)),
        "location": locations,
        "data_list": spectra,
        "x_values": channels,
        "error": [[REFIT_RMS] for _ in locations],
        "header": make_ppv_header(nchan=REFIT_N_CHANNELS, ny=size, nx=size),
        "nan_mask": np.zeros((REFIT_N_CHANNELS, size, size), dtype=bool),
        "signal_ranges": [[(5, 25)] for _ in locations],
        "noise_spike_ranges": [None] * n_pixels,
    }
    ncomps = [1] * n_pixels
    amps = [[REFIT_AMP] for _ in range(n_pixels)]
    fwhms_fit = [[fwhm] for _ in range(n_pixels)]
    means = [[REFIT_MEAN] for _ in range(n_pixels)]
    e_amps = [[0.1] for _ in range(n_pixels)]
    e_fwhms = [[0.2] for _ in range(n_pixels)]
    e_means = [[0.02] for _ in range(n_pixels)]
    blended_indices = range(n_pixels) if all_blended else [center]
    for i in blended_indices:
        ncomps[i] = 2
        amps[i] = list(BLENDED_AMPS)
        fwhms_fit[i] = list(BLENDED_FWHMS)
        means[i] = list(BLENDED_MEANS)
        e_amps[i] = [0.1, 0.1]
        e_fwhms[i] = [0.2, 0.2]
        e_means[i] = [0.02, 0.02]
    if center_mean is not None:
        # a single-component fit at an incoherent centroid position
        ncomps[center] = 1
        amps[center] = [REFIT_AMP]
        fwhms_fit[center] = [fwhm]
        means[center] = [center_mean]
        e_amps[center] = [0.1]
        e_fwhms[center] = [0.2]
        e_means[center] = [0.02]
    decomposition = {
        "index_fit": list(range(n_pixels)),
        "N_components": ncomps,
        "amplitudes_fit": amps,
        "fwhms_fit": fwhms_fit,
        "means_fit": means,
        "amplitudes_fit_err": e_amps,
        "fwhms_fit_err": e_fwhms,
        "means_fit_err": e_means,
        "best_fit_aicc": [100.0] * n_pixels,
        "best_fit_rchi2": [1.0] * n_pixels,
        "pvalue": [0.4] * n_pixels,
        "N_blended": [0] * n_pixels,
        "N_neg_res_peak": [0] * n_pixels,
        "improve_fit_settings": make_improve_fit_settings(),
        "log_gplus": [True] * n_pixels,
    }
    for i in blended_indices:
        decomposition["N_blended"][i] = 1
        decomposition["best_fit_aicc"][i] = 300.0
        decomposition["best_fit_rchi2"][i] = 5.0
        decomposition["pvalue"][i] = 1e-4
    return data, decomposition


def make_spatial_fitting_stage(tmp_path, phase_two=False, **field_kwargs):
    """Spatial refitting stage on a synthetic field, with serial execution.

    The stage input files are written in the directory layout the stage expects
    (the decomposition pickle in a 'decomp' subdirectory); the returned stage
    is constructed but not yet initialized.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    data, decomposition = make_refitting_field(**field_kwargs)
    dir_decomp = tmp_path / "decomp"
    dir_decomp.mkdir(exist_ok=True)
    dump_pickle(data, tmp_path / "cube.pickle")
    dump_pickle(decomposition, dir_decomp / "gpy_decomp.pickle")

    stage = SpatialFitting()
    stage.path_to_pickle_file = tmp_path / "cube.pickle"
    stage.path_to_decomp_file = dir_decomp / "gpy_decomp.pickle"
    stage.use_ncpus = 1
    stage.log_output = False
    stage.phase_two = phase_two
    return stage


def initialize_stage(stage):
    """Run the private set-up routines of a constructed stage and return it."""
    stage._check_settings()
    stage._initialize()
    stage._announce_start()
    return stage
