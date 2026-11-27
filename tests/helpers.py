"""Shared helper functions for the GaussPy+ test suite."""

import pickle

import numpy as np
from astropy.wcs import WCS

# Conventions used in this test suite:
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


def make_ppv_header(nchan=10, ny=5, nx=5, cdelt3=500.0):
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
