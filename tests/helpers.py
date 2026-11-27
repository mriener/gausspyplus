"""Shared helper functions for the GaussPy+ test suite."""

import pickle

import numpy as np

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
