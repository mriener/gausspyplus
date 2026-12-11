"""Tests for the fit quality criteria (decomposition/fit_quality_checks.py)."""

import numpy as np
import pytest
from scipy.stats import kstest, normaltest

from gausspyplus.decomposition.fit_quality_checks import (
    check_residual_for_normality,
    determine_significance,
    get_pvalue_from_kstest,
    get_pvalue_from_normaltest,
    goodness_of_fit,
    negative_residuals,
)
from tests.helpers import RTOL_EXACT

RMS = 0.1  # noise level assumed for the synthetic residuals and spectra
NOISE_SEED = 1234  # seed of the synthetic normally-distributed residuals
N_SHORT = 15  # channel count below which only the KS test is performed
N_LONG = 100  # channel count above which the D'Agostino test is added


def _residual_noise(n_channels, seed=NOISE_SEED):
    """Seeded normally-distributed residual values."""
    return np.random.default_rng(seed).normal(scale=RMS, size=n_channels)


def test_determine_significance():
    """The significance is the integrated signal-to-noise of the component."""
    amp, fwhm = 1.0, 4.0
    expected = amp * np.sqrt(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0) / np.pi) * RMS)
    np.testing.assert_allclose(determine_significance(amp, fwhm, RMS), expected, rtol=RTOL_EXACT)


def test_get_pvalue_from_normaltest():
    """Normal residuals get a high p-value; bimodal residuals a tiny one."""
    normal_residuals = _residual_noise(5000)
    assert get_pvalue_from_normaltest(normal_residuals) > 0.05
    bimodal_residuals = np.random.default_rng(NOISE_SEED).choice([-3.0, 3.0], size=5000)
    assert get_pvalue_from_normaltest(bimodal_residuals) < 1e-10


def test_get_pvalue_from_normaltest_with_mask():
    """The mask restricts the test to the selected channels."""
    residual = _residual_noise(100, seed=NOISE_SEED)
    mask = np.zeros(100, dtype=bool)
    mask[::2] = True
    _, expected_pvalue = normaltest(residual[mask])
    np.testing.assert_allclose(get_pvalue_from_normaltest(residual, mask), expected_pvalue, rtol=RTOL_EXACT)


def test_get_pvalue_from_kstest():
    """Scalar and array error values give identical results; the KS test does
    not reject normally-distributed standardized residuals."""
    residual = np.random.default_rng(NOISE_SEED).normal(scale=RMS, size=300)
    pvalue_scalar = get_pvalue_from_kstest(residual, RMS)
    pvalue_array = get_pvalue_from_kstest(residual, np.full(300, RMS))
    np.testing.assert_allclose(pvalue_scalar, pvalue_array, rtol=RTOL_EXACT)
    assert pvalue_scalar > 0.05


def test_get_pvalue_from_kstest_with_mask():
    """The mask restricts the test to the selected channels."""
    residual = np.random.default_rng(NOISE_SEED).normal(scale=RMS, size=100)
    mask = np.zeros(100, dtype=bool)
    mask[10:30] = True
    _, expected_pvalue = kstest(residual[mask] / RMS, "norm")
    np.testing.assert_allclose(get_pvalue_from_kstest(residual, RMS, mask), expected_pvalue, rtol=RTOL_EXACT)


def test_check_residual_for_normality_short_residual():
    """Below 21 channels only the KS test is performed."""
    residual = _residual_noise(N_SHORT)
    _, expected_pvalue = kstest(residual / RMS, "norm")
    np.testing.assert_allclose(check_residual_for_normality(residual, RMS), expected_pvalue, rtol=RTOL_EXACT)


def test_check_residual_for_normality_long_residual():
    """Above 20 channels the p-value is the minimum of the KS test and two
    D'Agostino tests (on the noise-spike mask and the full mask)."""
    residual = _residual_noise(N_LONG)
    noise_spike_mask = np.zeros(N_LONG, dtype=bool)
    noise_spike_mask[::10] = True
    mask = np.full(N_LONG, True)

    _, ks_pvalue = kstest(residual / RMS, "norm")
    _, pvalue = normaltest(residual[noise_spike_mask])
    _, pvalue_mask = normaltest(residual[mask])
    expected_pvalue = min(ks_pvalue, pvalue, pvalue_mask)

    np.testing.assert_allclose(
        check_residual_for_normality(residual, RMS, None, noise_spike_mask),
        expected_pvalue,
        rtol=RTOL_EXACT,
    )


def test_negative_residuals_counts_features():
    """Each contiguous negative residual feature counts once, so a plateau of
    four channels counts as one feature.

    The residual is constructed directly as the state left behind by phantom
    fit components on signal-free data (residual = data - model).
    """
    spectrum = np.zeros(60)
    residual = np.zeros(60)
    residual[30] = -1.0
    assert negative_residuals(spectrum, residual, rms=RMS, neg_res_snr=3.0) == 1

    residual = np.zeros(60)
    residual[28:32] = -1.0
    assert negative_residuals(spectrum, residual, rms=RMS, neg_res_snr=3.0) == 1

    residual = np.zeros(60)
    residual[20] = -1.0
    residual[40] = -1.0
    assert negative_residuals(spectrum, residual, rms=RMS, neg_res_snr=3.0) == 2


def test_negative_residuals_requires_sufficient_depth():
    """A negative residual feature above the threshold does not count."""
    spectrum = np.zeros(60)
    residual = np.zeros(60)
    residual[30] = -0.2
    assert negative_residuals(spectrum, residual, rms=RMS, neg_res_snr=3.0) == 0


def test_negative_residuals_requires_fitted_emission():
    """A negative residual feature in a region without fitted emission does
    not count: the data itself carries the negative feature, so the fit did
    not introduce it.
    """
    spectrum = np.zeros(60)
    spectrum[30] = -5.0
    residual = np.zeros(60)
    residual[30] = -1.0
    assert negative_residuals(spectrum, residual, rms=RMS, neg_res_snr=3.0) == 0


def test_negative_residuals_flags_components():
    """Components whose half-FWHM interval contains the residual feature are flagged.

    A signal-free spectrum with a single negative residual spike is the state
    left behind by a fit that placed a phantom component on empty data: the
    residual is data minus model, so a fitted model amplitude of 1.0 at the
    feature position yields exactly -1.0 there. The function receives
    spectrum and residual as independent inputs and never derives one from
    the other.
    """
    spectrum = np.zeros(60)
    residual = np.zeros(60)
    residual[30] = -1.0
    flags = negative_residuals(
        spectrum,
        residual,
        rms=RMS,
        neg_res_snr=3.0,
        get_flags=True,
        fwhms=[8.0, 4.0],
        means=[30.0, 10.0],
    )
    np.testing.assert_array_equal(flags, [1, 0])


def test_goodness_of_fit_aicc_fully_determined_fit():
    """A fully determined fit is computable: it reproduces the data exactly,
    so its reduced chi-square value is zero, and the diverging AICc
    correction maximally penalizes the fit."""
    data = _residual_noise(7)

    rchi2, aicc = goodness_of_fit(data, data, RMS, ncomps_fit=2, get_aicc=True)

    assert rchi2 == 0.0
    assert np.isposinf(aicc)
