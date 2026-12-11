"""Tests for the fit-improvement logic in decomposition/gp_plus.py.

get_best_fit_model discards fit components that violate the quality control
criteria and refits the remaining components. These refits must keep the
parameter bounds of the surviving components: the bounds are pruned alongside
the removed components and propagated to the refit and to the returned model.
The pipeline golden values in test_pipeline.py cannot pin this behaviour
tightly, because their fit-sum tolerances are deliberately loose enough to
absorb cross-platform drift of marginally degenerate refits (see the module
docstring there).
"""

import numpy as np
import pytest

from gausspyplus.definitions.model import Model
from gausspyplus.definitions.spectrum import Spectrum
from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model
from gausspyplus.decomposition.gp_plus import (
    _check_for_blended_feature,
    _check_params_fit,
    _check_which_gaussian_contains_feature,
    _perform_least_squares_fit,
    _remove_components_above_max_ncomps,
    _replace_gaussian_with_two_new_ones,
    check_for_negative_residual,
    get_best_fit_model,
)
from tests.helpers import (
    LINE_AMP,
    LINE_FWHM,
    LINE_MEAN,
    LINE_N_CHANNELS,
    RTOL_EXACT,
    SEPARATION_FACTOR,
    make_improve_fit_settings,
)

N_CHANNELS = LINE_N_CHANNELS
RMS_NOISE = 0.1
BLEND_SEED = 42  # seed of the noise on the blended-feature spectrum


def _settings_improve_fit(**overrides):
    """Fit-improvement settings of the stage defaults, with the optional refit
    stages disabled."""
    values = {
        "max_amp_factor": 2.0,
        "refit_neg_res_peak": False,
        "refit_broad": False,
        "refit_blended": False,
    }
    values.update(overrides)
    return make_improve_fit_settings(**values)


def _spectrum(intensity_values=None, **kwargs):
    """Spectrum on the default channel grid, optionally with signal intervals."""
    if intensity_values is None:
        intensity_values = np.zeros(N_CHANNELS)
    values = {
        "intensity_values": intensity_values,
        "channels": np.arange(N_CHANNELS, dtype=float),
        "rms_noise": RMS_NOISE,
    }
    values.update(kwargs)
    return Spectrum(**values)


def test_quality_control_refit_keeps_component_bounds():
    """A refit triggered by quality control keeps and prunes the bounds.

    The fit for the second component fails the signal-to-noise criterion, so
    the component is discarded and the first component is refit. The refit and
    the returned model must carry the first component's bounds.
    """
    channels = np.arange(100, dtype=float)
    # A single Gaussian component with a small deterministic perturbation:
    # the fit converges to it deterministically on every platform.
    intensity_values = multi_component_gaussian_model([1.0], [6.0], [50.0], channels)
    intensity_values = intensity_values + 0.001 * np.sin(channels / 5.0)
    spectrum = Spectrum(intensity_values=intensity_values, channels=channels, rms_noise=0.1)

    # The second component sits on a signal-free region of the spectrum; its
    # mean is confined there via the bounds, so the fit drives its amplitude
    # to zero and it fails the snr_fit criterion.
    params_fit = [1.0, 0.01, 6.0, 4.0, 50.0, 10.0]
    params_min = [0.0, 0.0, 2.0, 0.5, 45.0, 5.0]
    params_max = [2.0, 2.0, 8.0, 5.0, 55.0, 15.0]

    model = get_best_fit_model(
        model=Model(spectrum=spectrum),
        params_fit=params_fit,
        settings_improve_fit=_settings_improve_fit(),
        params_min=params_min,
        params_max=params_max,
    )

    # The signal-to-noise criterion (quality control flag 2) discarded the
    # second component and triggered a refit of the first one.
    assert model.n_components == 1
    assert 2 in model.quality_control

    # The bounds were pruned to the surviving component and propagated to the
    # refit and to the returned model.
    assert model.parameters_min_values == pytest.approx([0.0, 2.0, 45.0])
    assert model.parameters_max_values == pytest.approx([2.0, 8.0, 55.0])

    # The refit converged to the underlying component and stayed within its
    # bounds.
    assert model.amps == pytest.approx([1.0], rel=1e-2)
    assert model.fwhms == pytest.approx([6.0], rel=1e-2)
    assert model.means == pytest.approx([50.0], rel=1e-2)
    assert 2.0 <= model.fwhms[0] <= 8.0


def test_perform_least_squares_fit_handles_unfittable_spectrum():
    """A spectrum that cannot be fitted yields an empty fit solution."""
    spectrum = _spectrum(intensity_values=np.full(N_CHANNELS, np.nan))
    result = _perform_least_squares_fit(
        spectrum=spectrum,
        params_fit=[LINE_AMP, LINE_FWHM, LINE_MEAN],
        settings_improve_fit=_settings_improve_fit(),
        params_min=None,
        params_max=None,
    )
    assert result == ([], [], 0)


def test_remove_components_above_max_ncomps_is_noop_below_limit():
    """Below the maximum component count nothing is removed."""
    params_fit = [1.0, 1.0, 4.0, 2.0, 25.0, 50.0]
    remove_indices, quality_control = _remove_components_above_max_ncomps(
        params_fit=params_fit, ncomps_max=2, remove_indices=[], quality_control=[]
    )
    assert remove_indices == []
    assert quality_control == []


def test_remove_components_above_max_ncomps_removes_weakest_first():
    """Above the maximum component count the weakest components (by
    integrated intensity) are removed first until the limit is satisfied."""
    # four components with integrated intensities increasing with their index
    params_fit = [1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 8.0, 16.0, 25.0, 50.0, 75.0, 90.0]
    remove_indices, quality_control = _remove_components_above_max_ncomps(
        params_fit=params_fit, ncomps_max=2, remove_indices=[], quality_control=[]
    )
    assert remove_indices == [1, 0]
    assert quality_control == [6, 6]


def test_remove_components_above_max_ncomps_respects_existing_removals():
    """Already-removed components are skipped and only as many additional
    components are removed as the limit requires."""
    params_fit = [1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 8.0, 16.0, 25.0, 50.0, 75.0, 90.0]
    remove_indices, quality_control = _remove_components_above_max_ncomps(
        params_fit=params_fit, ncomps_max=2, remove_indices=[1], quality_control=[]
    )
    assert remove_indices == [1, 0]
    assert quality_control == [6]


@pytest.mark.parametrize(
    "params_fit, settings_overrides, expected_flag, spectrum_kwargs",
    [
        # FWHM above the maximum
        ([LINE_AMP, 8.0, LINE_MEAN], {"max_fwhm": 5.0}, 0, {}),
        # FWHM below the minimum
        ([LINE_AMP, 6.0, LINE_MEAN], {"min_fwhm": 10.0}, 1, {}),
        # amplitude below the required fit signal-to-noise
        ([0.1, 6.0, LINE_MEAN], {}, 2, {}),
        # significance below the required minimum
        ([0.2, 1.0, LINE_MEAN], {}, 3, {}),
        # mean position outside the channel range
        ([LINE_AMP, 6.0, 120.0], {}, 4, {}),
        # mean position outside the signal intervals and no signal there
        ([LINE_AMP, 6.0, 80.0], {}, 5, {"signal_intervals": [(40, 60)]}),
    ],
    ids=["max_fwhm", "min_fwhm", "snr_fit", "significance", "mean_outside_channels", "mean_outside_signal"],
)
def test_check_params_fit_removals(params_fit, settings_overrides, expected_flag, spectrum_kwargs):
    """Components violating one of the quality criteria are removed, the fit
    is redone, and the violated criterion is logged in the quality control."""
    spectrum = _spectrum(**spectrum_kwargs)
    out = _check_params_fit(
        spectrum=spectrum,
        params_fit=params_fit,
        params_errs=[0.1] * len(params_fit),
        settings=_settings_improve_fit(**settings_overrides),
        quality_control=[],
        params_min=None,
        params_max=None,
    )
    _, _, ncomps_fit, _, _, quality_control, refit = out
    assert ncomps_fit == 0
    assert quality_control == [expected_flag]
    assert refit


def test_check_params_fit_enforces_max_ncomps():
    """Valid components are removed until the maximum component count is
    reached, weakest first, and the fit is redone."""
    out = _check_params_fit(
        spectrum=_spectrum(),
        params_fit=[1.0, 0.5, 6.0, 4.0, 40.0, 60.0],
        params_errs=[0.1] * 6,
        settings=_settings_improve_fit(max_ncomps=1),
        quality_control=[],
        params_min=None,
        params_max=None,
    )
    _, _, ncomps_fit, _, _, quality_control, refit = out
    assert ncomps_fit == 1
    assert quality_control == [6]
    assert refit


def test_check_params_fit_accepts_valid_component():
    """A component satisfying all quality criteria is kept and no refit happens."""
    out = _check_params_fit(
        spectrum=_spectrum(),
        params_fit=[LINE_AMP, 6.0, LINE_MEAN],
        params_errs=[0.1],
        settings=_settings_improve_fit(),
        quality_control=[],
        params_min=None,
        params_max=None,
    )
    _, _, ncomps_fit, _, _, quality_control, refit = out
    assert ncomps_fit == 1
    assert quality_control == []
    assert not refit


def test_check_which_gaussian_contains_feature():
    """The index of the Gaussian whose interval contains the feature range is
    returned; among several containing Gaussians the broadest one is picked."""
    # feature range (40, 60): the interval of the Gaussian (46, 54) does not
    # contain it, the interval (30, 70) does
    assert _check_which_gaussian_contains_feature(40, 60, fwhms_fit=[4.0], offsets_fit=[50.0]) is None
    assert _check_which_gaussian_contains_feature(40, 60, fwhms_fit=[20.0], offsets_fit=[50.0]) == 0
    assert _check_which_gaussian_contains_feature(40, 60, fwhms_fit=[20.0, 40.0], offsets_fit=[50.0, 50.0]) == 1


def test_replace_gaussian_with_two_new_ones_without_index():
    """Without an index of a component to replace the parameters are returned unchanged."""
    spectrum = _spectrum()
    params_fit = [LINE_AMP, LINE_FWHM, LINE_MEAN]
    result = _replace_gaussian_with_two_new_ones(
        spectrum=spectrum,
        snr=3.0,
        significance=5.0,
        params_fit=params_fit,
        exclude_idx=None,
        offset=LINE_MEAN,
    )
    assert result is params_fit


def test_check_for_negative_residual_query_modes():
    """The number of negative residual features and the index of the Gaussian
    causing them can be queried; a model without components has neither."""
    model = Model(spectrum=_spectrum())
    model.parameters = []
    assert check_for_negative_residual(model, _settings_improve_fit(), get_count=True) == 0
    assert check_for_negative_residual(model, _settings_improve_fit(), get_idx=True) is None
    assert check_for_negative_residual(model, _settings_improve_fit()) is model


def test_check_for_negative_residual_finds_feature():
    """A fitted Gaussian over signal-free data produces a negative residual
    feature; it is counted and attributed to the Gaussian causing it."""
    model = Model(spectrum=_spectrum())
    model.parameters = [LINE_AMP, LINE_FWHM, LINE_MEAN]
    settings = _settings_improve_fit()
    assert check_for_negative_residual(model, settings, get_count=True) == 1
    assert check_for_negative_residual(model, settings, get_idx=True) == 0


def test_check_for_negative_residual_without_feature_returns_model():
    """Without negative residual features the model is returned unchanged."""
    intensity_values = multi_component_gaussian_model(
        [LINE_AMP], [LINE_FWHM], [LINE_MEAN], np.arange(N_CHANNELS, dtype=float)
    )
    model = Model(spectrum=_spectrum(intensity_values=intensity_values))
    model.parameters = [LINE_AMP, LINE_FWHM, LINE_MEAN]
    settings = _settings_improve_fit()
    assert check_for_negative_residual(model, settings, get_count=True) == 0
    assert check_for_negative_residual(model, settings) is model


def _model_with_two_negative_dips(amps, fwhms, means):
    """Model whose residual contains two distinct fit-introduced negative
    features: a deeper dip around channel 21 and a shallower one around
    channel 50.

    The alternating +0.02/-0.02 values act as a noise floor: without it the
    tails of the two dips merge into a single connected negative region.
    """
    channels = np.arange(N_CHANNELS, dtype=float)
    dip_amps, dip_fwhms, dip_means = [-0.42, -0.45], [4.0, 9.0], [50.0, 21.0]
    model_values = multi_component_gaussian_model(amps, fwhms, means, channels)
    dips = multi_component_gaussian_model(dip_amps, dip_fwhms, dip_means, channels)
    noise_floor = 0.02 * np.where(channels % 2 == 0, 1.0, -1.0)
    model = Model(spectrum=_spectrum(model_values + dips + noise_floor))
    model.parameters = amps + fwhms + means
    return model


def test_check_for_negative_residual_get_idx_skips_unspanned_feature():
    """The index query skips residual features that no fit component spans:
    with a deeper unspanned dip and a shallower spanned one, the component
    spanning the shallower dip is returned."""
    model = _model_with_two_negative_dips(amps=[LINE_AMP, 1.0], fwhms=[LINE_FWHM, 3.0], means=[LINE_MEAN, 21.0])
    settings = _settings_improve_fit()
    assert check_for_negative_residual(model, settings, get_count=True) == 2
    assert check_for_negative_residual(model, settings, get_idx=True) == 0


def test_check_for_negative_residual_all_features_unspanned():
    """If no fit component spans any residual feature, no component can be
    replaced: the index query returns None and the model query returns the
    model unchanged."""
    model = _model_with_two_negative_dips(amps=[LINE_AMP, 1.0], fwhms=[3.0, 3.0], means=[LINE_MEAN, 21.0])
    settings = _settings_improve_fit()
    assert check_for_negative_residual(model, settings, get_count=True) == 2
    assert check_for_negative_residual(model, settings, get_idx=True) is None
    assert check_for_negative_residual(model, settings) is model


def test_check_for_blended_feature_keeps_good_fit():
    """Two blended components that already fit their spectrum exactly are
    kept: the attempted refits do not improve the AICc value."""
    channels = np.arange(N_CHANNELS, dtype=float)
    rng = np.random.default_rng(BLEND_SEED)
    amps, fwhms, means = [1.0, 0.8], [6.0, 6.0], [48.0, 52.0]
    intensity_values = multi_component_gaussian_model(amps, fwhms, means, channels)
    intensity_values = intensity_values + 0.02 * rng.normal(size=N_CHANNELS)
    spectrum = _spectrum(intensity_values=intensity_values, rms_noise=0.02)
    model = Model(spectrum=spectrum)
    model.parameters = amps + fwhms + means
    assert len(model.indices_of_blended_components(SEPARATION_FACTOR)) == 2

    result = _check_for_blended_feature(model, _settings_improve_fit())
    assert result.n_components == 2
    assert not result.new_best_fit
    np.testing.assert_allclose(result.amps, amps, rtol=RTOL_EXACT)
    np.testing.assert_allclose(result.fwhms, fwhms, rtol=RTOL_EXACT)
    np.testing.assert_allclose(result.means, means, rtol=RTOL_EXACT)
