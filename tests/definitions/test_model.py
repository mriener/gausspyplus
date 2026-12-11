"""Tests for the Model dataclass (definitions/model.py)."""

import numpy as np
import pytest

from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model
from gausspyplus.definitions.model import Model
from tests.helpers import (
    SPECTRUM_GAUSSIAN,
    SPECTRUM_N_CHANNELS,
    SPECTRUM_RESIDUAL_NOISE,
    SPECTRUM_RMS_NOISE,
    make_spectrum,
)


def make_model(intensity_values=None, parameters=None, **kwargs):
    model = Model(spectrum=make_spectrum(intensity_values=intensity_values, **kwargs))
    if parameters is not None:
        model.parameters = parameters
    return model


def test_model_defaults():
    """An unset model carries None defaults for all fit quantities and empty lists for the logs."""
    model = Model(spectrum=make_spectrum())
    assert model.parameters is None
    assert model.n_components == 0
    assert model.amps is None
    assert model.fwhms is None
    assert model.means is None
    assert model.parameter_uncertainties == []
    assert model.modelled_intensity_values is None
    assert model.residual is None
    assert model.rchi2 is None
    assert model.aicc is None
    assert model.pvalue is None
    assert model.quality_control == []
    assert model.log_of_successful_refits == []
    assert model.new_best_fit is False


def test_model_parameters_setter_splits_parameters():
    """Setting the parameters splits them into per-component amplitudes, FWHM values and mean positions."""
    model = make_model(parameters=[1, 2, 3, 4, 5, 6])
    assert model.n_components == 2
    assert model.amps == [1, 2]
    assert model.fwhms == [3, 4]
    assert model.means == [5, 6]


def test_model_parameters_setter_invalid_length_raises():
    """A parameter list whose length is not divisible by three raises."""
    model = make_model()
    with pytest.raises(Exception, match="One or more fit parameters are missing"):
        model.parameters = [1, 2, 3, 4]


def test_model_parameter_uncertainties():
    """Setting the parameter uncertainties splits them per component; an incomplete list raises."""
    model = make_model()
    assert model.parameter_uncertainties == []
    model.parameter_uncertainties = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert model.amps_uncertainties == [0.1, 0.2]
    assert model.fwhms_uncertainties == [0.3, 0.4]
    assert model.means_uncertainties == [0.5, 0.6]
    with pytest.raises(Exception, match="One or more fit uncertainty parameters are missing"):
        model.parameter_uncertainties = [0.1, 0.2, 0.3, 0.4]


def test_model_computed_fit_properties():
    """Modelled values, residual, rchi2, aicc and pvalue follow from the parameters, the spectrum and its noise."""
    model = make_model(parameters=[1, 12, 50])
    # the modelled intensity values correspond to the Gaussian component (amp=1, fwhm=12, mean=50)
    np.testing.assert_allclose(model.modelled_intensity_values, SPECTRUM_GAUSSIAN)
    # the residual corresponds to the alternating +/-0.05 fake noise pattern
    np.testing.assert_allclose(model.residual, SPECTRUM_RESIDUAL_NOISE)
    # chi2 = sum((residual / rms)^2) over all channels; rchi2 divides by the
    # number of unconstrained samples (n_channels - 3 parameters per component)
    ssr = np.sum(SPECTRUM_RESIDUAL_NOISE**2)
    chi2 = np.sum((SPECTRUM_RESIDUAL_NOISE / SPECTRUM_RMS_NOISE) ** 2)
    n_params = 3  # parameters of the single Gaussian component
    assert np.isclose(model.rchi2, chi2 / (SPECTRUM_N_CHANNELS - n_params))
    # aicc = 2 * (n_params - log-likelihood) + the small-sample correction,
    # with the Gaussian log-likelihood -0.5 * n * ln(ssr / n)
    log_likelihood = -0.5 * SPECTRUM_N_CHANNELS * np.log(ssr / SPECTRUM_N_CHANNELS)
    expected_aicc = 2.0 * (n_params - log_likelihood) + 2.0 * n_params * (n_params + 1.0) / (
        SPECTRUM_N_CHANNELS - n_params - 1.0
    )
    assert np.isclose(model.aicc, expected_aicc)
    # characterization test (deterministic function; any change here indicates a bug, not dependency drift):
    # pvalue from the normality checks of the residual, recorded from the
    # current implementation on the reference stack
    assert np.isclose(model.pvalue, 8.893431635866619e-175, rtol=1e-3, atol=0.0)


def test_model_blended_components():
    """Overlapping components are identified as blended and counted; well-separated ones are not."""
    # components 0 (amp=1, fwhm=10, mean=50) and 1 (amp=5, fwhm=10, mean=55) are blended:
    # their separation (5) is smaller than 0.8493... * min(fwhm) (~8.49); component 2 is well separated
    model = make_model(parameters=[1, 5, 2, 10, 10, 30, 50, 55, 80])
    np.testing.assert_array_equal(model.indices_of_blended_components(), [0, 1])
    assert model.number_of_blended_components() == 1


def test_model_blended_components_sorted_by_amplitude():
    """Blended component indices are sorted by ascending amplitude."""
    # indices of blended components are sorted by ascending amplitude value
    model = make_model(parameters=[5, 1, 10, 10, 50, 55])
    np.testing.assert_array_equal(model.indices_of_blended_components(), [1, 0])


def test_model_no_blended_components():
    """Well-separated components yield no blended components."""
    model = make_model(parameters=[1, 5, 10, 10, 50, 80])
    assert model.indices_of_blended_components().size == 0
    assert model.number_of_blended_components() == 0


def test_model_number_of_negative_residual_peaks():
    """Fit overshoots beyond the spectrum count as negative residual peaks above the required signal-to-noise ratio."""
    # the fitted component (amp=5) overshoots the spectrum (amp=1) by 4 at channel 50,
    # which is counted as a negative residual peak for the default neg_res_snr=3.0
    model = make_model(intensity_values=SPECTRUM_GAUSSIAN, parameters=[5, 12, 50])
    assert model.number_of_negative_residual_peaks() == 1
    # an overshoot of 2.5 is below the default threshold of 3.0 * rms_noise
    model = make_model(intensity_values=SPECTRUM_GAUSSIAN, parameters=[3.5, 12, 50])
    assert model.number_of_negative_residual_peaks() == 0
    # ... but it is picked up for a smaller required signal-to-noise ratio
    assert model.number_of_negative_residual_peaks(neg_res_snr=2.0) == 1


def test_model_number_of_negative_residual_peaks_flat_plateau():
    """A flat multi-channel overshoot counts as a single negative residual
    feature, not one per channel.
    """
    # the spectrum follows the fitted component exactly, except for a flat
    # 5-channel plateau where the fit overshoots the data by 4.0
    channels = np.arange(SPECTRUM_N_CHANNELS)
    fitted = multi_component_gaussian_model(amps=[5.0], fwhms=[12.0], means=[50.0], x=channels)
    intensity_values = fitted.copy()
    intensity_values[48:53] -= 4.0
    model = make_model(intensity_values=intensity_values, parameters=[5, 12, 50])
    assert model.number_of_negative_residual_peaks() == 1


def test_model_log_in_case_of_successful_refit():
    """A successful refit is logged per mode; without new_best_fit nothing is logged."""
    model = make_model()
    # without new_best_fit set, nothing is logged
    model.log_in_case_of_successful_refit(mode="blended")
    assert model.log_of_successful_refits == []
    model.new_best_fit = True
    model.log_in_case_of_successful_refit(mode="positive_residual_peak")
    model.log_in_case_of_successful_refit(mode="negative_residual_peak")
    model.log_in_case_of_successful_refit(mode="broad")
    model.log_in_case_of_successful_refit(mode="blended")
    assert model.log_of_successful_refits == [1, 2, 3, 4]
    # the log can be replaced via the setter
    model.log_of_successful_refits = [4]
    assert model.log_of_successful_refits == [4]


def test_model_quality_control():
    """The quality-control list defaults to empty and accepts replacement."""
    model = make_model()
    assert model.quality_control == []
    model.quality_control = [True, False]
    assert model.quality_control == [True, False]
