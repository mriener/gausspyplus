"""Tests for the Spectrum dataclass (definitions/spectrum.py)."""

import numpy as np

from gausspyplus.definitions.spectrum import Spectrum
from tests.helpers import SPECTRUM_N_CHANNELS, SPECTRUM_RMS_NOISE, make_spectrum


def test_spectrum_construction():
    """The channel count and per-channel noise values follow from the constructor arguments."""
    spectrum = make_spectrum()
    assert spectrum.n_channels == SPECTRUM_N_CHANNELS
    np.testing.assert_array_equal(spectrum.noise_values, np.full(SPECTRUM_N_CHANNELS, SPECTRUM_RMS_NOISE))


def test_spectrum_noise_values_is_cached():
    """The noise values are a cached property: later rms_noise changes do not affect them."""
    spectrum = make_spectrum()
    noise_values = spectrum.noise_values
    # cached_property: later changes to rms_noise do not affect the cached noise values
    spectrum.rms_noise = 99.0
    np.testing.assert_array_equal(spectrum.noise_values, noise_values)
    # a freshly created spectrum reflects the new rms_noise value
    np.testing.assert_array_equal(make_spectrum().noise_values, np.full(SPECTRUM_N_CHANNELS, SPECTRUM_RMS_NOISE))


def test_spectrum_signal_mask():
    """The signal mask covers the signal intervals minus the noise spike intervals."""
    spectrum = make_spectrum(intensity_values=np.arange(10.0), channels=np.arange(10), signal_intervals=[[2, 5]])
    np.testing.assert_array_equal(spectrum.signal_mask, [False, False, True, True, True] + [False] * 5)
    # noise spike intervals are removed from the signal mask
    spectrum = Spectrum(
        intensity_values=np.arange(10.0),
        channels=np.arange(10),
        rms_noise=1.0,
        signal_intervals=[[0, 10]],
        noise_spike_intervals=[[7, 9]],
    )
    np.testing.assert_array_equal(spectrum.signal_mask, [True] * 7 + [False] * 2 + [True])


def test_spectrum_signal_mask_is_none_without_signal_intervals():
    """Without signal intervals the signal mask is None, even with noise spike intervals given."""
    # without signal_intervals the signal mask is None, even if noise_spike_intervals are given
    spectrum = Spectrum(
        intensity_values=np.arange(10.0),
        channels=np.arange(10),
        rms_noise=1.0,
        noise_spike_intervals=[[7, 9]],
    )
    assert spectrum.signal_mask is None


def test_spectrum_noise_spike_mask():
    """The noise spike mask covers the full spectrum except the noise spike intervals."""
    # the noise spike mask covers the full spectrum except for the noise spike intervals
    spectrum = Spectrum(
        intensity_values=np.arange(10.0),
        channels=np.arange(10),
        rms_noise=1.0,
        noise_spike_intervals=[[7, 9]],
    )
    np.testing.assert_array_equal(spectrum.noise_spike_mask, [True] * 7 + [False] * 2 + [True])
    # without noise_spike_intervals the mask is None
    assert make_spectrum(intensity_values=np.arange(10.0), channels=np.arange(10)).noise_spike_mask is None
