"""Tests for the moment masking procedure (processing/moment_masking.py)."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from gausspyplus.decomposition.gaussian_functions import single_component_gaussian_model
from gausspyplus.processing.moment_masking import MomentMask
from tests.helpers import CHANNEL_WIDTH_KMS, RTOL_CLOSE, make_ppv_header

NCHAN, NY, NX = 40, 6, 6  # dimensions of the synthetic moment-masking cube
LINE_LOCATION = (2, 2)  # spectrum containing the synthetic emission line
QUIET_LOCATION = (0, 5)  # pure-noise spectrum far outside the line's kernel
NAN_LOCATION = (0, 0)  # spectrum that is fully masked as invalid
# Gaussian emission line added to the spectrum at LINE_LOCATION
EMISSION_AMP, EMISSION_FWHM, EMISSION_MEAN = 5.0, 3.5, 20.0
NOISE_RMS = 0.05  # standard deviation of the cube's pure-noise spectra


def make_moment_masking_cube():
    """Synthetic cube with one emission line, noise, and one all-NaN spectrum.

    Returns (data, header) with data in FITS axis order (NCHAN, NY, NX). The
    line peak is roughly 100 times the noise level, so it survives the
    moment-masking threshold with certainty for any random draw.
    """
    channels = np.arange(NCHAN, dtype=float)
    data = NOISE_RMS * np.random.default_rng(42).normal(size=(NCHAN, NY, NX))
    data[:, LINE_LOCATION[0], LINE_LOCATION[1]] += single_component_gaussian_model(
        EMISSION_AMP, EMISSION_FWHM, EMISSION_MEAN, channels
    )
    data[:, NAN_LOCATION[0], NAN_LOCATION[1]] = np.nan
    return data, make_ppv_header(nchan=NCHAN, ny=NY, nx=NX)


@pytest.fixture(scope="module")
def moment_masked(tmp_path_factory):
    """MomentMask instance after the full masking procedure ran on the synthetic cube.

    Module-scoped: the masking (smoothing + serial noise determination) is
    shared by the moment-masking and moment-map tests.
    """
    tmp_path = tmp_path_factory.mktemp("moment_masking")
    data, header = make_moment_masking_cube()
    path_to_file = tmp_path / "cube.fits"
    fits.writeto(path_to_file, data, header=header)

    moment_mask = MomentMask()
    moment_mask.path_to_file = path_to_file
    moment_mask.verbose = False
    moment_mask.number_rms_spectra = 12
    moment_mask.use_ncpus = 1  # serial noise determination (pools are unavailable in some environments)
    moment_mask.moment_masking()
    return moment_mask


def test_check_settings(tmp_path):
    """Missing path raises; names and output directory default consistently."""
    with pytest.raises(Exception, match="path_to_file"):
        MomentMask().check_settings()

    moment_mask = MomentMask()
    moment_mask.path_to_file = tmp_path / "dir" / "cube.fits"
    moment_mask.check_settings()
    assert moment_mask.file == "cube.fits"
    assert moment_mask.filename == "cube"
    assert moment_mask.file_extension == ".fits"
    assert moment_mask.output_directory == str(tmp_path / "dir")

    moment_mask = MomentMask()
    moment_mask.path_to_file = tmp_path / "cube.fits"
    moment_mask.output_directory = tmp_path / "moments"
    moment_mask.check_settings()
    assert (tmp_path / "moments").is_dir()


def test_mask_pixels_in_velocity():
    """A thresholded channel unmasks itself and its neighbors within n_v channels."""
    moment_mask = MomentMask()
    moment_mask.n_v = 1
    np.testing.assert_array_equal(
        moment_mask.mask_pixels_in_velocity(np.array([False, True, False, False])),
        [True, True, True, False],
    )
    moment_mask.n_v = 2
    np.testing.assert_array_equal(
        moment_mask.mask_pixels_in_velocity(np.array([False, True, False, False])),
        [True, True, True, True],
    )


def test_moment_masking_final_step():
    """Masked channels keep their values; everything else, including NaNs, is zeroed."""
    moment_mask = MomentMask()
    moment_mask.data = np.ones((3, 2, 2))
    moment_mask.masking_cube = np.zeros((3, 2, 2))
    moment_mask.masking_cube[:, 0, 0] = [0, 1, 1]
    moment_mask.masking_cube[:, 1, 1] = [1, 1, 1]
    moment_mask.nan_mask = np.zeros((3, 2, 2), dtype=bool)
    moment_mask.nan_mask[2, 1, 1] = True
    moment_mask.locations = [(0, 0), (0, 1), (1, 0), (1, 1)]
    moment_mask.moment_masking_final_step()
    np.testing.assert_array_equal(moment_mask.data[:, 0, 0], [0, 1, 1])
    np.testing.assert_array_equal(moment_mask.data[:, 0, 1], 0)
    np.testing.assert_array_equal(moment_mask.data[:, 1, 0], 0)
    np.testing.assert_array_equal(moment_mask.data[:, 1, 1], [1, 1, 0])


def test_get_path_to_output_file(tmp_path):
    """The output path composes the output directory, filename, suffix, and extension."""
    moment_mask = MomentMask()
    moment_mask.filename = "cube"
    moment_mask.output_directory = str(tmp_path)
    assert moment_mask.get_path_to_output_file(suffix="_mom_0_map") == str(tmp_path / "cube_mom_0_map.fits")
    moment_mask.output_directory = None
    assert moment_mask.get_path_to_output_file() is None


def test_moment_masking_end_to_end(moment_masked):
    """Full moment masking of a synthetic cube: the line survives, noise is masked."""
    moment_mask = moment_masked

    # the emission line is preserved at its original (unsmoothed) strength:
    # the line channel keeps most of its peak value, far above the noise level
    peak_channel = int(EMISSION_MEAN)
    assert moment_mask.data[peak_channel, LINE_LOCATION[0], LINE_LOCATION[1]] > 0.8 * EMISSION_AMP
    assert moment_mask.masking_cube[peak_channel, LINE_LOCATION[0], LINE_LOCATION[1]] == 1

    # pure noise stays below the clipping threshold: the spectrum is fully masked
    np.testing.assert_array_equal(moment_mask.data[:, QUIET_LOCATION[0], QUIET_LOCATION[1]], 0)
    assert moment_mask.masking_cube[:, QUIET_LOCATION[0], QUIET_LOCATION[1]].sum() == 0

    # the all-NaN spectrum is zeroed by the final step
    np.testing.assert_array_equal(moment_mask.data[:, NAN_LOCATION[0], NAN_LOCATION[1]], 0)


def test_moment_masking_with_noise_map(tmp_path):
    """Moment masking with a supplied noise map: its rms values are used for the
    thresholding step of the smoothed cube, the line survives and pure noise is
    masked."""
    data, header = make_moment_masking_cube()
    path_to_file = tmp_path / "cube.fits"
    fits.writeto(path_to_file, data, header=header)
    path_to_noise_map = tmp_path / "noise_map.fits"
    fits.writeto(path_to_noise_map, np.full((NY, NX), NOISE_RMS))

    moment_mask = MomentMask()
    moment_mask.path_to_file = path_to_file
    moment_mask.path_to_noise_map = path_to_noise_map
    moment_mask.verbose = False
    moment_mask.moment_masking()

    np.testing.assert_allclose(moment_mask.noiseSmoothedCube, NOISE_RMS)
    peak_channel = int(EMISSION_MEAN)
    assert moment_mask.data[peak_channel, LINE_LOCATION[0], LINE_LOCATION[1]] > 0.8 * EMISSION_AMP
    assert moment_mask.masking_cube[peak_channel, LINE_LOCATION[0], LINE_LOCATION[1]] == 1
    np.testing.assert_array_equal(moment_mask.data[:, QUIET_LOCATION[0], QUIET_LOCATION[1]], 0)


def test_moment_map_spatial_distribution(moment_masked):
    """The moment-0 map covers the grid: NaNs restored at invalid spectra, zeros where masked."""
    moment_masked.make_moment_map(order=0)
    path_to_moment_map = Path(moment_masked.output_directory) / "cube_mom_0_map.fits"
    assert path_to_moment_map.exists()
    moment_data = fits.getdata(path_to_moment_map)
    assert np.isnan(moment_data[NAN_LOCATION])  # all-NaN spectrum restored as NaN
    np.testing.assert_allclose(moment_data[QUIET_LOCATION], 0.0)  # fully masked spectrum
    # the map contains a positive value at the line position (its scale is pinned by the xfail test below)
    assert moment_data[LINE_LOCATION] > 0


@pytest.mark.xfail(
    reason="moment-0 maps come out 1000x too large: _get_moment_map reads velocity_bin after "
    "wcslib renormalized the spectral axis back to m/s, so the integrated intensity is "
    "computed in K*m/s instead of K*km/s",
    strict=True,
)
def test_moment_map_integrated_intensity_in_km_s(moment_masked):
    """The moment-0 value is the summed spectrum times the velocity bin in km/s."""
    moment_masked.make_moment_map(order=0)
    path_to_moment_map = Path(moment_masked.output_directory) / "cube_mom_0_map.fits"
    moment_data = fits.getdata(path_to_moment_map)
    expected = CHANNEL_WIDTH_KMS * np.nansum(moment_masked.data[:, LINE_LOCATION[0], LINE_LOCATION[1]])
    np.testing.assert_allclose(moment_data[LINE_LOCATION], expected, rtol=RTOL_CLOSE)
