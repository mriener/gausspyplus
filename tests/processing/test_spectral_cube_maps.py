"""Tests for the noise, moment-map, PV-map and smoothing functions in processing/spectral_cube_functions.py."""

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

from gausspyplus.processing.spectral_cube_functions import (
    _clip_noise_below_threshold,
    add_noise,
    moment_map,
    pv_map,
    save_fits,
    spatial_smoothing,
    spectral_smoothing,
)
from tests.helpers import RTOL_EXACT, make_ppv_data, make_ppv_header

# Values reused across the tests of this module:
RMS_NOISE = 0.1  # rms of the noise that add_noise adds
NOISE_SEED = 111  # random seed for reproducible noise


def test_add_noise_is_deterministic_per_seed(tmp_path):
    """Seeded noise is reproducible, matches the requested rms, and can be saved to disk."""
    data = make_ppv_data(nchan=50, ny=10, nx=10, seed=99)
    # add_noise modifies the data of the given hdu in place, so each call gets a fresh copy
    noisy_1, _ = add_noise(RMS_NOISE, hdu=fits.PrimaryHDU(data=data.copy()), random_seed=NOISE_SEED)
    noisy_2, _ = add_noise(RMS_NOISE, hdu=fits.PrimaryHDU(data=data.copy()), random_seed=NOISE_SEED)
    np.testing.assert_array_equal(noisy_1, noisy_2)
    assert not np.array_equal(noisy_1, data)

    added_noise = noisy_1 - data
    assert abs(np.mean(added_noise)) < RMS_NOISE / 10.0
    # the true std of the added noise is RMS_NOISE, but the empirical std of a
    # finite sample (5000 draws) scatters by ~1% around it; 10% is a loose, robust window
    np.testing.assert_allclose(np.std(added_noise), RMS_NOISE, rtol=0.1)

    path_to_file = tmp_path / "cube.fits"
    save_fits(data.copy(), make_ppv_header(), path_to_file, verbose=False)
    noisy_from_file, _ = add_noise(RMS_NOISE, path_to_file=path_to_file, random_seed=NOISE_SEED)
    assert noisy_from_file.shape == data.shape

    path_to_output = tmp_path / "cube_w_noise.fits"
    add_noise(RMS_NOISE, hdu=fits.PrimaryHDU(data=data.copy()), save=True, path_to_output_file=path_to_output)
    assert path_to_output.exists()


def test_clip_noise_below_threshold(tmp_path):
    """Values below snr * noise are clipped to zero; values above and NaNs are preserved."""
    data = np.zeros((5, 2, 2))
    data[:, 0, 0] = [10.0, 2.0, -1.0, 5.0, 0.5]  # threshold at snr * 1.0 = 3.0
    data[:, 1, 1] = [1.0, 2.0, 1.0, 2.0, 1.0]  # all below threshold
    data[:, 0, 1] = [np.nan, 2.0, 10.0, np.nan, 1.0]

    noise_map = np.ones((2, 2))
    path_to_noise_map = tmp_path / "noise_map.fits"
    fits.writeto(path_to_noise_map, noise_map, overwrite=True)

    clipped = _clip_noise_below_threshold(data.copy(), snr=3, path_to_noise_map=path_to_noise_map)
    np.testing.assert_allclose(clipped[:, 0, 0], [10.0, 0.0, 0.0, 5.0, 0.0])
    np.testing.assert_allclose(clipped[:, 1, 1], np.zeros(5))
    assert np.isnan(clipped[0, 0, 1])
    np.testing.assert_allclose(clipped[1, 0, 1], 0.0)
    np.testing.assert_allclose(clipped[2, 0, 1], 10.0)


def test_add_noise_saves_next_to_input_by_default(tmp_path):
    """The save without an output path writes the noisy cube next to the input file."""
    path_to_file = tmp_path / "cube.fits"
    save_fits(make_ppv_data(), make_ppv_header(), path_to_file, verbose=False)

    add_noise(RMS_NOISE, path_to_file=path_to_file, save=True)

    assert (tmp_path / "cube_w_noise.fits").exists()


@pytest.mark.xfail(
    reason="the noise estimation without a supplied noise map hands its arguments to the "
    "parallel processing interface in a structure it does not accept, so it crashes before "
    "any noise value is estimated",
    strict=True,
)
def test_clip_noise_below_threshold_without_noise_map():
    """Values are clipped below a per-spectrum noise estimate when no noise map
    is supplied."""
    data = np.zeros((10, 2, 2))

    clipped = _clip_noise_below_threshold(data.copy(), snr=3, use_ncpus=1)

    assert clipped.shape == (10, 2, 2)


# Synthetic line profile of the moment and smoothing tests: a Gaussian with
# its center at LINE_CHANNEL and a standard deviation of LINE_WIDTH channels,
# scaled by the row index so that every pixel carries a different amplitude.

LINE_CHANNEL = 4

LINE_WIDTH = 1.0


def make_line_cube(nchan=10, ny=3, nx=2):
    """Synthetic cube in which every pixel contains the same Gaussian line profile."""
    channels = np.arange(nchan)
    profile = np.exp(-0.5 * ((channels - LINE_CHANNEL) / LINE_WIDTH) ** 2)
    cube = np.zeros((nchan, ny, nx))
    for ypos in range(ny):
        for xpos in range(nx):
            cube[:, ypos, xpos] = (ypos + 1) * profile
    return cube


def test_moment_map_orders():
    """The first moment is the intensity-weighted mean position of the line and
    the second moment its intensity-weighted deviation, both in the requested
    velocity unit."""
    header = make_ppv_header()
    hdu = fits.PrimaryHDU(data=make_line_cube(), header=header)
    m_per_s_to_km_s = (u.m / u.s).to(u.km / u.s)

    moment1 = moment_map(hdu=hdu, order=1)
    expected_position = (header["CRVAL3"] + header["CDELT3"] * LINE_CHANNEL) * m_per_s_to_km_s
    np.testing.assert_allclose(moment1.data[0, 0], expected_position, rtol=1e-2)
    assert moment1.header["BUNIT"].strip() == "km / s"

    moment2 = moment_map(hdu=hdu, order=2)
    expected_deviation = header["CDELT3"] * m_per_s_to_km_s * LINE_WIDTH
    np.testing.assert_allclose(moment2.data[0, 0], expected_deviation, rtol=1e-2)


@pytest.mark.xfail(
    reason="moment-0 maps come out 1000x too large: the velocity bin is read after the WCS "
    "round trip renormalized the spectral axis back to m/s, so the integrated intensity is "
    "computed in the native unit instead of the requested one",
    strict=True,
)
def test_moment_map_integrated_intensity_in_requested_unit():
    """The moment-0 value is the summed spectrum times the velocity bin in the
    requested velocity unit."""
    header = make_ppv_header()
    cube = make_line_cube()
    hdu = fits.PrimaryHDU(data=cube, header=header)

    moment0 = moment_map(hdu=hdu, order=0, vel_unit=u.km / u.s)

    velocity_bin_km_s = header["CDELT3"] * (u.m / u.s).to(u.km / u.s)
    np.testing.assert_allclose(moment0.data[0, 0], velocity_bin_km_s * np.nansum(cube[:, 0, 0]), rtol=1e-2)


def test_moment_map_from_path_with_slice_and_save(tmp_path):
    """A moment map of a subcube read from a file is cut to the subcube's
    spatial shape and the save without an output path writes next to the input
    file."""
    path_to_file = tmp_path / "cube.fits"
    save_fits(make_ppv_data(), make_ppv_header(), path_to_file, verbose=False)
    slice_params = [slice(0, 6), slice(0, 2), slice(0, 3)]

    moment0 = moment_map(path_to_file=path_to_file, slice_params=slice_params, save=True)

    assert moment0.data.shape == (2, 3)
    assert (tmp_path / "cubemom0_map.fits").exists()  # default filename glues stem and suffix


def test_moment_map_with_noise_threshold(tmp_path):
    """With the noise threshold applied, the moment map is computed from the
    clipped data."""
    path_to_noise_map = tmp_path / "noise_map.fits"
    save_fits(np.full((5, 5), 0.1), make_ppv_header(nchan=1), path_to_noise_map, verbose=False)
    hdu = fits.PrimaryHDU(data=make_ppv_data(), header=make_ppv_header())

    moment0 = moment_map(hdu=hdu, order=0, apply_noise_threshold=True, path_to_noise_map=path_to_noise_map, snr=3)

    assert moment0.data.shape == (5, 5)


def test_pv_map():
    """The PV map integrates the cube over the latitude or the longitude axis;
    the velocity axis becomes the second header axis."""
    data = make_ppv_data()
    hdu = fits.PrimaryHDU(data=data, header=make_ppv_header())

    pv = pv_map(hdu=hdu)
    assert pv.data.shape == (data.shape[0], data.shape[2])
    np.testing.assert_allclose(pv.data, np.nansum(data, axis=1), rtol=RTOL_EXACT)
    assert pv.header["CTYPE1"].strip() == ""
    assert pv.header["CRPIX1"] == hdu.header["CRPIX1"]

    pv_lng = pv_map(hdu=hdu, sum_over_latitude=False, comments=["pv comment"])
    assert pv_lng.data.shape == (data.shape[0], data.shape[1])
    np.testing.assert_allclose(pv_lng.data, np.nansum(data, axis=2), rtol=RTOL_EXACT)
    assert pv_lng.header["CRPIX1"] == hdu.header["CRPIX2"]
    assert pv_lng.header["COMMENT"] == "pv comment"


@pytest.mark.xfail(
    reason="the spectral axis of the PV map keeps the native unit of the cube: the requested "
    "velocity unit is not applied because the WCS round trip renormalizes velocity axes back "
    "to m/s",
    strict=True,
)
def test_pv_map_velocity_axis_in_requested_unit():
    """The velocity axis of the PV map is converted to the requested unit."""
    hdu = fits.PrimaryHDU(data=make_ppv_data(), header=make_ppv_header())

    pv = pv_map(hdu=hdu, vel_unit=u.km / u.s)

    velocity_increment_km_s = abs(hdu.header["CDELT3"]) * (u.m / u.s).to(u.km / u.s)
    np.testing.assert_allclose(abs(pv.header["CDELT2"]), velocity_increment_km_s, rtol=RTOL_EXACT)


def test_pv_map_from_path_with_slice_and_save(tmp_path):
    """A PV map of a subcube read from a file is cut to the subcube's shape
    and the save without an output path writes next to the input file."""
    path_to_file = tmp_path / "cube.fits"
    save_fits(make_ppv_data(), make_ppv_header(), path_to_file, verbose=False)
    path_to_noise_map = tmp_path / "noise_map.fits"
    save_fits(np.full((5, 5), 0.1), make_ppv_header(nchan=1), path_to_noise_map, verbose=False)
    slice_params = [slice(0, 6), slice(0, 3), slice(0, 4)]

    pv = pv_map(
        path_to_file=path_to_file,
        slice_params=slice_params,
        apply_noise_threshold=True,
        path_to_noise_map=path_to_noise_map,
        snr=3,
        save=True,
    )

    assert pv.data.shape == (6, 4)
    assert (tmp_path / "cube_pv.fits").exists()


def test_spatial_smoothing_2d_map(tmp_path):
    """A 2D map is smoothed to the target resolution: the peak spreads out, a
    non-circular beam is set to the circular target beam, and the smoothing is
    recorded in the header."""
    data = np.zeros((5, 5))
    data[2, 2] = 10.0
    header = make_ppv_header(nchan=1, ny=5, nx=5)
    header["BMAJ"] = 0.01
    header["BMIN"] = 0.02
    target_resolution = 0.02 * u.deg

    with pytest.warns(UserWarning, match="BMAJ != BMIN"):
        smoothed, header_out = spatial_smoothing(
            data.copy(), header, current_resolution=0.01 * u.deg, target_resolution=target_resolution, verbose=False
        )

    assert smoothed.max() < data.max()
    assert header_out["BMAJ"] == target_resolution.value
    assert header_out["BMIN"] == target_resolution.value
    assert "spatially smoothed" in header_out["COMMENT"][-1]

    path_to_output_file = tmp_path / "smoothed.fits"
    spatial_smoothing(
        data.copy(),
        header,
        current_resolution=0.01 * u.deg,
        target_resolution=target_resolution,
        save=True,
        path_to_output_file=path_to_output_file,
        verbose=False,
    )
    assert path_to_output_file.exists()


def test_spatial_smoothing_default_target():
    """Without a target resolution the map is smoothed to twice the current resolution."""
    data = np.zeros((5, 5))
    data[2, 2] = 10.0
    header = make_ppv_header(nchan=1, ny=5, nx=5)

    with pytest.warns(UserWarning, match="No smoothing resolution"):
        smoothed, _ = spatial_smoothing(data.copy(), header, current_resolution=0.01 * u.deg, verbose=False)

    assert smoothed.max() < data.max()


def test_spectral_smoothing_default_target_and_save(tmp_path):
    """Without a target resolution the cube is smoothed to twice the current
    resolution and the save writes the smoothed cube to the output path."""
    header = make_ppv_header()
    data = make_line_cube()
    channel_width = header["CDELT3"] * (u.m / u.s)

    with pytest.warns(UserWarning, match="No smoothing resolution"):
        smoothed, header_out = spectral_smoothing(data.copy(), header, current_resolution=channel_width, verbose=False)

    assert smoothed.max() < data.max()
    assert "spectrally smoothed" in header_out["COMMENT"][-1]

    path_to_output_file = tmp_path / "smoothed.fits"
    spectral_smoothing(
        data.copy(),
        header,
        current_resolution=channel_width,
        save=True,
        path_to_output_file=path_to_output_file,
        verbose=False,
    )
    assert path_to_output_file.exists()


def test_clip_noise_below_threshold_edge_cases(tmp_path):
    """A spectrum that exactly matches the threshold everywhere is zeroed; a
    spectrum above the threshold everywhere keeps the threshold subtraction
    (the branch is a placeholder that does not add the threshold back)."""
    data = np.zeros((5, 2, 2))
    data[:, 0, 0] = 3.0  # exactly at the threshold of snr * 1.0
    data[:, 1, 1] = 10.0  # above the threshold in every channel

    path_to_noise_map = tmp_path / "noise_map.fits"
    fits.writeto(path_to_noise_map, np.ones((2, 2)), overwrite=True)

    clipped = _clip_noise_below_threshold(data.copy(), snr=3, path_to_noise_map=path_to_noise_map)

    np.testing.assert_array_equal(clipped[:, 0, 0], np.zeros(5))
    np.testing.assert_array_equal(clipped[:, 1, 1], data[:, 1, 1] - 3.0)
