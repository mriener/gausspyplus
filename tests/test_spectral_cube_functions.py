"""Tests for the helper functions in processing/spectral_cube_functions.py."""

import os

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c as speed_of_light
from astropy.io import fits
from astropy.wcs import WCS

from gausspyplus.processing.spectral_cube_functions import (
    _change_wcs_header_reproject,
    _check_if_all_values_are_none,
    _check_if_value_is_none,
    _clip_noise_below_threshold,
    _correct_header_velocity,
    _get_axis,
    _get_field_data,
    _get_field_header,
    _get_reproject_params,
    _get_slices,
    _transform_header_from_crota_to_pc,
    add_noise,
    change_header,
    combine_fields,
    correct_header,
    get_list_slice_params,
    get_path_to_output_file,
    get_slice_parameters,
    get_spectral_axis,
    make_subcube,
    moment_map,
    open_fits_file,
    pv_map,
    remove_additional_axes,
    return_hdu_options,
    save_fits,
    spatial_smoothing,
    spectral_smoothing,
    swap_axes,
    transform_coordinates_to_pixel,
    update_header,
)
from tests.helpers import RTOL_CLOSE, RTOL_EXACT, make_ppv_data, make_ppv_header

# Values reused across the tests of this module:
CROTA_DEG = 30.0  # nonzero header rotation, converted to PC*_* matrix keywords
RMS_NOISE = 0.1  # rms of the noise that add_noise adds
NOISE_SEED = 111  # random seed for reproducible noise


def test_check_if_value_is_none():
    """Raises only if the condition is True and no value is supplied."""
    with pytest.raises(Exception, match="Need to specify 'value' for 'condition'=True"):
        _check_if_value_is_none(True, None, "condition", "value")
    _check_if_value_is_none(False, None, "condition", "value")
    _check_if_value_is_none(True, 5, "condition", "value")


def test_check_if_all_values_are_none():
    """Raises only if both values are None."""
    with pytest.raises(Exception, match="Need to specify either 'value1' or 'value2'"):
        _check_if_all_values_are_none(None, None, "value1", "value2")
    _check_if_all_values_are_none(None, 1, "value1", "value2")
    _check_if_all_values_are_none(1, None, "value1", "value2")


def test_transform_header_from_crota_to_pc_zero_rotation():
    """A CROTA1 of 0 only triggers the removal of the CROTA* keywords."""
    header = make_ppv_header()
    header["CROTA1"] = 0.0
    with pytest.warns(UserWarning, match="value 0"):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA1" not in header.keys()
    assert "PC1_1" not in header.keys()


def test_transform_header_from_crota_to_pc_nonzero_rotation():
    """A nonzero CROTA1 is converted into PC*_* matrix keywords."""
    header = make_ppv_header()
    header["CROTA1"] = CROTA_DEG
    crota = np.radians(CROTA_DEG)
    with pytest.warns(UserWarning):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA1" not in header.keys()
    np.testing.assert_allclose(header["PC1_1"], np.cos(crota), rtol=RTOL_EXACT)
    np.testing.assert_allclose(
        header["PC1_2"], -(header["CDELT2"] / header["CDELT1"]) * np.sin(crota), rtol=RTOL_EXACT
    )
    np.testing.assert_allclose(header["PC2_1"], (header["CDELT1"] / header["CDELT1"]) * np.sin(crota), rtol=RTOL_EXACT)
    np.testing.assert_allclose(header["PC2_2"], np.cos(crota), rtol=RTOL_EXACT)


def test_correct_header_velocity():
    """CTYPE3 'VELOCITY' is renamed to 'VELO-LSR'."""
    header = make_ppv_header()
    header["CTYPE3"] = "VELOCITY"
    header = _correct_header_velocity(header)
    assert header["CTYPE3"] == "VELO-LSR"


def test_correct_header_velocity_frequency_axis():
    """A frequency-referenced spectral axis is converted to radio velocities in km/s."""
    header = make_ppv_header()
    restfreq = 1.420405752e9
    header["CTYPE3"] = "FREQ"
    header["CUNIT3"] = "Hz"
    header["RESTFRQ"] = restfreq
    header["CRVAL3"] = restfreq - 1.0e5
    header["CDELT3"] = -2.5e3
    header = _correct_header_velocity(header)
    c_kms = speed_of_light.to(u.km / u.s).value
    expected_crval3 = c_kms * (1.0 - (restfreq - 1.0e5) / restfreq)
    expected_cdelt3 = c_kms * (1.0 - (restfreq - 2.5e3) / restfreq)
    # astropy's doppler_radio equivalency and the closed-form radio velocity
    # agree only to ~1e-4 (different rounding paths through the unit engine)
    assert header["CTYPE3"] == "VELOCITY"
    assert header["CUNIT3"] == "km / s"
    np.testing.assert_allclose(header["CRVAL3"], expected_crval3, rtol=1e-4)
    np.testing.assert_allclose(header["CDELT3"], expected_cdelt3, rtol=1e-4)


def test_correct_header_fills_missing_and_invalid_keywords():
    """Missing or invalid check keywords are set to their default values."""
    header = make_ppv_header()
    del header["BUNIT"]
    del header["CUNIT3"]
    header["CUNIT1"] = "not_a_unit"
    with pytest.warns(UserWarning):
        header = correct_header(header)
    assert header["BUNIT"] == "K"
    assert header["CUNIT1"] == "deg"
    assert header["CUNIT3"] == "m/s"


def test_correct_header_keep_only_wcs_keywords():
    """Non-WCS keywords are stripped while the NAXIS keywords are retained."""
    header = make_ppv_header()
    header["OBSERVER"] = "someone"
    header = correct_header(header, keep_only_wcs_keywords=True)
    assert "OBSERVER" not in header.keys()
    assert header["NAXIS"] == 3
    assert header["NAXIS3"] == 10


def test_update_header():
    """Comments, removed, added, and updated keywords and metadata are written to the header."""
    header = make_ppv_header()
    header["COMMENT"] = "old comment"
    header["OBSERVER"] = "someone"
    header = update_header(
        header,
        comments=["a comment"],
        remove_keywords=["OBSERVER"],
        update_keywords={"BUNIT": [(None, "mK")]},
        add_keywords={"TELESCOP": "custom"},
        remove_old_comments=True,
        write_meta=True,
    )
    assert "OBSERVER" not in header.keys()
    assert header["BUNIT"] == "mK"
    assert header["TELESCOP"] == "custom"
    assert "AUTHOR" in header.keys()
    assert "ORIGIN" in header.keys()
    assert "DATE" in header.keys()
    comments = [header["COMMENT"][i] for i in range(len(header["COMMENT"]))]
    assert "old comment" not in comments
    assert "a comment" in comments


def test_remove_additional_axes():
    """A leading extra axis (e.g. Stokes) is removed from data and header."""
    w = WCS(naxis=4)
    w.wcs.ctype = ["RA---GLS", "DEC--GLS", "VELO-LSR", "STOKES"]
    w.wcs.cdelt = [0.01, 0.02, 0.5, 1.0]
    w.wcs.crpix = [3.0, 3.0, 1.0, 1.0]
    w.wcs.crval = [49.5, -0.5, 10.0, 1.0]
    header = w.to_header()
    header["NAXIS"] = 4
    header["NAXIS1"] = 5
    header["NAXIS2"] = 5
    header["NAXIS3"] = 10
    header["NAXIS4"] = 1
    header["BUNIT"] = "K"
    data = make_ppv_data()
    data_4d = data[np.newaxis]

    data_out, header_out = remove_additional_axes(data_4d, header)
    assert data_out.shape == (10, 5, 5)
    assert header_out["NAXIS"] == 3
    assert "NAXIS4" not in header_out.keys()

    # already-conforming data and header are returned unchanged
    header = make_ppv_header()
    data_out, header_out = remove_additional_axes(data.copy(), header.copy())
    assert data_out.shape == data.shape
    assert header_out["NAXIS"] == 3


def test_swap_axes():
    """Axes of data and header are swapped consistently; CD matrix headers are rejected."""
    header = make_ppv_header()
    data = make_ppv_data()
    # snapshot the original values: swap_axes rewrites the given header in place
    original = {key: header[key] for key in ("CDELT1", "CDELT2", "CDELT3", "CTYPE1", "CTYPE3")}
    data_out, header_out = swap_axes(data, header.copy(), (2, 1, 0))
    np.testing.assert_allclose(np.moveaxis(data, [0, 1, 2], [2, 1, 0]), data_out)
    assert header_out["CDELT1"] == pytest.approx(original["CDELT3"])
    assert header_out["CDELT3"] == pytest.approx(original["CDELT1"])
    assert header_out["CTYPE1"] == original["CTYPE3"]
    assert header_out["CTYPE3"] == original["CTYPE1"]

    header_cd = make_ppv_header()
    header_cd["CD1_1"] = 0.01
    with pytest.raises(Exception, match="Cannot swap_axes"):
        swap_axes(data, header_cd, (2, 1, 0))


def test_get_spectral_axis_from_header():
    """The spectral axis follows CRVAL3 + CDELT3 * channel and is converted to the target unit."""
    header = make_ppv_header(nchan=10, cdelt3=500.0)
    expected = header["CRVAL3"] + header["CDELT3"] * np.arange(10)
    np.testing.assert_allclose(get_spectral_axis(header=header), expected, rtol=RTOL_CLOSE)
    np.testing.assert_allclose(
        get_spectral_axis(header=header, to_unit=u.km / u.s), expected * (u.m / u.s).to(u.km / u.s), rtol=RTOL_CLOSE
    )


def test_get_slices():
    """A size-n grid split into n chunks yields contiguous slices with the last one open-ended."""
    slices = _get_slices(5, 3)
    assert slices == [slice(0, 5), slice(5, 10), slice(10, None)]


def test_get_list_slice_params():
    """The cube is split into ncols * nrows subcube slices, iterating x within each y row."""
    hdu = fits.PrimaryHDU(data=np.zeros((6, 6, 10)), header=make_ppv_header(nx=10, ny=6))
    slices = get_list_slice_params(hdu=hdu, ncols=2, nrows=2)
    assert slices == [
        [slice(None, None), slice(0, 3), slice(0, 5)],
        [slice(None, None), slice(0, 3), slice(5, None)],
        [slice(None, None), slice(3, None), slice(0, 5)],
        [slice(None, None), slice(3, None), slice(5, None)],
    ]


def test_save_fits_and_open_fits_file_roundtrip(tmp_path):
    """Saved data and header survive a save/open roundtrip in all return modes."""
    header = make_ppv_header()
    data = make_ppv_data()
    path_to_file = tmp_path / "cube.fits"
    save_fits(data, header, path_to_file, verbose=False)
    assert path_to_file.exists()

    assert open_fits_file(path_to_file, get_hdu=True) is not None
    data_out, header_out = open_fits_file(path_to_file)
    np.testing.assert_array_equal(data_out, data)
    assert header_out["NAXIS1"] == 5
    header_only = open_fits_file(path_to_file, get_data=False)
    assert header_only["NAXIS3"] == 10
    assert open_fits_file(path_to_file, get_data=False, get_header=False) is None


def test_open_fits_file_removes_additional_axes(tmp_path):
    """An on-disk cube with a leading extra axis is reduced to three axes on open."""
    w = WCS(naxis=4)
    w.wcs.ctype = ["RA---GLS", "DEC--GLS", "VELO-LSR", "STOKES"]
    w.wcs.cdelt = [0.01, 0.02, 0.5, 1.0]
    w.wcs.crpix = [3.0, 3.0, 1.0, 1.0]
    w.wcs.crval = [49.5, -0.5, 10.0, 1.0]
    header = w.to_header()
    header["NAXIS"] = 4
    header["NAXIS1"] = 5
    header["NAXIS2"] = 5
    header["NAXIS3"] = 10
    header["NAXIS4"] = 1
    header["BUNIT"] = "K"
    data = make_ppv_data()[np.newaxis]
    path_to_file = tmp_path / "stokes_cube.fits"
    fits.writeto(path_to_file, data, header=header)

    data_out, header_out = open_fits_file(path_to_file, check_wcs=False)
    assert data_out.shape == (10, 5, 5)
    assert header_out["NAXIS"] == 3


def test_return_hdu_options():
    """All combinations of the get_* flags return the requested parts of the HDU."""
    hdu = fits.PrimaryHDU(data=np.zeros((2, 2, 2)))
    assert return_hdu_options(hdu, get_hdu=True) is hdu
    np.testing.assert_array_equal(return_hdu_options(hdu, get_data=True, get_header=False), hdu.data)
    assert return_hdu_options(hdu, get_data=False, get_header=True) is hdu.header
    data, header = return_hdu_options(hdu, get_data=True, get_header=True)
    assert data is hdu.data
    assert header is hdu.header
    assert return_hdu_options(hdu, get_data=False, get_header=False) is None


def test_get_path_to_output_file(tmp_path, monkeypatch):
    """The output path sits next to the input file; without an input the cwd is used."""
    path_to_file = str(tmp_path / "data" / "cube.fits")
    assert get_path_to_output_file(path_to_file, suffix="_gpy") == os.path.join(
        str(tmp_path / "data"), "cube_gpy.fits"
    )
    monkeypatch.chdir(tmp_path)
    assert get_path_to_output_file(None, filename="foo.fits") == os.path.join(str(tmp_path), "foo.fits")


def test_make_subcube():
    """A subcube is cut from the data and the NAXIS keywords are updated."""
    header = make_ppv_header()
    data = make_ppv_data()
    hdu = fits.PrimaryHDU(data=data, header=header)
    slice_params = [slice(0, 6), slice(0, 4), slice(0, 3)]
    data_out, header_out = make_subcube(
        slice_params, hdu=hdu, dtype="float32", get_hdu=False, get_data=True, get_header=True
    )
    assert data_out.shape == (6, 4, 3)
    assert data_out.dtype == np.float32
    assert header_out["NAXIS1"] == 3
    assert header_out["NAXIS2"] == 4
    assert header_out["NAXIS3"] == 6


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


def test_get_field_data_and_header(tmp_path):
    """Fields are accepted as arrays or as filepaths; arrays fall back to a generic header."""
    data = make_ppv_data()
    np.testing.assert_array_equal(_get_field_data(data), data)

    path_to_file = tmp_path / "field.fits"
    save_fits(data, make_ppv_header(), path_to_file, verbose=False)
    data_from_file = _get_field_data(str(path_to_file))
    np.testing.assert_array_equal(data_from_file, data)

    header_from_file = _get_field_header(str(path_to_file))
    assert header_from_file["NAXIS3"] == 10
    with pytest.warns(UserWarning, match="generic header"):
        header_generic = _get_field_header(data)
    assert header_generic["NAXIS3"] == 10


def test_combine_fields(tmp_path):
    """Fields are stacked into a ncols * nrows mosaic; saving requires an output path."""
    fields = [np.full((4, 3, 5), float(i)) for i in range(4)]
    expected = np.zeros((4, 6, 10))
    expected[:, :3, :5] = fields[0]
    expected[:, :3, 5:] = fields[1]
    expected[:, 3:, :5] = fields[2]
    expected[:, 3:, 5:] = fields[3]

    with pytest.raises(Exception, match="path_to_output_file"):
        combine_fields(fields, ncols=2, nrows=2, save=True)

    with pytest.warns(UserWarning, match="generic header"):
        data_combined, header_combined = combine_fields(fields, ncols=2, nrows=2)
    np.testing.assert_array_equal(data_combined, expected)
    assert header_combined["NAXIS1"] == 10
    assert header_combined["NAXIS2"] == 6
    assert header_combined["NAXIS3"] == 4

    path_to_output_file = tmp_path / "mosaic.fits"
    with pytest.warns(UserWarning, match="generic header"):
        combine_fields(fields, ncols=2, nrows=2, save=True, path_to_output_file=path_to_output_file, verbose=False)
    assert path_to_output_file.exists()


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


def test_correct_header_converts_crota_to_pc():
    """A nonzero CROTA1 in the input header is converted into PC matrix keywords."""
    header = make_ppv_header()
    header["CROTA1"] = CROTA_DEG
    corrected = correct_header(header)
    assert "CROTA1" not in corrected.keys()
    np.testing.assert_allclose(corrected["PC1_1"], np.cos(np.radians(CROTA_DEG)), rtol=RTOL_EXACT)


def test_change_wcs_header_reproject_ppv():
    """The ppv reprojection header takes over the WCS values and the spatial
    dimensions of the target header and is marked as a 3D WCS."""
    header = make_ppv_header(ny=3, nx=4)
    header_new = make_ppv_header(ny=6, nx=7)
    header_new["CRVAL1"] = 50.0

    changed = _change_wcs_header_reproject(header.copy(), header_new, ppv=True)

    assert changed["WCSAXES"] == 3
    assert changed["CRVAL1"] == header_new["CRVAL1"]
    assert changed["NAXIS1"] == header_new["NAXIS1"]
    assert changed["NAXIS2"] == header_new["NAXIS2"]


def test_get_reproject_params():
    """Without reprojection no parameters are returned; with reprojection the
    output shape comes from the target header and the flux factor is the
    squared ratio of the pixel scales (or 1 if flux is not preserved)."""
    header_projection = make_ppv_header(ny=6, nx=7)
    assert _get_reproject_params(0.01 * u.deg, header_projection, reproject=False) == (None, None, None, [])

    projection, shape_out, flux_factor, comment = _get_reproject_params(
        0.02 * u.deg, header_projection, reproject=True
    )

    assert shape_out == (header_projection["NAXIS2"], header_projection["NAXIS1"])
    assert projection.pixel_shape == (header_projection["NAXIS1"], header_projection["NAXIS2"])
    pixel_scale_output = abs(header_projection["CDELT1"]) * u.deg
    np.testing.assert_allclose(flux_factor, (pixel_scale_output / (0.02 * u.deg)).value ** 2, rtol=RTOL_EXACT)
    assert comment == ["Preserved flux in reprojection step."]

    projection, shape_out, flux_factor, comment = _get_reproject_params(
        0.02 * u.deg, header_projection, reproject=True, preserve_flux=False
    )
    assert flux_factor == 1
    assert comment == ["Preserved surface brightness in reprojection step."]


def test_remove_additional_axes_keep_only_wcs_keywords():
    """A cube with an extra axis is reduced to its first three dimensions and
    the header is stripped down to the WCS keywords."""
    header = make_ppv_header()
    header["WCSAXES"] = 4
    header["NAXIS"] = 4
    header["NAXIS4"] = 2
    for keyword, value in [("CTYPE4", "STOKES"), ("CRPIX4", 1), ("CRVAL4", 1), ("CDELT4", 1)]:
        header[keyword] = value
    data = np.zeros((1, 10, 5, 5))

    with pytest.warns(UserWarning, match="remove additional axes"):
        data_out, header_out = remove_additional_axes(data, header, keep_only_wcs_keywords=True)

    assert data_out.shape == (10, 5, 5)
    assert header_out["NAXIS"] == 3
    assert "BUNIT" not in header_out.keys()


def test_get_axis_spatial_axes_and_extra_dimensions():
    """The axes are returned in world coordinates; WCS axes beyond the third
    are dropped."""
    header = make_ppv_header()
    x_axis = _get_axis(header=header, axis=1)
    np.testing.assert_allclose(
        x_axis[0], header["CRVAL1"] - (header["CRPIX1"] - 1) * header["CDELT1"], rtol=RTOL_EXACT
    )
    y_axis = _get_axis(header=header, axis=2)
    np.testing.assert_allclose(y_axis[int(header["CRPIX2"]) - 1], header["CRVAL2"], rtol=RTOL_EXACT)

    header_4d = make_ppv_header()
    header_4d["WCSAXES"] = 4
    header_4d["NAXIS"] = 4
    header_4d["NAXIS4"] = 2
    for keyword, value in [("CTYPE4", "STOKES"), ("CRPIX4", 1), ("CRVAL4", 1), ("CDELT4", 1)]:
        header_4d[keyword] = value

    z_axis = _get_axis(header=header_4d, axis=3)
    np.testing.assert_allclose(
        z_axis[0], header_4d["CRVAL3"] - (header_4d["CRPIX3"] - 1) * header_4d["CDELT3"], rtol=RTOL_EXACT
    )


def test_get_slice_parameters():
    """Coordinate ranges are converted to pixel slices; open bounds stay None
    and the upper bound is included with a buffer."""
    header = make_ppv_header()
    x_min = int(header["CRPIX1"]) - 1
    y_min = int(header["CRPIX2"]) - 1
    z_min = int(header["CRPIX3"]) - 1

    slices = get_slice_parameters(
        header=header,
        range_x_wcs=[header["CRVAL1"], header["CRVAL1"] + 3 * header["CDELT1"]],
        range_y_wcs=[header["CRVAL2"], header["CRVAL2"] + 2 * header["CDELT2"]],
        range_z_wcs=[header["CRVAL3"], header["CRVAL3"] + 4 * header["CDELT3"]],
        x_unit=u.deg,
        y_unit=u.deg,
        z_unit=u.m / u.s,
    )

    assert slices == (slice(z_min, z_min + 6), slice(y_min, y_min + 4), slice(x_min, x_min + 5))

    params = get_slice_parameters(
        header=header,
        range_x_wcs=[None, header["CRVAL1"] + 3 * header["CDELT1"]],
        range_y_wcs=[None, None],
        range_z_wcs=[None, None],
        x_unit=u.deg,
        y_unit=u.deg,
        z_unit=u.m / u.s,
        _get_slices=False,
    )

    assert params == ((None, None), (None, None), (None, x_min + 5))


def test_get_slice_parameters_defaults_units():
    """Missing units default to degree for the spatial axes and m/s for the
    spectral axis, giving the same slices as the call with explicit units."""
    header = make_ppv_header()
    x_min = int(header["CRPIX1"]) - 1
    y_min = int(header["CRPIX2"]) - 1
    z_min = int(header["CRPIX3"]) - 1

    with pytest.warns(UserWarning, match="unit"):
        slices = get_slice_parameters(
            header=header,
            range_x_wcs=[header["CRVAL1"], header["CRVAL1"] + 3 * header["CDELT1"]],
            range_y_wcs=[header["CRVAL2"], header["CRVAL2"] + 2 * header["CDELT2"]],
            range_z_wcs=[header["CRVAL3"], header["CRVAL3"] + 4 * header["CDELT3"]],
        )

    assert slices == (slice(z_min, z_min + 6), slice(y_min, y_min + 4), slice(x_min, x_min + 5))


def test_get_list_slice_params_from_path(tmp_path):
    """A cube read from a file is split into subcubes of equal size."""
    path_to_file = tmp_path / "cube.fits"
    save_fits(make_ppv_data(nchan=6, ny=6, nx=4), make_ppv_header(nchan=6, ny=6, nx=4), path_to_file, verbose=False)

    slices = get_list_slice_params(path_to_file=path_to_file, ncols=2, nrows=2)

    assert slices == [
        [slice(None, None), slice(0, 3), slice(0, 2)],
        [slice(None, None), slice(0, 3), slice(2, None)],
        [slice(None, None), slice(3, None), slice(0, 2)],
        [slice(None, None), slice(3, None), slice(2, None)],
    ]


def test_make_subcube_from_path_and_save(tmp_path):
    """A subcube read from a file is cut from the data and the save without an
    output path writes next to the input file."""
    path_to_file = tmp_path / "cube.fits"
    save_fits(make_ppv_data(), make_ppv_header(), path_to_file, verbose=False)
    slice_params = [slice(0, 6), slice(0, 2), slice(0, 3)]

    data_out, header_out = make_subcube(
        slice_params, path_to_file=path_to_file, save=True, get_hdu=False, get_data=True, get_header=True
    )

    assert data_out.shape == (6, 2, 3)
    assert header_out["NAXIS1"] == 3
    assert (tmp_path / "cube_sub.fits").exists()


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


def test_change_header_formats():
    """A 3D header is condensed to a 2D header: the position-position format
    keeps the two spatial axes, the position-velocity format keeps one spatial
    and the spectral axis."""
    header = make_ppv_header()

    pp = change_header(header, format="pp", comments=["pp map"], dct_keys={"BUNIT": "K"})
    assert pp["NAXIS"] == 2
    assert pp["CTYPE1"] == header["CTYPE1"]
    assert pp["CTYPE2"] == header["CTYPE2"]
    assert pp["BUNIT"] == "K"
    assert pp["COMMENT"] == "pp map"

    pv = change_header(header, format="pv", keep_axis="2")
    assert pv["CTYPE1"].strip() == ""
    assert pv["CTYPE2"].strip() == ""
    assert pv["CRPIX1"] == header["CRPIX2"]
    assert pv["CRPIX2"] == header["CRPIX3"]

    header_cd = make_ppv_header()
    header_cd["CD1_1"] = 0.01
    header_cd["CD2_2"] = 0.02
    pp_cd = change_header(header_cd, format="pp")
    assert pp_cd["CDELT1"] == header_cd["CD1_1"]
    assert pp_cd["CDELT2"] == header_cd["CD2_2"]


#  Synthetic line profile of the moment and smoothing tests: a Gaussian with
#  its center at LINE_CHANNEL and a standard deviation of LINE_WIDTH channels,
#  scaled by the row index so that every pixel carries a different amplitude.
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


def test_transform_coordinates_to_pixel():
    """World coordinates given with astropy units are converted to pixel
    indices; coordinates without a unit are rejected."""
    header = make_ppv_header()
    lon = u.Quantity(header["CRVAL1"], u.deg)
    lat = u.Quantity(header["CRVAL2"], u.deg)
    vel = u.Quantity(header["CRVAL3"], u.m / u.s)

    assert transform_coordinates_to_pixel([lon, lat, vel], header) == [
        int(header["CRPIX1"]) - 1,
        int(header["CRPIX2"]) - 1,
        int(header["CRPIX3"]) - 1,
    ]
    assert transform_coordinates_to_pixel((lon, lat, vel), header) == [
        int(header["CRPIX1"]) - 1,
        int(header["CRPIX2"]) - 1,
        int(header["CRPIX3"]) - 1,
    ]

    with pytest.raises(Exception, match="astropy.units"):
        transform_coordinates_to_pixel([header["CRVAL1"], header["CRVAL2"], header["CRVAL3"]], header)


def test_combine_fields_comments():
    """Comments are written to the header of the combined field."""
    fields = [np.full((4, 3, 5), float(i)) for i in range(2)]

    with pytest.warns(UserWarning, match="generic header"):
        _, header = combine_fields(fields, ncols=2, nrows=1, comments=["combined field"])

    assert header["COMMENT"] == "combined field"


def test_get_slice_parameters_from_path_and_without_buffer(tmp_path):
    """Slice parameters are computed from a file's WCS and without the buffer
    the upper bound is the last contained channel."""
    path_to_file = tmp_path / "cube.fits"
    header = make_ppv_header()
    save_fits(make_ppv_data(), header, path_to_file, verbose=False)
    x_min = int(header["CRPIX1"]) - 1
    z_min = int(header["CRPIX3"]) - 1

    slices = get_slice_parameters(
        path_to_file=path_to_file,
        range_x_wcs=[header["CRVAL1"], header["CRVAL1"] + 3 * header["CDELT1"]],
        range_y_wcs=[None, None],
        range_z_wcs=[header["CRVAL3"], header["CRVAL3"] + 4 * header["CDELT3"]],
        x_unit=u.deg,
        y_unit=u.deg,
        z_unit=u.m / u.s,
        include_max_val=False,
    )

    assert slices == (slice(z_min, z_min + 4), slice(None, None), slice(x_min, x_min + 3))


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
