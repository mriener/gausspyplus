"""Tests for the header and WCS helpers in processing/spectral_cube_functions.py."""

import warnings

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c as speed_of_light
from astropy.wcs import WCS

from gausspyplus.processing.spectral_cube_functions import (
    _change_wcs_header_reproject,
    _check_if_all_values_are_none,
    _check_if_value_is_none,
    _correct_header_velocity,
    _get_axis,
    _get_reproject_params,
    _transform_header_from_crota_to_pc,
    change_header,
    correct_header,
    get_spectral_axis,
    remove_additional_axes,
    swap_axes,
    transform_coordinates_to_pixel,
    update_header,
)
from tests.helpers import RTOL_CLOSE, RTOL_EXACT, make_ppv_data, make_ppv_header

# Nonzero header rotation, converted to PC*_* matrix keywords.
CROTA_DEG = 30.0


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


def test_transform_header_from_crota_to_pc_without_crota_keywords():
    """A header without CROTA* keywords is returned unchanged and without a warning."""
    header = make_ppv_header()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _transform_header_from_crota_to_pc(header) is header


def test_transform_header_from_crota_to_pc_zero_rotation():
    """CROTA* keywords with a value of 0 only trigger their removal."""
    header = make_ppv_header()
    header["CROTA1"] = 0.0
    header["CROTA2"] = 0.0
    with pytest.warns(UserWarning, match="value 0"):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA1" not in header.keys()
    assert "CROTA2" not in header.keys()
    assert "PC1_1" not in header.keys()


def test_transform_header_from_crota_to_pc_nonzero_rotation():
    """A nonzero CROTA2 is converted into PC*_* keywords that preserve the world coordinates."""
    header = make_ppv_header()
    header["CROTA2"] = CROTA_DEG
    pixels = np.array([[0, 0, 0], [4, 4, 5], [2, 3, 7]])
    world_reference = WCS(header).wcs_pix2world(pixels, 0)
    with pytest.warns(UserWarning, match="Replacing"):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA2" not in header.keys()
    np.testing.assert_allclose(header["PC1_1"], np.cos(np.radians(CROTA_DEG)), rtol=RTOL_EXACT)
    np.testing.assert_allclose(header["PC2_2"], np.cos(np.radians(CROTA_DEG)), rtol=RTOL_EXACT)
    np.testing.assert_allclose(WCS(header).wcs_pix2world(pixels, 0), world_reference, rtol=RTOL_CLOSE)


def test_transform_header_from_crota_to_pc_nonstandard_crota1():
    """A nonzero CROTA1 is not part of the FITS standard; its rotation is dropped as in a direct WCS parse."""
    header = make_ppv_header()
    header["CROTA1"] = CROTA_DEG
    pixels = np.array([[0, 0, 0], [4, 4, 5], [2, 3, 7]])
    world_reference = WCS(header).wcs_pix2world(pixels, 0)
    with pytest.warns(UserWarning, match="Replacing"):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA1" not in header.keys()
    np.testing.assert_allclose(header["PC1_1"], 1.0, rtol=RTOL_EXACT)
    np.testing.assert_allclose(WCS(header).wcs_pix2world(pixels, 0), world_reference, rtol=RTOL_CLOSE)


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


def test_correct_header_converts_crota_to_pc():
    """A nonzero CROTA2 in the input header is converted into PC matrix keywords."""
    header = make_ppv_header()
    header["CROTA2"] = CROTA_DEG
    corrected = correct_header(header)
    assert "CROTA2" not in corrected.keys()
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

    with pytest.raises(Exception, match=r"astropy\.units"):
        transform_coordinates_to_pixel([header["CRVAL1"], header["CRVAL2"], header["CRVAL3"]], header)
