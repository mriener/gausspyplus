"""Tests for the slicing, file input/output and field-combination helpers in processing/spectral_cube_functions.py."""

import os

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS

from gausspyplus.processing.spectral_cube_functions import (
    _get_field_data,
    _get_field_header,
    _get_slices,
    combine_fields,
    get_list_slice_params,
    get_path_to_output_file,
    get_slice_parameters,
    make_subcube,
    open_fits_file,
    return_hdu_options,
    save_fits,
)
from tests.helpers import make_ppv_data, make_ppv_header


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
