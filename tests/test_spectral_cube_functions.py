"""Tests for the helper functions in processing/spectral_cube_functions.py."""

import os

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c as speed_of_light
from astropy.io import fits
from astropy.wcs import WCS

from gausspyplus.processing.spectral_cube_functions import (
    _check_if_all_values_are_none,
    _check_if_value_is_none,
    _clip_noise_below_threshold,
    _correct_header_velocity,
    _get_field_data,
    _get_field_header,
    _get_slices,
    _transform_header_from_crota_to_pc,
    add_noise,
    combine_fields,
    correct_header,
    get_list_slice_params,
    get_path_to_output_file,
    get_spectral_axis,
    make_subcube,
    open_fits_file,
    remove_additional_axes,
    return_hdu_options,
    save_fits,
    swap_axes,
    update_header,
)
from tests.helpers import RTOL_CLOSE, RTOL_EXACT

# Values reused across the tests of this module:
CROTA_DEG = 30.0  # nonzero header rotation, converted to PC*_* matrix keywords
RMS_NOISE = 0.1  # rms of the noise that add_noise adds
NOISE_SEED = 111  # random seed for reproducible noise


def make_header(nchan=10, ny=5, nx=5, cdelt3=500.0):
    """Synthetic 3D PPV FITS header with distinct pixel scales along all axes.

    The spectral axis uses the FITS-canonical unit m/s (astropy normalizes
    velocity axes to m/s in WCS round-trips, so the fixture adopts it directly).
    """
    w = WCS(naxis=3)
    w.wcs.crpix = [3.0, 3.0, 1.0]
    w.wcs.cdelt = [0.01, 0.02, cdelt3]
    w.wcs.crval = [49.5, -0.5, 10000.0]
    w.wcs.ctype = ["RA---GLS", "DEC--GLS", "VELO-LSR"]
    w.wcs.cunit = ["deg", "deg", "m / s"]
    header = w.to_header()
    header["NAXIS"] = 3
    header["NAXIS1"] = nx
    header["NAXIS2"] = ny
    header["NAXIS3"] = nchan
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CUNIT3"] = "m/s"
    header["CRVAL3"] = 10000.0
    header["CDELT3"] = cdelt3
    header["BUNIT"] = "K"
    return header


def make_data(nchan=10, ny=5, nx=5, seed=1234):
    """Deterministic synthetic 3D data array in FITS axis order."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nchan, ny, nx))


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
    header = make_header()
    header["CROTA1"] = 0.0
    with pytest.warns(UserWarning, match="value 0"):
        header = _transform_header_from_crota_to_pc(header)
    assert "CROTA1" not in header.keys()
    assert "PC1_1" not in header.keys()


def test_transform_header_from_crota_to_pc_nonzero_rotation():
    """A nonzero CROTA1 is converted into PC*_* matrix keywords."""
    header = make_header()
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
    header = make_header()
    header["CTYPE3"] = "VELOCITY"
    header = _correct_header_velocity(header)
    assert header["CTYPE3"] == "VELO-LSR"


def test_correct_header_velocity_frequency_axis():
    """A frequency-referenced spectral axis is converted to radio velocities in km/s."""
    header = make_header()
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
    header = make_header()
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
    header = make_header()
    header["OBSERVER"] = "someone"
    header = correct_header(header, keep_only_wcs_keywords=True)
    assert "OBSERVER" not in header.keys()
    assert header["NAXIS"] == 3
    assert header["NAXIS3"] == 10


def test_update_header():
    """Comments, removed, added, and updated keywords and metadata are written to the header."""
    header = make_header()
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
    data = make_data()
    data_4d = data[np.newaxis]

    data_out, header_out = remove_additional_axes(data_4d, header)
    assert data_out.shape == (10, 5, 5)
    assert header_out["NAXIS"] == 3
    assert "NAXIS4" not in header_out.keys()

    # already-conforming data and header are returned unchanged
    header = make_header()
    data_out, header_out = remove_additional_axes(data.copy(), header.copy())
    assert data_out.shape == data.shape
    assert header_out["NAXIS"] == 3


def test_swap_axes():
    """Axes of data and header are swapped consistently; CD matrix headers are rejected."""
    header = make_header()
    data = make_data()
    # snapshot the original values: swap_axes rewrites the given header in place
    original = {key: header[key] for key in ("CDELT1", "CDELT2", "CDELT3", "CTYPE1", "CTYPE3")}
    data_out, header_out = swap_axes(data, header.copy(), (2, 1, 0))
    np.testing.assert_allclose(np.moveaxis(data, [0, 1, 2], [2, 1, 0]), data_out)
    assert header_out["CDELT1"] == pytest.approx(original["CDELT3"])
    assert header_out["CDELT3"] == pytest.approx(original["CDELT1"])
    assert header_out["CTYPE1"] == original["CTYPE3"]
    assert header_out["CTYPE3"] == original["CTYPE1"]

    header_cd = make_header()
    header_cd["CD1_1"] = 0.01
    with pytest.raises(Exception, match="Cannot swap_axes"):
        swap_axes(data, header_cd, (2, 1, 0))


def test_get_spectral_axis_from_header():
    """The spectral axis follows CRVAL3 + CDELT3 * channel and is converted to the target unit."""
    header = make_header(nchan=10, cdelt3=500.0)
    expected = header["CRVAL3"] + header["CDELT3"] * np.arange(10)
    np.testing.assert_allclose(get_spectral_axis(header=header), expected, rtol=RTOL_CLOSE)
    np.testing.assert_allclose(
        get_spectral_axis(header=header, to_unit=u.km / u.s), expected / 1000.0, rtol=RTOL_CLOSE
    )


def test_get_slices():
    """A size-n grid split into n chunks yields contiguous slices with the last one open-ended."""
    slices = _get_slices(5, 3)
    assert slices == [slice(0, 5), slice(5, 10), slice(10, None)]


def test_get_list_slice_params():
    """The cube is split into ncols * nrows subcube slices, iterating x within each y row."""
    hdu = fits.PrimaryHDU(data=np.zeros((6, 6, 10)), header=make_header(nx=10, ny=6))
    slices = get_list_slice_params(hdu=hdu, ncols=2, nrows=2)
    assert slices == [
        [slice(None, None), slice(0, 3), slice(0, 5)],
        [slice(None, None), slice(0, 3), slice(5, None)],
        [slice(None, None), slice(3, None), slice(0, 5)],
        [slice(None, None), slice(3, None), slice(5, None)],
    ]


def test_save_fits_and_open_fits_file_roundtrip(tmp_path):
    """Saved data and header survive a save/open roundtrip in all return modes."""
    header = make_header()
    data = make_data()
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
    data = make_data()[np.newaxis]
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
    header = make_header()
    data = make_data()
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
    data = make_data(nchan=50, ny=10, nx=10, seed=99)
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
    save_fits(data.copy(), make_header(), path_to_file, verbose=False)
    noisy_from_file, _ = add_noise(RMS_NOISE, path_to_file=path_to_file, random_seed=NOISE_SEED)
    assert noisy_from_file.shape == data.shape

    path_to_output = tmp_path / "cube_w_noise.fits"
    add_noise(RMS_NOISE, hdu=fits.PrimaryHDU(data=data.copy()), save=True, path_to_output_file=path_to_output)
    assert path_to_output.exists()


def test_get_field_data_and_header(tmp_path):
    """Fields are accepted as arrays or as filepaths; arrays fall back to a generic header."""
    data = make_data()
    np.testing.assert_array_equal(_get_field_data(data), data)

    path_to_file = tmp_path / "field.fits"
    save_fits(data, make_header(), path_to_file, verbose=False)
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
