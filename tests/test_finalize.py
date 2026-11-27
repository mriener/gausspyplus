"""Tests for the Finalize stage (processing/finalize.py)."""

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

from gausspyplus.decomposition.gaussian_functions import (
    CONVERSION_STD_TO_FWHM,
    area_of_gaussian,
    multi_component_gaussian_model,
    single_component_gaussian_model,
)
from gausspyplus.processing.finalize import Finalize
from tests.helpers import RTOL_CLOSE, dump_pickle, make_ppv_header

NCHAN = 30  # channels per synthetic spectrum
VELOCITY_INCREMENT_KMS = 0.5  # channel width of the synthetic header in km/s

# synthetic fit solutions: one single-component spectrum and one
# well-separated two-component spectrum; the third spectrum is masked
N_COMPS = [1, 2, None]
AMPS = [[5.0], [3.0, 4.0], None]
FWHMS = [[4.0], [2.0, 6.0], None]
MEANS = [[15.0], [10.0, 20.0], None]
E_AMPS = [[0.1], [0.05, 0.1], None]
E_FWHMS = [[0.2], [0.05, 0.2], None]
E_MEANS = [[0.02], [0.01, 0.02], None]

# column names of the results table in the order that get_table_rows emits
# them (the dynamic lngtyp/lattyp header axes are abbreviated as lon/lat)
ROW_COLUMNS = (
    "x_pos",
    "y_pos",
    "lon",
    "lat",
    "amp",
    "e_amp",
    "VLSR",
    "e_VLSR",
    "vel_disp",
    "e_vel_disp",
    "int_tot",
    "e_int_tot",
    "rms",
    "pvalue",
    "aicc",
    "rchi2",
    "ncomps",
    "ncomp_wmedian",
    "ncomp_jumps",
    "flag_blended",
    "flag_neg_res_peak",
    "flag_broad",
    "flag_centroid",
)


def row_as_dict(row):
    """Map a get_table_rows result to its column names for key-based access."""
    return dict(zip(ROW_COLUMNS, row))


def make_pickled_data(nchan=NCHAN):
    """Synthetic pickled-data dictionary as written by the preparation stage."""
    channels = np.arange(nchan, dtype=float)
    spectra = [
        multi_component_gaussian_model(AMPS[0], FWHMS[0], MEANS[0], channels),
        multi_component_gaussian_model(AMPS[1], FWHMS[1], MEANS[1], channels),
        np.zeros(nchan),
    ]
    nan_mask = np.zeros((nchan, 2, 3), dtype=bool)
    nan_mask[:, 0, 2] = True
    return {
        "index": [0, 1, 2],
        "location": [(0, 0), (1, 1), (1, 2)],
        "data_list": spectra,
        "x_values": channels,
        "error": [[0.1], [0.05], [0.2]],
        "header": make_ppv_header(nchan=nchan, ny=2, nx=3),
        "nan_mask": nan_mask,
    }


def make_decomposition():
    """Synthetic decomposition dictionary as written by the spatial refitting stage."""
    return {
        "index_fit": [0, 1],
        "N_components": list(N_COMPS),
        "amplitudes_fit": [list(a) if a is not None else None for a in AMPS],
        "fwhms_fit": [list(f) if f is not None else None for f in FWHMS],
        "means_fit": [list(m) if m is not None else None for m in MEANS],
        "amplitudes_fit_err": [list(e) if e is not None else None for e in E_AMPS],
        "fwhms_fit_err": [list(e) if e is not None else None for e in E_FWHMS],
        "means_fit_err": [list(e) if e is not None else None for e in E_MEANS],
        "best_fit_aicc": [300.0, 500.0, None],
        "best_fit_rchi2": [1.0, 1.2, None],
        "pvalue": [0.4, 0.3, None],
        "broad": [False, True, None],
        "ncomps_wmedian": np.array([1, 2, 0]),
        "ncomps_jumps": np.array([0, 1, 0]),
        "means_interval": [{}, {0: [8.0, 12.0]}, {}],
        "n_centroids": [{}, {0: 2}, {}],
    }


def make_finalized(tmp_path):
    """Finalize instance initialized from synthetic stage pickles in tmp_path."""
    path_to_pickle_file = tmp_path / "cube.pickle"
    dir_decomp = tmp_path / "decomp"
    dir_decomp.mkdir()
    path_to_decomp_file = dir_decomp / "gpy_finalized.pickle"
    dump_pickle(make_pickled_data(), path_to_pickle_file)
    dump_pickle(make_decomposition(), path_to_decomp_file)

    finalize = Finalize()
    finalize.path_to_pickle_file = path_to_pickle_file
    finalize.path_to_decomp_file = path_to_decomp_file
    finalize.vel_unit = u.km / u.s
    finalize.use_ncpus = 1
    finalize.suffix = None  # normally provided via the config file
    finalize.check_settings()
    finalize.initialize()
    return finalize


def test_check_settings(tmp_path):
    """Missing paths raise; derived filenames default consistently."""
    with pytest.raises(Exception, match="path_to_pickle_file"):
        Finalize().check_settings()

    dir_decomp = tmp_path / "decomp"
    dir_decomp.mkdir()
    finalize = Finalize()
    finalize.path_to_pickle_file = tmp_path / "cube.pickle"
    finalize.path_to_decomp_file = dir_decomp / "gpy_finalized.pickle"
    finalize.check_settings()
    assert finalize.decomp_dirname == str(dir_decomp)
    assert finalize.filename == "gpy_finalized"
    assert finalize.file_extension == ".pickle"
    assert finalize.fin_filename == "gpy_finalized_finalized"
    assert finalize.dirpath_gpy == str(tmp_path)
    assert finalize.dirpath_table == str(dir_decomp)


def test_initialize(tmp_path):
    """The stage pickles are read and the WCS-derived quantities are set up."""
    finalize = make_finalized(tmp_path)
    assert finalize.length == 3
    np.testing.assert_array_equal(finalize.channels, np.arange(NCHAN))
    assert finalize.location == [(0, 0), (1, 1), (1, 2)]
    np.testing.assert_array_equal(finalize.nan_mask.sum(), NCHAN)  # one all-NaN spectrum
    # velocity_increment and to_unit convert the m/s spectral axis to km/s
    np.testing.assert_allclose(finalize.velocity_increment, VELOCITY_INCREMENT_KMS, rtol=RTOL_CLOSE)
    np.testing.assert_allclose(finalize.to_unit, 1e-3, rtol=RTOL_CLOSE)


def test_get_flag_blended():
    """Overlapping components are flagged; well-separated ones are not."""
    finalize = Finalize()
    # means 15 and 16 are separated by less than 0.849 * min(fwhm) = 1.7
    np.testing.assert_array_equal(finalize.get_flag_blended([5.0, 4.0], [4.0, 4.0], [15.0, 16.0]), [1, 1])
    np.testing.assert_array_equal(finalize.get_flag_blended([5.0, 4.0], [2.0, 6.0], [10.0, 20.0]), [0, 0])


def test_get_flag_broad():
    """Only the widest component is flagged as broad, and only if requested."""
    finalize = Finalize()
    np.testing.assert_array_equal(finalize.get_flag_broad([2.0, 6.0], broad=True), [0, 1])
    np.testing.assert_array_equal(finalize.get_flag_broad([2.0, 6.0], broad=False), [0, 0])


def test_get_flag_centroid():
    """The flag counts the total mismatch between wanted and real centroids per interval."""
    finalize = Finalize()
    means = np.array([10.0, 20.0])
    # two components wanted in [8, 12] but only one is inside -> flag 1
    assert finalize.get_flag_centroid(means, {0: [8.0, 12.0]}, {0: 2}) == 1
    # both components inside the interval -> flag 0
    assert finalize.get_flag_centroid(means, {0: [8.0, 22.0]}, {0: 2}) == 0
    assert finalize.get_flag_centroid(means, {}, {}) == 0


def test_get_table_rows(tmp_path):
    """Rows contain the physical quantities derived from the fit parameters."""
    finalize = make_finalized(tmp_path)

    rows = [row_as_dict(row) for row in finalize.get_table_rows(idx=1, j=0)]
    assert len(rows) == 2
    first, second = rows
    assert first["x_pos"] == 1 and first["y_pos"] == 1
    np.testing.assert_allclose([first["amp"], second["amp"]], AMPS[1], rtol=RTOL_CLOSE)
    # channel m maps to (10.0 + 0.5 * m) km/s on the synthetic spectral axis
    np.testing.assert_allclose([first["VLSR"], second["VLSR"]], [15.0, 20.0], rtol=RTOL_CLOSE)
    expected_vel_disps = [f / CONVERSION_STD_TO_FWHM * VELOCITY_INCREMENT_KMS for f in FWHMS[1]]
    np.testing.assert_allclose([first["vel_disp"], second["vel_disp"]], expected_vel_disps, rtol=RTOL_CLOSE)
    expected_int_tot = [area_of_gaussian(a, f * VELOCITY_INCREMENT_KMS) for a, f in zip(AMPS[1], FWHMS[1])]
    np.testing.assert_allclose([first["int_tot"], second["int_tot"]], expected_int_tot, rtol=RTOL_CLOSE)
    np.testing.assert_allclose(first["rms"], 0.05, rtol=RTOL_CLOSE)
    np.testing.assert_allclose(first["rchi2"], 1.2, rtol=RTOL_CLOSE)
    assert first["ncomps"] == 2 and second["ncomps"] == 2
    assert first["ncomp_wmedian"] == 2 and second["ncomp_wmedian"] == 2
    assert first["ncomp_jumps"] == 1 and second["ncomp_jumps"] == 1
    # well-separated components, exact-fit residuals, broad flagged for the wide one
    assert first["flag_blended"] == 0 and second["flag_blended"] == 0
    assert first["flag_neg_res_peak"] == 0 and second["flag_neg_res_peak"] == 0
    assert first["flag_broad"] == 0 and second["flag_broad"] == 1
    assert first["flag_centroid"] == 1 and second["flag_centroid"] == 1

    # masked spectra and the ncomps_max cap yield no rows
    assert finalize.get_table_rows(idx=2, j=1) == []
    finalize.ncomps_max = 1
    assert finalize.get_table_rows(idx=1, j=0) == []


def test_get_table_rows_main_beam_efficiency(tmp_path):
    """A main-beam efficiency scales amplitudes, errors, and integrated intensudes."""
    finalize = make_finalized(tmp_path)
    row_before = row_as_dict(finalize.get_table_rows(idx=0, j=0)[0])
    finalize.main_beam_efficiency = 0.5
    row_after = row_as_dict(finalize.get_table_rows(idx=0, j=0)[0])
    np.testing.assert_allclose(row_after["amp"], 2 * row_before["amp"], rtol=RTOL_CLOSE)
    np.testing.assert_allclose(row_after["rms"], 2 * row_before["rms"], rtol=RTOL_CLOSE)
    np.testing.assert_allclose(row_after["int_tot"], 2 * row_before["int_tot"], rtol=RTOL_CLOSE)


def test_make_table(tmp_path):
    """The table aggregates one row per fit component over all fitted spectra."""
    finalize = make_finalized(tmp_path)
    finalize.subcube_nr = 2
    table = finalize.make_table(save=True)
    assert len(table) == 3  # 1 component of spectrum 0 + 2 components of spectrum 1
    assert "subcube_nr" in table.colnames
    assert set(table["subcube_nr"]) == {2}
    np.testing.assert_allclose(list(table["amp"]), AMPS[0] + AMPS[1], rtol=RTOL_CLOSE)
    np.testing.assert_allclose(list(table["VLSR"]), [17.5, 15.0, 20.0], rtol=RTOL_CLOSE)
    assert (tmp_path / "decomp" / "gpy_finalized_finalized.dat").exists()

    table_no_subcube = finalize.make_table(save=False)
    finalize.subcube_nr = None
    table_no_subcube = finalize.make_table(save=False)
    assert "subcube_nr" not in table_no_subcube.colnames
    assert len(table_no_subcube) == 3


def test_produce_maps(tmp_path):
    """Maps scatter per-spectrum values onto the spatial grid; unwritten pixels are NaN."""
    finalize = make_finalized(tmp_path)

    noise_data = finalize.produce_noise_map(get_data=True)
    assert noise_data.shape == (2, 3)
    np.testing.assert_allclose([noise_data[0, 0], noise_data[1, 1], noise_data[1, 2]], [0.1, 0.05, 0.2])
    assert np.isnan(noise_data[0, 1]) and np.isnan(noise_data[0, 2])
    assert (tmp_path / "gpy_maps" / "cube_noise_map.fits").exists()

    component_data = finalize.produce_component_map(get_data=True)
    np.testing.assert_allclose([component_data[0, 0], component_data[1, 1]], [1.0, 2.0])
    assert np.isnan(component_data[1, 2])  # masked spectrum

    rchi2_data = finalize.produce_rchi2_map(get_data=True)
    np.testing.assert_allclose([rchi2_data[0, 0], rchi2_data[1, 1]], [1.0, 1.2])
    assert (tmp_path / "gpy_maps" / "gpy_finalized_rchi2_map.fits").exists()


def test_make_cube(tmp_path):
    """The decomposition cube is recreated per mode, with NaNs restored from the nan mask."""
    finalize = make_finalized(tmp_path)
    channels = finalize.channels

    cube = finalize.make_cube(mode="full_decomposition", get_data=True)
    expected_spectrum = multi_component_gaussian_model(AMPS[1], FWHMS[1], MEANS[1], channels)
    np.testing.assert_allclose(cube[:, 1, 1], expected_spectrum, rtol=1e-5, atol=1e-5)
    assert np.all(np.isnan(cube[:, 0, 2]))  # nan mask restored
    assert (tmp_path / "decomp" / "FITS" / "gpy_finalized_decomp.fits").exists()

    cube = finalize.make_cube(mode="main_component", get_data=True)
    expected_main = single_component_gaussian_model(4.0, 6.0, 20.0, channels)
    np.testing.assert_allclose(cube[:, 1, 1], expected_main, rtol=1e-5, atol=1e-5)

    cube = finalize.make_cube(mode="integrated_intensity", get_data=True)
    expected_int_tot = [area_of_gaussian(a, f * VELOCITY_INCREMENT_KMS) for a, f in zip(AMPS[1], FWHMS[1])]
    np.testing.assert_allclose(cube[10, 1, 1], expected_int_tot[0], rtol=1e-5)
    np.testing.assert_allclose(cube[20, 1, 1], expected_int_tot[1], rtol=1e-5)
