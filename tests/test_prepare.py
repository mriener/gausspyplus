"""Tests for the preparation stage (preparation/prepare.py)."""

import numpy as np
import pytest
from astropy.io import fits

from gausspyplus.preparation.noise_estimation import mask_channels
from gausspyplus.preparation.prepare import GaussPyPrepare
from tests.helpers import make_ppv_header

N_CHANNELS = 30  # fewer than the default minimum of 100 channels for signal identification
NY, NX = 2, 3
NOISE_RMS = 0.1
MASKED_RANGES = [[10, 15]]  # channels masked out before the noise determination


def _write_fits_cube(path, seed=42):
    """Synthetic data cube of pure noise, with a valid spectral header."""
    rng = np.random.RandomState(seed)
    data = rng.normal(0.0, NOISE_RMS, size=(N_CHANNELS, NY, NX)).astype("float32")
    hdu = fits.PrimaryHDU(data=data, header=make_ppv_header(nchan=N_CHANNELS, ny=NY, nx=NX))
    hdu.writeto(path)
    return path


def _prepare(path_to_file, **settings):
    """Preparation stage on the synthetic cube, with serial noise determination."""
    prepare = GaussPyPrepare(path_to_file=path_to_file)
    prepare.use_ncpus = 1
    prepare.log_output = False
    for key, value in settings.items():
        setattr(prepare, key, value)
    return prepare


def test_settings_from_config_file(tmp_path):
    """Values from a configuration file override the stage defaults."""
    config_file = tmp_path / "config.ini"
    config_file.write_text("[preparation]\nsnr = 5.0\n")

    prepare = GaussPyPrepare(config_file=config_file)

    assert prepare.snr == 5.0


def test_check_settings_testing_requires_data_location():
    """Testing mode requires a data location."""
    prepare = GaussPyPrepare()
    prepare.testing = True

    with pytest.raises(Exception, match="data_location"):
        prepare.check_settings()


def test_check_settings_simulation_requires_average_rms():
    """Simulation mode requires an average rms value."""
    prepare = GaussPyPrepare()
    prepare.simulation = True

    with pytest.raises(Exception, match="average_rms"):
        prepare.check_settings()


def test_check_settings_testing_and_short_cube(tmp_path):
    """Testing mode restricts the preparation to the given pixel and runs it
    serially; a cube with fewer channels than the minimum disables the signal
    identification."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    prepare = _prepare(path, testing=True, data_location=(0, 0))

    prepare.check_settings()

    assert prepare.use_ncpus == 1
    assert prepare.signal_mask is False


def test_input_object_adds_noise_in_simulation(tmp_path):
    """In simulation mode the input data gets noise added."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    original = fits.getdata(path)

    prepare = _prepare(path, simulation=True, average_rms=NOISE_RMS)

    data = prepare.input_object.data
    assert data.shape == original.shape
    assert not np.allclose(data, original)


def test_dirpath_pickle(tmp_path):
    """Outside testing mode the prepared spectra are pickled next to the input
    file; in testing mode no pickle directory is created."""
    path = _write_fits_cube(tmp_path / "cube.fits")

    prepare = _prepare(path)
    assert prepare.dirpath_pickle == tmp_path / "gpy_prepared"

    prepare = _prepare(path, testing=True, data_location=(0, 0))
    assert prepare.dirpath_pickle is None


def test_return_single_prepared_spectrum(tmp_path):
    """The single-spectrum path returns the prepared spectrum of the given
    pixel in the format of the pickled stage output.

    In testing mode the data collapses to a single-pixel grid, so the reported
    location is the position in that degenerate grid, not the requested pixel.
    """
    path = _write_fits_cube(tmp_path / "cube.fits")
    prepare = _prepare(path)

    result = prepare.return_single_prepared_spectrum(data_location=(1, 2))

    assert prepare.testing is True
    assert prepare.log_output is False
    assert result["location"] == [(0, 0)]
    assert result["index"] == [0]
    assert result["header"] is not None
    assert result["nan_mask"].shape == (N_CHANNELS, 1, 1)
    np.testing.assert_allclose(result["x_values"], np.arange(N_CHANNELS))
    #  the data is that of the requested pixel
    np.testing.assert_array_equal(result["data_list"][0], fits.getdata(path)[:, 1, 2])
    assert result["error"][0][0] > 0.0


def test_prepare_gausspy_pickle(tmp_path):
    """The serial preparation run determines one rms value per pixel, pickles
    the prepared spectra next to the input file and writes the noise map."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    prepare = _prepare(path, average_rms=NOISE_RMS, gausspy_pickle=True, suffix="_s")

    prepare.prepare_gausspy_pickle()

    assert (tmp_path / "gpy_prepared" / "cube_s.pickle").exists()
    assert prepare.errors.shape == (NY, NX)
    assert np.isfinite(prepare.errors).all()

    prepare.produce_noise_map()
    assert (tmp_path / "gpy_maps" / "cube_s_noise_map.fits").exists()


def test_prepare_with_noise_map(tmp_path):
    """With a noise map given, the rms values are taken from the map instead
    of being determined from the spectra."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    noise_map_path = tmp_path / "noise_map.fits"
    fits.PrimaryHDU(data=np.full((NY, NX), NOISE_RMS, dtype="float32")).writeto(noise_map_path)

    prepare = _prepare(path, path_to_noise_map=str(noise_map_path), gausspy_pickle=False)

    prepare.prepare_gausspy_pickle()

    np.testing.assert_allclose(prepare.errors, NOISE_RMS)


def test_get_spectrum_masks_out_ranges(tmp_path):
    """Configured mask-out ranges are applied to the spectrum before the noise
    determination."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    prepare = _prepare(path)

    plain = prepare._get_spectrum(0)
    assert not np.isnan(plain).any()

    prepare.mask_out_ranges = MASKED_RANGES
    masked = prepare._get_spectrum(0)
    np.testing.assert_array_equal(np.isnan(masked), mask_channels(N_CHANNELS, MASKED_RANGES))


@pytest.mark.xfail(
    reason="the settings check accepts a data cube given as an hdu instead of a file path, "
    "but the input object always opens the file path, so the data access of such a stage "
    "raises TypeError",
    strict=True,
)
def test_input_from_hdu(tmp_path):
    """A data cube given as an hdu is read without a file path."""
    path = _write_fits_cube(tmp_path / "cube.fits")
    hdu = fits.open(path)[0]

    prepare = GaussPyPrepare(hdu=hdu, gpy_dirname=str(tmp_path), filename="cube")
    prepare.log_output = False
    prepare.check_settings()

    assert prepare.data.shape == (N_CHANNELS, NY, NX)
