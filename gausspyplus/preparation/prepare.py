import functools
import pickle
import itertools
from pathlib import Path

import numpy as np

from astropy.io import fits

from gausspyplus.definitions.config_file import get_values_from_config_file
from gausspyplus.definitions.definitions import (
    PreparedSpectrum,
    SettingsDefault,
    SettingsPreparation,
)
from gausspyplus.definitions.checks import BaseChecks
from gausspyplus.preparation.determine_intervals import (
    get_signal_ranges,
    determine_noise_spike_intervals,
)
from gausspyplus.preparation.noise_estimation import (
    determine_maximum_consecutive_channels,
    mask_channels,
    determine_noise,
    calculate_average_rms_noise,
)
from gausspyplus.utils.output import (
    colored,
    set_up_logger,
    report,
    make_pretty_header,
)
from gausspyplus.processing.spectral_cube_functions import (
    remove_additional_axes,
    add_noise,
    change_header,
    save_fits,
)


class GaussPyPrepare(SettingsDefault, SettingsPreparation, BaseChecks):
    def __init__(
        self,
        path_to_file=None,
        hdu=None,
        filename=None,
        gpy_dirname=None,
        config_file="",
    ):
        self.path_to_file = path_to_file
        self.path_to_noise_map = None
        self.hdu = hdu
        self.filename = filename
        self.dirpath_gpy = gpy_dirname

        if config_file:
            get_values_from_config_file(self, config_file, config_key="preparation")

    def check_settings(self):
        if self.testing:
            self.raise_exception_if_attribute_is_none(
                "data_location",
                error_message="You need to specify 'data_location' as (y_pixel, x_pixel) for 'testing'.",
            )
        if self.simulation:
            self.raise_exception_if_attribute_is_none("average_rms")
        self.raise_exception_if_all_attributes_are_none_or_false(["path_to_file", "hdu"])
        self.raise_exception_if_all_attributes_are_none_or_false(["path_to_file", "dirpath_gpy"])
        self.raise_exception_if_all_attributes_are_none_or_false(["path_to_file", "filename"])

        if self.testing:
            report(
                f"\nTesting: using only pixel at location ({self.data_location[0]}, {self.data_location[1]})",
                logger=self.logger,
            )
            self.use_ncpus = 1

        if self.n_channels < self.min_channels:
            self.signal_mask = False

    @functools.cached_property
    def filename_in(self):
        self.set_attribute_if_none("filename", Path(self.path_to_file).stem)
        return self.filename

    @functools.cached_property
    def dirpath(self):
        self.set_attribute_if_none("dirpath_gpy", Path(self.path_to_file).parent)
        return self.dirpath_gpy

    @functools.cached_property
    def logger(self):
        return (
            False
            if not self.log_output
            else set_up_logger(
                parent_dirname=self.dirpath,
                filename=self.filename_in,
                method="g+_preparation",
            )
        )

    @functools.cached_property
    def noise_map(self):
        return None if self.path_to_noise_map is None else fits.getdata(self.path_to_noise_map)

    @functools.cached_property
    def input_object(self):
        if self.hdu is None:
            hdu = fits.open(self.path_to_file)[0]
        else:
            # work on copies so a handed-over hdu is never modified in place
            # (the header correction rewrites keywords, add_noise writes noise
            # into the data of the given hdu)
            hdu = fits.PrimaryHDU(data=np.array(self.hdu.data, copy=True), header=self.hdu.header.copy())
        if self.simulation:
            hdu = add_noise(self.average_rms, hdu=hdu, get_hdu=True, random_seed=self.random_seed)
        # TODO: additional axes should be removed before adding noise for self.simulation
        data, header = remove_additional_axes(hdu.data, hdu.header)
        return fits.PrimaryHDU(data=data, header=header)

    @functools.cached_property
    def data(self):
        return (
            np.expand_dims(
                self.input_object.data[:, self.data_location[0], self.data_location[1]],
                axis=(1, 2),
            )
            if self.testing
            else self.input_object.data
        )

    @functools.cached_property
    def locations(self) -> list:
        return list(itertools.product(range(self.data.shape[1]), range(self.data.shape[2])))

    @functools.cached_property
    def header(self):
        return self.input_object.header

    @functools.cached_property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @functools.cached_property
    def channels(self) -> np.ndarray:
        return np.arange(self.n_channels)

    @functools.cached_property
    def max_consecutive_channels(self) -> int:
        return determine_maximum_consecutive_channels(self.n_channels, self.p_limit)

    @functools.cached_property
    def dirpath_pickle(self) -> Path:
        # single-spectrum testing mode does not persist the prepared data
        if self.testing:
            return None
        (dirpath_pickle := Path(self.dirpath, "gpy_prepared")).mkdir(parents=True, exist_ok=True)
        return dirpath_pickle

    def return_single_prepared_spectrum(self, data_location=None) -> dict:
        self.data_location = data_location or self.data_location
        self.testing = True
        self.log_output = False
        self.check_settings()
        spectrum = self.prepare_spectrum(index=0)
        return {
            "header": self.header,
            "nan_mask": np.isnan(self.data),
            "x_values": self.channels,
            "data_list": [spectrum.intensity_values],
            "error": [[spectrum.rms_noise]],
            "index": [spectrum.index],
            "location": [spectrum.position_yx],
            "signal_ranges": [spectrum.signal_intervals],
            "noise_spike_ranges": [spectrum.noise_spike_intervals],
        }

    def prepare_cube(self) -> None:
        self.check_settings()
        report(message=make_pretty_header("GaussPy preparation"), logger=self.logger)
        self.prepare_gausspy_pickle()

    def calculate_average_rms_from_data(self) -> None:
        report("\ncalculating average rms from data...", logger=self.logger)
        # TODO: change calculate_average_rms_noise so that it does not change data and no copy of data has to be created
        self.average_rms = calculate_average_rms_noise(
            data=self.data.copy(),
            number_rms_spectra=self.n_spectra_rms,
            pad_channels=self.pad_channels,
            random_seed=self.random_seed,
            max_consecutive_channels=self.max_consecutive_channels,
        )
        report(
            f">> calculated rms value of {self.average_rms:.3f} from data",
            logger=self.logger,
        )

    def _prepare_output(self, results):
        return {
            "data_list": [spectrum.intensity_values for spectrum in results],
            "location": [spectrum.position_yx for spectrum in results],
            "index": [spectrum.index for spectrum in results],
            # TODO: Change rms from list of list to single value
            "error": [[spectrum.rms_noise] for spectrum in results],
            "signal_ranges": [spectrum.signal_intervals for spectrum in results],
            "noise_spike_ranges": [spectrum.noise_spike_intervals for spectrum in results],
            # boolean cube marking the NaN values of the unmodified data; consumed by the plotting,
            # finalization and moment-masking stages
            "nan_mask": np.isnan(self.data),
            "x_values": self.channels,
            "header": self.header,
            "testing": self.testing,
        }

    def _save_as_pickled_file(self, results):
        report("\npickle dump dictionary...", logger=self.logger)
        suffix = (
            f"_test_Y{self.data_location[0]}X{self.data_location[1]}"
            if self.testing
            else ("" if self.suffix is None else self.suffix)
        )
        path_to_file = self.dirpath_pickle / f"{self.filename_in}"
        with open(f"{path_to_file}{suffix}.pickle", "wb") as file:
            pickle.dump(results, file, protocol=2)
        print(f"{colored('For GaussPyDecompose:', 'green')} 'path_to_pickle_file' = '{path_to_file}'")

    def prepare_gausspy_pickle(self) -> None:
        report("\npreparing GaussPy cube...", logger=self.logger)

        if not self.simulation and not self.testing and self.path_to_noise_map is None and self.average_rms is None:
            self.calculate_average_rms_from_data()

        import gausspyplus.parallel_processing.parallel_processing

        # TODO: The first argument len(self.locations) is needed to later on use the same code as for training_set.py
        gausspyplus.parallel_processing.parallel_processing.init_workers([len(self.locations), [self]])

        results_list = gausspyplus.parallel_processing.parallel_processing.run_parallel(
            use_ncpus=self.use_ncpus, function="prepare_spectrum"
        )
        print("SUCCESS\n")

        problems = ((index, item) for index, item in enumerate(results_list) if not isinstance(item, PreparedSpectrum))
        for index, error_message in problems:
            print(f"The following problem occurred while preparing spectrum with {index=}: {error_message}")

        results = self._prepare_output([result for result in results_list if isinstance(result, PreparedSpectrum)])

        # TODO: this is just needed for the noise map -> create this later?
        self.errors = np.empty((self.data.shape[1], self.data.shape[2]))
        y_positions = [location[0] for location in results["location"]]
        x_positions = [location[1] for location in results["location"]]
        rms_values = [rms[0] for rms in results["error"]]
        self.errors[y_positions, x_positions] = rms_values

        if self.gausspy_pickle:
            self._save_as_pickled_file(results)

    def _get_spectrum(self, index: int) -> np.ndarray:
        y_position, x_position = self.locations[index]
        spectrum = self.data[:, y_position, x_position].copy()
        if self.mask_out_ranges is not None:
            nan_mask = mask_channels(self.n_channels, self.mask_out_ranges)
            spectrum[nan_mask] = np.nan
        return spectrum

    def _get_rms_noise(self, index: int, spectrum: np.ndarray) -> float:
        if self.noise_map is not None:
            y_position, x_position = self.locations[index]
            return self.noise_map[y_position, x_position]
        return determine_noise(
            spectrum=spectrum,
            max_consecutive_channels=self.max_consecutive_channels,
            pad_channels=self.pad_channels,
            idx=index,
            average_rms=self.average_rms,
        )

    def _get_noise_spike_ranges(self, spectrum: np.ndarray, rms: float) -> list | None:
        if np.isnan(rms):
            return None
        mask_out_ranges = [] if self.mask_out_ranges is None else self.mask_out_ranges
        return mask_out_ranges + determine_noise_spike_intervals(spectrum, rms, snr_noise_spike=self.snr_noise_spike)

    def _get_signal_ranges(self, spectrum: np.ndarray, rms: float, noise_spike_ranges: list) -> list | None:
        if np.isnan(rms) or not self.signal_mask:
            return None
        return get_signal_ranges(
            spectrum,
            rms,
            snr=self.snr,
            significance=self.significance,
            pad_channels=self.pad_channels,
            min_channels=self.min_channels,
            remove_intervals=noise_spike_ranges,
        )

    def prepare_spectrum(self, index: int) -> PreparedSpectrum:
        """Prepare a spectrum: determine its rms noise value, replace NaN channels and determine its signal intervals."""
        spectrum = self._get_spectrum(index)
        rms = self._get_rms_noise(index, spectrum)

        # the NaN channels must be replaced before the signal intervals are determined, as the
        # interval determination requires a spectrum without gaps; the replacement values are noise
        # values randomly sampled from the calculated rms
        # the generator is seeded per spectrum, so the replacement is deterministic regardless of execution
        # order or parallelism and each spectrum receives its own noise values
        if not np.isnan(rms):
            nans = np.isnan(spectrum)
            if nans.any():
                spectrum[nans] = np.random.RandomState(self.random_seed + index).randn(int(nans.sum())) * rms

        noise_spike_ranges = self._get_noise_spike_ranges(spectrum, rms)
        signal_ranges = self._get_signal_ranges(spectrum, rms, noise_spike_ranges)

        return PreparedSpectrum(
            intensity_values=(None if np.isnan(rms) else spectrum),
            position_yx=self.locations[index],
            rms_noise=(None if np.isnan(rms) else rms),
            signal_intervals=signal_ranges,
            noise_spike_intervals=noise_spike_ranges,
            index=index,
        )

    # TODO: Use Finalize instead to produce the noise map; problem: finalize currently also requires the pickle file
    # of the fit results
    def produce_noise_map(self, dtype="float32"):
        comments = ["noise map"]
        header = change_header(self.header.copy(), format="pp", comments=comments)

        filename = f"{self.filename_in}{'' if self.suffix is None else self.suffix}_noise_map.fits"
        path_to_file = self.dirpath_pickle.parent / "gpy_maps" / filename

        save_fits(self.errors.astype(dtype), header, path_to_file, verbose=False)
        report(
            f"\n'{filename}' in '{path_to_file.parent}'",
            task="save",
            logger=self.logger,
        )
