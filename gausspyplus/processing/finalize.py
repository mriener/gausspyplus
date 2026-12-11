import pickle
from pathlib import Path
from typing import Literal

import astropy
import numpy as np

from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from gausspyplus.definitions.config_file import get_values_from_config_file
from gausspyplus.definitions.checks import BaseChecks
from gausspyplus.decomposition.fit_quality_checks import (
    negative_residuals,
    get_indices_of_blended_components,
    SEPARATION_FACTOR_DEFAULT,
)
from gausspyplus.decomposition.gaussian_functions import (
    single_component_gaussian_model,
    multi_component_gaussian_model,
    area_of_gaussian,
    CONVERSION_STD_TO_FWHM,
)
from gausspyplus.utils.output import report
from gausspyplus.processing.spectral_cube_functions import (
    correct_header,
    change_header,
    update_header,
    save_fits,
    return_hdu_options,
)
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting


class Finalize(BaseChecks):
    def __init__(
        self,
        path_to_pickle_file: str | Path | None = None,
        path_to_decomp_file: str | Path | None = None,
        fin_filename: str | None = None,
        config_file: str | Path | None = "",
    ):
        """Class containing methods to finalize the GaussPy+ results.

        Parameters
        ----------
        path_to_pickle_file : Description of parameter `path_to_pickle_file`.
        path_to_decomp_file : Description of parameter `path_to_decomp_file`.
        fin_filename : Description of parameter `fin_filename`.
        config_file : Description of parameter `config_file`.

        """
        self.path_to_pickle_file = path_to_pickle_file
        self.path_to_decomp_file = path_to_decomp_file
        self.dirpath_gpy = None
        self.dirpath_table = None
        self.fin_filename = fin_filename

        self.spatial_fitting_params = None
        self.config_file = config_file
        self.ncomps_max = None

        self.subcube_nr = None
        self.xpos_offset = 0
        self.ypos_offset = 0

        self.main_beam_efficiency = None

        self.vel_unit = u.km / u.s
        self.suffix = None
        self.use_ncpus = None
        self.separation_factor = SEPARATION_FACTOR_DEFAULT

        self.initialized_state = False

        if config_file:
            get_values_from_config_file(self, config_file, config_key="DEFAULT")

    def check_settings(self):
        """Check user settings and raise error messages or apply corrections."""
        self.raise_exception_if_attribute_is_none("path_to_pickle_file")
        self.raise_exception_if_attribute_is_none("path_to_decomp_file")
        path_to_decomp_file = Path(self.path_to_decomp_file)
        self.decomp_dirname = path_to_decomp_file.parent
        self.file = path_to_decomp_file.name
        self.filename, self.file_extension = path_to_decomp_file.stem, path_to_decomp_file.suffix
        self.set_attribute_if_none("fin_filename", f"{self.filename}_finalized")
        self.set_attribute_if_none("dirpath_gpy", self.decomp_dirname.parent)
        self.set_attribute_if_none("dirpath_table", self.decomp_dirname)

    def initialize(self):
        """Read in data files and initialize parameters."""
        with open(self.path_to_pickle_file, "rb") as pickle_file:
            self.pickled_data = pickle.load(pickle_file, encoding="latin1")

        with open(self.path_to_decomp_file, "rb") as pickle_file:
            self.decomposition = pickle.load(pickle_file, encoding="latin1")

        self.length = len(self.pickled_data["index"])

        if "header" in self.pickled_data:
            self.header = correct_header(self.pickled_data["header"])
            self.wcs = WCS(self.header)
            self.velocity_increment = (self.wcs.wcs.cdelt[2] * self.wcs.wcs.cunit[2]).to(self.vel_unit).value
            self.to_unit = (self.wcs.wcs.cunit[2]).to(self.vel_unit)
        if "location" in self.pickled_data:
            self.location = self.pickled_data["location"]
        if "nan_mask" in self.pickled_data:
            self.nan_mask = self.pickled_data["nan_mask"]

        self.channels = self.pickled_data["x_values"]

        self.initialized_state = True

    def finalize_spatial_fitting(self):
        self.check_settings()
        self.initialize()
        spatial_fitting = SpatialFitting(config_file=self.config_file)
        if self.spatial_fitting_params is not None:
            for key, value in self.spatial_fitting_params.items():
                try:
                    setattr(spatial_fitting, key, value)
                except ValueError:
                    raise Exception(f"Could not parse parameter {key} from spatial_fitting_params") from None

        # TODO: remove log_output or implement logger?
        spatial_fitting.log_output = False
        spatial_fitting.path_to_pickle_file = self.path_to_pickle_file
        spatial_fitting.path_to_decomp_file = self.path_to_decomp_file

        results_list = spatial_fitting.finalize()

        list_means_interval, list_n_centroids = ([{} for _ in range(self.length)] for _ in range(2))

        for i, item in enumerate(results_list):
            if not isinstance(item, list):
                report(f"Error for index {i}: {item}")
                continue

            index, means_interval, n_centroids = item
            list_means_interval[index] = means_interval
            list_n_centroids[index] = n_centroids

        self.decomposition["broad"] = spatial_fitting.mask_broad_flagged
        self.decomposition["ncomps_wmedian"] = spatial_fitting.ncomps_wmedian
        self.decomposition["ncomps_jumps"] = spatial_fitting.ncomps_jumps
        self.decomposition["means_interval"] = list_means_interval
        self.decomposition["n_centroids"] = list_n_centroids

    def get_flag_blended(self, amps, fwhms, means):
        params_fit = amps + fwhms + means
        indices = get_indices_of_blended_components(params_fit, separation_factor=self.separation_factor)
        flags = np.zeros(len(amps))
        flags[indices] = 1
        return flags.astype("int")

    def get_flag_broad(self, fwhms, broad):
        flags = np.zeros(len(fwhms))
        if broad:
            flags[np.argmax(fwhms)] = 1
        return flags.astype("int")

    def get_flag_centroid(self, means, means_interval, n_centroids):
        flag = 0
        for key in means_interval:
            n_wanted = n_centroids[key]
            lower = means_interval[key][0]
            upper = means_interval[key][1]
            n_real = np.count_nonzero(np.logical_and(lower <= means, means <= upper))

            flag += abs(n_wanted - n_real)

        return flag

    def get_table_rows(self, idx):
        rows = []
        ncomps = self.decomposition["N_components"][idx]

        # do not continue if spectrum was masked out, was not fitted,
        # or was fitted by too many components
        if ncomps is None or ncomps == 0 or (self.ncomps_max is not None and ncomps > self.ncomps_max):
            return rows

        ypos, xpos = self.pickled_data["location"][idx]
        spectrum = self.pickled_data["data_list"][idx]
        fit_amps = self.decomposition["amplitudes_fit"][idx]
        fit_fwhms = self.decomposition["fwhms_fit"][idx]
        fit_means = self.decomposition["means_fit"][idx]
        fit_amps_err = self.decomposition["amplitudes_fit_err"][idx]
        fit_fwhms_err = self.decomposition["fwhms_fit_err"][idx]
        fit_means_err = self.decomposition["means_fit_err"][idx]
        error = self.pickled_data["error"][idx][0]

        residual = spectrum - multi_component_gaussian_model(
            amps=fit_amps,
            fwhms=fit_fwhms,
            means=fit_means,
            x=self.pickled_data["x_values"],
        )

        aicc = self.decomposition["best_fit_aicc"][idx]
        rchi2 = self.decomposition["best_fit_rchi2"][idx]
        pvalue = self.decomposition["pvalue"][idx]

        broad = self.decomposition["broad"][idx]

        ncomp_wmedian = self.decomposition["ncomps_wmedian"][idx]
        ncomp_jumps = self.decomposition["ncomps_jumps"][idx]

        means_interval = self.decomposition["means_interval"][idx]
        n_centroids = self.decomposition["n_centroids"][idx]

        flags_blended = self.get_flag_blended(fit_amps, fit_fwhms, fit_means)
        flags_neg_res_peak = negative_residuals(
            spectrum=spectrum,
            residual=residual,
            rms=error,
            get_flags=True,
            fwhms=fit_fwhms,
            means=fit_means,
        )
        flags_broad = self.get_flag_broad(fit_fwhms, broad)
        flag_centroid = self.get_flag_centroid(np.array(fit_means), means_interval, n_centroids)

        x_wcs, y_wcs, z_wcs = self.wcs.wcs_pix2world(xpos, ypos, np.array(fit_means), 0)

        velocities = z_wcs * self.to_unit
        velocities_err = np.array(fit_means_err) * self.velocity_increment
        vel_disps = (np.array(fit_fwhms) / CONVERSION_STD_TO_FWHM) * self.velocity_increment
        vel_disps_err = (np.array(fit_fwhms_err) / CONVERSION_STD_TO_FWHM) * self.velocity_increment

        amplitudes = np.array(fit_amps)
        amplitudes_err = np.array(fit_amps_err)

        if self.main_beam_efficiency is not None:
            amplitudes /= self.main_beam_efficiency
            amplitudes_err /= self.main_beam_efficiency
            error /= self.main_beam_efficiency

        integrated_intensity = area_of_gaussian(amp=amplitudes, fwhm=np.array(fit_fwhms) * self.velocity_increment)
        fit_fwhms_plus_error = np.array(fit_fwhms) + np.array(fit_fwhms_err)
        integrated_intensity_err = (
            area_of_gaussian(
                amp=amplitudes + amplitudes_err,
                fwhm=fit_fwhms_plus_error * self.velocity_increment,
            )
            - integrated_intensity
        )

        for i in range(ncomps):
            row = [
                xpos + self.xpos_offset,
                ypos + self.ypos_offset,
                x_wcs[0],
                y_wcs[0],
                amplitudes[i],
                amplitudes_err[i],
                velocities[i],
                velocities_err[i],
                vel_disps[i],
                vel_disps_err[i],
                integrated_intensity[i],
                integrated_intensity_err[i],
                error,
                pvalue,
                aicc,
                rchi2,
                ncomps,
                ncomp_wmedian,
                ncomp_jumps,
                flags_blended[i],
                flags_neg_res_peak[i],
                flags_broad[i],
                flag_centroid,
            ]

            if self.subcube_nr is not None:
                row.append(self.subcube_nr)

            rows.append(row)

        return rows

    def make_table(self, save=True) -> astropy.table.table.Table:
        """Create table of the decomposition results.

        Parameters
        ----------
        save : Set to `True` if the table should be saved.

        Returns
        -------
        table_results : Table of the decomposition results.

        """
        import gausspyplus.parallel_processing.parallel_processing

        gausspyplus.parallel_processing.parallel_processing.init_workers([self.decomposition["index_fit"], [self]])

        results_list = gausspyplus.parallel_processing.parallel_processing.run_parallel(
            use_ncpus=self.use_ncpus, function="make_table"
        )

        for i, item in enumerate(results_list):
            if not isinstance(item, list):
                report(f"Error for spectrum with index {i}: {item}")
                continue

        # results_list = [item for item in results_list if len(item) > 0]
        results_list = np.array([item for sublist in results_list for item in sublist])

        names = [
            "x_pos",
            "y_pos",
            self.wcs.wcs.lngtyp,
            self.wcs.wcs.lattyp,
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
        ]

        dtype = ["i4"] * 2 + ["f4"] * 14 + ["i4"] * 7

        if self.subcube_nr is not None:
            names.append("subcube_nr")
            dtype.append("i4")

        table_results = Table(data=results_list, names=names, dtype=dtype)

        for key in names[2:16]:
            table_results[key].format = "{0:.4f}"

        if save:
            filename = f"{self.fin_filename}.dat"
            path_to_table = Path(self.dirpath_table) / filename
            table_results.write(path_to_table, format="ascii", overwrite=True)
            report(f"'{filename}' in '{self.decomp_dirname}'", task="save")

        return table_results

    def save_final_results(self):
        """Save the results of the spatially coherent refitting iterations."""
        filename = f"{self.fin_filename}.pickle"
        path_to_file = Path(self.decomp_dirname) / filename
        with open(path_to_file, "wb") as pickle_file:
            pickle.dump(self.decomposition, pickle_file, protocol=2)
        report(f"'{filename}' in '{self.decomp_dirname}'", task="save")

    def produce_map(
        self,
        keyword: Literal["error", "best_fit_rchi2", "N_components"] = "error",
        comments: list | None = None,
        suffix: str = "",
        save: bool = True,
        dtype: str = "float32",
    ) -> astropy.io.fits.HDUList:
        """Generate an array/FITS map of a GaussPy+ quantity.

        Parameters
        ----------
        keyword : Keyword contained in GaussPy+ dictionary whose values should be made into an array.
        comments : List of strings that are added to the FITS header of the map.
        suffix : Suffix that is added to the filename.
        save : Set to `True` if the map should be saved.
        dtype : Valid dtype for the resulting map.

        Returns
        -------
        FITS HDU object of the map.

        """
        if comments is None:
            comments = []
        # TODO: routine in case pickled_data is missing the header key
        shape = (self.header["NAXIS2"], self.header["NAXIS1"])
        array = np.ones((shape[0], shape[1])) * np.nan

        if keyword in self.pickled_data:
            data = self.pickled_data[keyword]
        elif keyword in self.decomposition:
            data = self.decomposition[keyword]

        for (y, x), value in zip(self.pickled_data["location"], data, strict=True):
            if value is None:
                continue

            try:
                array[y, x] = value
            except ValueError:
                array[y, x] = value[0]

        header = change_header(header=self.header.copy(), format="pp", comments=comments)

        array = array.astype(dtype)

        if save:
            filename = Path(self.path_to_pickle_file).stem if keyword == "error" else self.filename

            filename = f"{filename}{suffix}.fits"
            path_to_file = Path(self.dirpath_gpy, "gpy_maps", filename)

            save_fits(data=array, header=header, path_to_file=path_to_file, verbose=False)
            report(f"\n'{filename}' in '{path_to_file.parent}'", task="save")

        return fits.PrimaryHDU(array, header)

    def produce_noise_map(
        self,
        comments: list | None = None,
        suffix: str = "_noise_map",
        save: bool = True,
        dtype: str = "float32",
        get_hdu: bool = False,
        get_data: bool = False,
        get_header: bool = False,
    ) -> tuple | None:
        """Produce a map of the rms noise values.

        Parameters
        ----------
        comments : List of strings that are added to the FITS header of the map.
        suffix : Suffix that is added to the filename.
        save : Set to `True` if the map should be saved.
        dtype : Valid dtype for the resulting map.
        get_hdu : Default is `False`. If set to `True`, an astropy.io.fits.HDUList is returned. Overrides 'get_data'
            and 'get_header'.
        get_data : Default is `False`. Returns a numpy.ndarray of the FITS array.
        get_header : Default is `False`. Returns a astropy.io.fits.Header of the FITS array.

        Returns
        -------
        Result from `return_hdu_options`.

        """
        if not self.initialized_state:
            self.check_settings()
            self.initialize()
        if comments is None:
            comments = ["Rms noise values."]
        hdu = self.produce_map(keyword="error", comments=comments, suffix=suffix, save=save, dtype=dtype)
        return return_hdu_options(hdu=hdu, get_hdu=get_hdu, get_data=get_data, get_header=get_header)

    def produce_rchi2_map(
        self,
        suffix: str = "_rchi2_map",
        save: bool = True,
        dtype: str = "float32",
        get_hdu: bool = False,
        get_data: bool = False,
        get_header: bool = False,
        comments: list | None = None,
    ) -> tuple | None:
        """Produce a map of the reduced chi-square values.

        Parameters
        ----------
        comments : List of strings that are added to the FITS header of the map.
        suffix : Suffix that is added to the filename.
        save : Set to `True` if the map should be saved.
        dtype : Valid dtype for the resulting map.
        get_hdu : Default is `False`. If set to `True`, an astropy.io.fits.HDUList is returned. Overrides 'get_data'
            and 'get_header'.
        get_data : Default is `False`. Returns a numpy.ndarray of the FITS array.
        get_header : Default is `False`. Returns a astropy.io.fits.Header of the FITS array.

        Returns
        -------
        Result from `return_hdu_options`.

        """
        if not self.initialized_state:
            self.check_settings()
            self.initialize()
        if comments is None:
            comments = ["Reduced chi-square values."]
        hdu = self.produce_map(
            keyword="best_fit_rchi2",
            comments=comments,
            suffix=suffix,
            save=save,
            dtype=dtype,
        )
        return return_hdu_options(hdu=hdu, get_hdu=get_hdu, get_data=get_data, get_header=get_header)

    def produce_component_map(
        self,
        suffix: str = "_component_map",
        save: bool = True,
        dtype: str = "float32",
        get_hdu: bool = False,
        get_data: bool = False,
        get_header: bool = False,
        comments: list | None = None,
    ) -> tuple | None:
        """Produce a map of the number of fitted Gaussian components.

        Parameters
        ----------
        comments : List of strings that are added to the FITS header of the map.
        suffix : Suffix that is added to the filename.
        save : Set to `True` if the map should be saved.
        dtype : Valid dtype for the resulting map.
        get_hdu : Default is `False`. If set to `True`, an astropy.io.fits.HDUList is returned. Overrides 'get_data'
            and 'get_header'.
        get_data : Default is `False`. Returns a numpy.ndarray of the FITS array.
        get_header : Default is `False`. Returns a astropy.io.fits.Header of the FITS array.

        Returns
        -------
        Result from `return_hdu_options`.

        """
        if not self.initialized_state:
            self.check_settings()
            self.initialize()
        if comments is None:
            comments = ["Number of fitted Gaussian components."]
        hdu = self.produce_map(
            keyword="N_components",
            comments=comments,
            suffix=suffix,
            save=save,
            dtype=dtype,
        )

        return return_hdu_options(hdu, get_hdu=get_hdu, get_data=get_data, get_header=get_header)

    def make_cube(
        self,
        mode: Literal["full_decomposition", "integrated_intensity", "main_component"] = "full_decomposition",
        save: bool = True,
        get_hdu: bool = False,
        get_data: bool = False,
        get_header: bool = False,
        dtype: str = "float32",
    ) -> tuple | None:
        """Create FITS cube of the decomposition results.

        Parameters
        ----------
        mode : 'full_decomposition' recreates the whole FITS cube, 'integrated_intensity' creates a cube with the
            integrated intensity values of the Gaussian components placed at their mean positions, 'main_component'
            only retains the fitted component with the largest amplitude value
        save : Set to `True` if the map should be saved.
        dtype : Valid dtype for the resulting map.
        get_hdu : Default is `False`. If set to `True`, an astropy.io.fits.HDUList is returned. Overrides 'get_data'
            and 'get_header'.
        get_data : Default is `False`. Returns a numpy.ndarray of the FITS array.
        get_header : Default is `False`. Returns a astropy.io.fits.Header of the FITS array.

        Returns
        -------
        Result from `return_hdu_options`.

        """
        if not self.initialized_state:
            self.check_settings()
            self.initialize()
        report(f"\ncreate {mode} cube...")

        x = self.header["NAXIS1"]
        y = self.header["NAXIS2"]
        z = self.header["NAXIS3"]

        array = np.zeros([z, y, x], dtype=np.float32)
        n_spectra = len(self.decomposition["N_components"])

        for idx in range(n_spectra):
            ncomps = self.decomposition["N_components"][idx]
            if ncomps is None:
                continue

            ypos = self.location[idx][0]
            xpos = self.location[idx][1]

            amps = self.decomposition["amplitudes_fit"][idx]
            fwhms = self.decomposition["fwhms_fit"][idx]
            means = self.decomposition["means_fit"][idx]

            if self.main_beam_efficiency is not None:
                amps = [amp / self.main_beam_efficiency for amp in amps]

            if mode == "main_component" and ncomps > 0:
                j = amps.index(max(amps))
                array[:, ypos, xpos] = single_component_gaussian_model(amps[j], fwhms[j], means[j], self.channels)
            elif mode == "integrated_intensity" and ncomps > 0:
                for j in range(ncomps):
                    integrated_intensity = area_of_gaussian(amps[j], fwhms[j] * self.velocity_increment)
                    channel = round(means[j])
                    if self.channels[0] <= channel <= self.channels[-1]:
                        array[channel, ypos, xpos] += integrated_intensity
            elif mode == "full_decomposition":
                array[:, ypos, xpos] = multi_component_gaussian_model(amps, fwhms, means, self.channels)

            nans = self.nan_mask[:, ypos, xpos]
            array[:, ypos, xpos][nans] = np.nan

        array[self.nan_mask] = np.nan
        array = array.astype(dtype)

        if mode == "main_component":
            comment = "Fit component with highest amplitude per spectrum."
            filename = f"{self.filename}{self.suffix or ''}_main.fits"
        elif mode == "integrated_intensity":
            comment = "Integrated intensity of fit component at VLSR position."
            filename = f"{self.filename}{self.suffix or ''}_int_tot.fits"
        elif mode == "full_decomposition":
            comment = "Recreated dataset from fit components."
            filename = f"{self.filename}{self.suffix or ''}_decomp.fits"

        comments = ["GaussPy+ decomposition results:"]
        comments.append(comment)
        if self.main_beam_efficiency is not None:
            comments.append(f"Corrected for main beam efficiency of {self.main_beam_efficiency}.")

        header = update_header(header=self.header.copy(), comments=comments, write_meta=True)

        if save:
            path_to_file = Path(self.decomp_dirname, "FITS", filename)
            save_fits(data=array, header=header, path_to_file=path_to_file, verbose=False)
            report(f"'{filename}' in '{path_to_file.parent}'", task="save")

        hdu = fits.PrimaryHDU(data=array, header=header)

        return return_hdu_options(hdu=hdu, get_hdu=get_hdu, get_data=get_data, get_header=get_header)
