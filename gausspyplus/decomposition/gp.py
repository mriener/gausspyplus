import pickle

import numpy as np

from gausspyplus.training import gradient_descent
from gausspyplus.decomposition.gaussian_functions import split_params
from gausspyplus.decomposition import agd_decomposer


class GaussianDecomposer:
    def __init__(self, filename=None):
        if filename:
            with open(filename, "rb") as pickle_file:
                temp = pickle.load(pickle_file, encoding="latin1")
            self.params = temp.params
        else:
            self.params = {
                "alpha1": None,
                "alpha2": None,
                "training_results": None,
                "settings_improve_fit": None,
                "use_ncpus": None,
                "phase": "one",
                "SNR2_thresh": 5.0,
                "SNR_thresh": 5.0,
                "verbose": False,
                "plot": False,
                "perform_final_fit": True,
            }

    def __setstate__(self, state):
        # decomposers pickled before the settings dict was renamed still carry
        # it under its former name; map it so they load unchanged
        if "params" not in state and "p" in state:
            state["params"] = state.pop("p")
        self.__dict__.update(state)

    def load_training_data(self, filename):
        with open(filename, "rb") as pickle_file:
            self.params["training_data"] = pickle.load(pickle_file, encoding="latin1")

    def train(
        self,
        alpha1_initial: float | None = None,
        alpha2_initial: float | None = None,
        plot: bool = False,
        verbose: bool = False,
        learning_rate: float = 0.9,
        eps: float = 0.25,
        MAD: float = 0.1,
        logger: bool = False,
    ) -> None:
        """Solve for optimal values of alpha1 (and alpha2) using training data."""
        print("Training...")

        (
            self.params["alpha1"],
            self.params["alpha2"],
            self.params["training_results"],
        ) = gradient_descent.train(
            alpha1_initial=alpha1_initial,
            alpha2_initial=alpha2_initial,
            training_data=self.params["training_data"],
            phase=self.params["phase"],
            SNR_thresh=self.params["SNR_thresh"],
            SNR2_thresh=self.params["SNR2_thresh"],
            plot=plot,
            eps=eps,
            verbose=verbose,
            learning_rate=learning_rate,
            MAD=MAD,
            logger=logger,
        )

    def decompose(
        self,
        xdata: np.ndarray,
        ydata: np.ndarray,
        edata: np.ndarray,
        idx: int | None = None,
        signal_ranges: list | None = None,
        noise_spike_ranges: list | None = None,
    ) -> dict:
        """Decompose a single spectrum using current parameters."""
        results = agd_decomposer.AGD(
            xdata,
            ydata,
            edata,
            idx=idx,
            signal_ranges=signal_ranges,
            noise_spike_ranges=noise_spike_ranges,
            alpha1=self.params["alpha1"],
            alpha2=(self.params["alpha2"] if self.params["phase"] == "two" else None),
            settings_improve_fit=self.params["settings_improve_fit"],
            phase=self.params["phase"],
            verbose=self.params["verbose"],
            SNR_thresh=self.params["SNR_thresh"],
            SNR2_thresh=self.params["SNR2_thresh"],
            plot=self.params["plot"],
            perform_final_fit=self.params["perform_final_fit"],
        )
        return results

    def set(self, key, value):
        if key in self.params:
            self.params[key] = value
        else:
            print("Given key does not exist.")

    def batch_decomposition(self, *args, spectrum_indices=None, prepared_spectra=None):
        """Decompose prepared spectra in AGD format; spectrum_indices is either None or an integer list."""
        from gausspyplus.parallel_processing import parallel_processing

        if args:
            path_to_prepared_spectra = args[0]
            # Dump information to hard drive to allow multiprocessing
            with open("batchdecomp_temp.pickle", "wb") as pickle_file:
                pickle.dump([self, path_to_prepared_spectra, spectrum_indices], pickle_file, protocol=2)
            parallel_processing.init_gausspy()
            result_list = parallel_processing.run_parallel(
                use_ncpus=self.params["use_ncpus"], function="gausspy_decompose"
            )
        else:
            # if only a single spectrum is decomposed
            parallel_processing.init_gausspy([self, prepared_spectra, spectrum_indices])
            result_list = [parallel_processing.decompose_one(0)]

        new_keys = [
            "index_fit",
            "amplitudes_fit",
            "fwhms_fit",
            "means_fit",
            "N_components_initial",
            "amplitudes_initial",
            "fwhms_initial",
            "means_initial",
            "amplitudes_fit_err",
            "fwhms_fit_err",
            "means_fit_err",
            "best_fit_rchi2",
            "best_fit_aicc",
            "N_components",
            "N_neg_res_peak",
            "N_blended",
            "log_gplus",
            "pvalue",
            "quality_control",
        ]

        output_data = {key: [] for key in new_keys}

        failed_decompositions = []

        for i, result in enumerate(result_list):
            try:
                # Save best-fit parameters
                output_data["index_fit"].append(result["index"])
                ncomps = result["N_components"]
                output_data["N_components"].append(ncomps)
                if ncomps > 0:
                    amps, fwhms, offsets = split_params(params=result["best_fit_parameters"], ncomps=ncomps)
                    output_data["amplitudes_fit"].append(amps)
                    output_data["fwhms_fit"].append(fwhms)
                    output_data["means_fit"].append(offsets)

                    # Final fit errors
                    amps_err, fwhms_err, offsets_err = split_params(params=result["best_fit_errors"], ncomps=ncomps)
                    output_data["amplitudes_fit_err"].append(amps_err)
                    output_data["fwhms_fit_err"].append(fwhms_err)
                    output_data["means_fit_err"].append(offsets_err)
                else:
                    for key in [
                        "amplitudes_fit",
                        "fwhms_fit",
                        "means_fit",
                        "amplitudes_fit_err",
                        "fwhms_fit_err",
                        "means_fit_err",
                    ]:
                        output_data[key].append([])

                # Save initial guesses if something was found
                ncomps_ini = len(result["initial_parameters"]) // 3
                output_data["N_components_initial"].append(ncomps_ini)
                if ncomps_ini > 0:
                    amps_ini, fwhms_ini, offsets_ini = split_params(
                        params=result["initial_parameters"], ncomps=ncomps_ini
                    )
                    output_data["means_initial"].append(offsets_ini)
                    output_data["fwhms_initial"].append(fwhms_ini)
                    output_data["amplitudes_initial"].append(amps_ini)
                else:
                    for key in [
                        "amplitudes_initial",
                        "fwhms_initial",
                        "means_initial",
                    ]:
                        output_data[key].append([])

                for key in [
                    "best_fit_rchi2",
                    "best_fit_aicc",
                    "N_neg_res_peak",
                    "N_blended",
                    "log_gplus",
                    "pvalue",
                    "quality_control",
                ]:
                    output_data[key].append(result.get(key, None))
            except TypeError:
                if result is not None:
                    failed_decompositions.append(f"Problem with index {i}: {result}")

                for key in new_keys:
                    output_data[key].append(None)
                output_data["index_fit"][i] = i

        if failed_decompositions:
            print("Could not fit the following spectra and replaced their entries with None:")
            for item in failed_decompositions:
                print(item)

        return output_data
