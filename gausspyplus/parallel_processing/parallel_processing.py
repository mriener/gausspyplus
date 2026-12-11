"""Parallelization routines."""

import multiprocessing
import pickle
import signal

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from gausspyplus.decomposition.gp import GaussianDecomposer
from gausspyplus.preparation.noise_estimation import determine_noise
from gausspyplus.preparation.prepare import GaussPyPrepare
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting
from gausspyplus.training.training_set import GaussPyTrainingSet
from gausspyplus.processing.finalize import Finalize

# ------------MULTIPROCESSING------------

# The worker functions in this module read module-level state (worker_params,
# worker_data, ...) that is set in the parent process, so the process pool
# requires the 'fork' start method to inherit that state. Fall back to the
# platform default where 'fork' is unavailable (e.g. Windows).
try:
    _mp_context = multiprocessing.get_context("fork")
except ValueError:
    _mp_context = multiprocessing.get_context()


def init_training_set_worker():
    """Worker initializer to ignore Keyboard interrupt."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)


def init_gausspy(*args):
    global decomposer, path_to_prepared_spectra, spectrum_indices, prepared_spectra
    if args:
        decomposer, prepared_spectra, spectrum_indices = args[0]
    else:
        with open("batchdecomp_temp.pickle", "rb") as pickle_file:
            decomposer, path_to_prepared_spectra, spectrum_indices = pickle.load(pickle_file, encoding="latin1")
        with open(path_to_prepared_spectra, "rb") as pickle_file:
            prepared_spectra = pickle.load(pickle_file, encoding="latin1")
    if spectrum_indices is None:
        spectrum_indices = np.arange(len(prepared_spectra["data_list"]))


def init_workers(worker_setup):
    global worker_indices, worker_data, worker_params
    worker_data, worker_params = worker_setup
    worker_indices = np.arange(worker_data if isinstance(worker_data, int) else len(worker_data))


def calculate_noise(i):
    xpos = worker_data[i][1]
    ypos = worker_data[i][0]
    spectrum = worker_params[0][:, ypos, xpos]
    return determine_noise(
        spectrum=spectrum,
        max_consecutive_channels=worker_params[1],
        pad_channels=worker_params[2],
        idx=i,
        average_rms=worker_params[3],
    )


def decompose_one(i):
    if prepared_spectra["data_list"][i] is None:
        return None
    if "signal_ranges" in list(prepared_spectra.keys()):
        signal_ranges = prepared_spectra["signal_ranges"][i]
        noise_spike_ranges = prepared_spectra["noise_spike_ranges"][i]
    else:
        signal_ranges, noise_spike_ranges = None, None

    # the output dictionaries of the prepare and training-set stages always define the index of each spectrum
    return GaussianDecomposer.decompose(
        self=decomposer,
        xdata=prepared_spectra["x_values"],
        ydata=prepared_spectra["data_list"][i],
        edata=prepared_spectra["error"][i] * np.ones(len(prepared_spectra["x_values"])),
        idx=prepared_spectra["index"][i],
        signal_ranges=signal_ranges,
        noise_spike_ranges=noise_spike_ranges,
    )


def refit_spectrum_phase_1(i):
    return SpatialFitting.refit_spectrum_phase_1(self=worker_params[0], index=worker_data[i], i=i)


def refit_spectrum_phase_2(i):
    return SpatialFitting.refit_spectrum_phase_2(self=worker_params[0], index=worker_data[i], i=i)


def prepare_spectrum(i):
    return GaussPyPrepare.prepare_spectrum(self=worker_params[0], index=i)


def decompose_training_set_spectrum(i):
    return GaussPyTrainingSet.decompose(self=worker_params[0], index=worker_data[i])


def make_table(i):
    return Finalize.get_table_rows(self=worker_params[0], idx=worker_data[i])


def parallel_process(array, function, n_jobs=16, use_kwargs=False, front_num=3):
    """A parallel version of the map function with a progress bar.

    Credit: http://danshiebler.com/2016-09-14-parallel-progress-bar/

    Args:
        array (array-like): An array to iterate over.
        function (function): A python function to apply to the elements of array
        n_jobs (int, default=16): The number of cores to use
        use_kwargs (boolean, default=False): Whether to consider the elements of array as dictionaries of
            keyword arguments to function
        front_num (int, default=3): The number of iterations to run serially before kicking off the parallel job.
            Useful for catching bugs
    Returns:
        [function(array[0]), function(array[1]), ...]
    """
    # We run the first few iterations serially to catch bugs
    front = [function(**a) if use_kwargs else function(a) for a in array[:front_num]]
    # If we set n_jobs to 1, just run a list comprehension. This is useful for benchmarking and debugging.
    if n_jobs == 1:
        return front + [function(**a) if use_kwargs else function(a) for a in tqdm(array[front_num:])]
    # Assemble the workers
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=_mp_context) as pool:
        # Pass the elements of array into function
        if use_kwargs:
            futures = [pool.submit(function, **a) for a in array[front_num:]]
        else:
            futures = [pool.submit(function, a) for a in array[front_num:]]
        kwargs = {
            "total": len(futures),
            "unit": "it",
            "unit_scale": True,
            "leave": True,
        }
        # Print out the progress as tasks complete
        for _ in tqdm(as_completed(futures), **kwargs):
            pass
    results = []
    # Get the results from the futures.
    for future in tqdm(futures):
        try:
            results.append(future.result())
        except Exception as e:
            results.append(e)
    return front + results


def run_parallel(use_ncpus=None, function="noise"):
    # Multiprocessing code
    ncpus = multiprocessing.cpu_count()
    if use_ncpus is None:
        use_ncpus = int(ncpus * 0.75)
    print(f"Using {use_ncpus} of {ncpus} cpus")
    try:
        if function == "noise":
            results_list = parallel_process(array=worker_indices, function=calculate_noise, n_jobs=use_ncpus)
        elif function == "gausspy_decompose":
            results_list = parallel_process(array=spectrum_indices, function=decompose_one, n_jobs=use_ncpus)
        elif function == "prepare_spectrum":
            results_list = parallel_process(array=worker_indices, function=prepare_spectrum, n_jobs=use_ncpus)
        elif function == "refit_phase_1":
            results_list = parallel_process(array=worker_indices, function=refit_spectrum_phase_1, n_jobs=use_ncpus)
        elif function == "refit_phase_2":
            results_list = parallel_process(array=worker_indices, function=refit_spectrum_phase_2, n_jobs=use_ncpus)
        elif function == "make_table":
            results_list = parallel_process(array=worker_indices, function=make_table, n_jobs=use_ncpus)
        else:
            raise ValueError(f"Unknown function name: {function!r}")
    except KeyboardInterrupt:
        print("KeyboardInterrupt... quitting.")
        quit()
    return results_list


def run_parallel_training_set(total, use_ncpus=None):
    # Multiprocessing code
    ncpus = multiprocessing.cpu_count()
    if use_ncpus is None:
        use_ncpus = int(0.75 * ncpus)
    print(f"using {use_ncpus} out of {ncpus} cpus")
    # the fork context is required: the workers inherit the module state
    # (worker_indices, worker_data, worker_params) from the parent process
    pool = _mp_context.Pool(processes=use_ncpus, initializer=init_training_set_worker)

    try:
        results_list = []
        counter = 0
        pbar = tqdm(total=total)
        for result in pool.imap_unordered(func=decompose_training_set_spectrum, iterable=worker_indices):
            if result is not None:
                counter += 1
                pbar.update(1)
                results_list.append(result)
            if counter == total:
                break
        pbar.close()

    except KeyboardInterrupt:
        print("KeyboardInterrupt... quitting.")
        pool.terminate()
        quit()
    pool.close()
    del pool
    return results_list


if __name__ == "__main__":
    pass
