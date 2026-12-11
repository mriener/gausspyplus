import numpy as np


def remove_elements_at_indices(
    array: list | np.ndarray,
    indices: int | list | np.ndarray,
    n_subarrays: int = 1,
) -> list:
    """Remove elements at specified indices from an array.

    If n_subarrays > 1, the input array is split into n_sublist arrays first and the indices are removed for each
    individual subarray. These subarrays are then concatenated again and returned as a single array.

    :param array: List or numpy array for which elements should be removed.
    :param indices: Remove all elements at these indices.
    :param n_subarrays: Whether the input array should be treated as a flattened version of n subarrays.
    :return: Updated list from with all elements at the supplied indices removed.
    """

    # the result stays a plain list: the callers feed the values back into the fit solution
    # dictionaries, which hold plain lists
    return np.concatenate(
        [np.delete(subarray, indices) for subarray in np.split(np.array(array), n_subarrays)]
    ).tolist()
