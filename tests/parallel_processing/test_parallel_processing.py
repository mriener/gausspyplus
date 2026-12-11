"""Tests for the parallel processing helper.

The process pool is unavailable in restricted environments (the operating
system can deny the semaphores it needs); in those environments the pool test
is skipped. The serial path is exercised by the other tests of this file.
"""

import pytest

from gausspyplus.parallel_processing.parallel_processing import run_parallel, parallel_process


def _square(x):
    return x * x


def test_parallel_process_front_num_zero():
    """Serial execution with an empty serial prefix returns the mapped array in order."""
    # n_jobs=1 runs serially; front_num=0 must yield an empty serial prefix
    assert parallel_process([1, 2, 3, 4], _square, n_jobs=1, front_num=0) == [1, 4, 9, 16]


def test_parallel_process_front_num_larger_than_array():
    """A serial prefix larger than the array consumes the whole array serially."""
    # a serial prefix larger than the array consumes the whole array; the
    # parallel remainder is empty
    assert parallel_process([1, 2, 3, 4], _square, n_jobs=1, front_num=10) == [1, 4, 9, 16]


def test_parallel_process_front_num_subset():
    """The serial prefix and the remaining array are both mapped to the function."""
    assert parallel_process([1, 2, 3, 4], _square, n_jobs=1, front_num=2) == [1, 4, 9, 16]


def test_run_parallel_unknown_function_name_raises():
    """An unknown function name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown function name"):
        run_parallel(use_ncpus=1, function="does_not_exist")


def test_parallel_process_pool_and_error_collection():
    """The process pool computes the results in order and exceptions of the
    workers are collected in the results instead of raised."""
    try:
        results = parallel_process(array=[1, 2, 3, "a", "b"], function=int, n_jobs=2)
    except PermissionError:
        pytest.skip("process pools are unavailable in this environment")

    assert results[:3] == [1, 2, 3]
    assert isinstance(results[3], ValueError)
    assert isinstance(results[4], ValueError)
