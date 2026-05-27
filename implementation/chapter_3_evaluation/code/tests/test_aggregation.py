"""Tests for aggregate_per_file in evaluate.py."""

from __future__ import annotations

import numpy as np
import pytest

from evaluate import aggregate_per_file


# mean aggregation

def test_mean_aggregation_simple() -> None:
    err = np.array([1.0, 2.0, 3.0, 10.0, 20.0])
    idx = np.array([0, 0, 0, 1, 1])
    files, values = aggregate_per_file(err, idx, "mean")
    np.testing.assert_array_equal(files, [0, 1])
    np.testing.assert_allclose(values, [2.0, 15.0])


def test_mean_aggregation_interleaved_indices() -> None:
    err = np.array([1.0, 10.0, 2.0, 20.0, 3.0])
    idx = np.array([0, 1, 0, 1, 0])  # files 0 and 1 interleaved
    files, values = aggregate_per_file(err, idx, "mean")
    np.testing.assert_array_equal(files, [0, 1])
    np.testing.assert_allclose(values, [2.0, 15.0])


def test_mean_aggregation_n_files_982_synthetic() -> None:
    rng = np.random.default_rng(0)
    n_files = 982
    windows_per_file = 39
    err = rng.uniform(0.0, 1.0, size=n_files * windows_per_file)
    idx = np.repeat(np.arange(n_files), windows_per_file)
    files, values = aggregate_per_file(err, idx, "mean")
    assert files.shape == (n_files,)
    assert values.shape == (n_files,)
    # Spot check one file
    f5_expected = err[5 * windows_per_file : 6 * windows_per_file].mean()
    np.testing.assert_allclose(values[5], f5_expected)


def test_aggregation_preserves_sort_order() -> None:
    err = np.array([10.0, 1.0, 100.0])
    idx = np.array([2, 0, 1])
    files, _ = aggregate_per_file(err, idx, "mean")
    assert list(files) == sorted(files.tolist())


def test_aggregation_single_window_files() -> None:
    err = np.array([5.0, 6.0, 7.0])
    idx = np.array([0, 1, 2])
    files, values = aggregate_per_file(err, idx, "mean")
    np.testing.assert_array_equal(files, [0, 1, 2])
    np.testing.assert_allclose(values, [5.0, 6.0, 7.0])


# median aggregation

def test_median_aggregation() -> None:
    err = np.array([1.0, 2.0, 3.0, 100.0, 10.0, 20.0, 30.0])
    idx = np.array([0, 0, 0, 0, 1, 1, 1])
    files, values = aggregate_per_file(err, idx, "median")
    np.testing.assert_array_equal(files, [0, 1])
    np.testing.assert_allclose(values, [2.5, 20.0])


# max aggregation

def test_max_aggregation() -> None:
    err = np.array([1.0, 2.0, 100.0, 0.5, 0.6])
    idx = np.array([0, 0, 0, 1, 1])
    files, values = aggregate_per_file(err, idx, "max")
    np.testing.assert_array_equal(files, [0, 1])
    np.testing.assert_allclose(values, [100.0, 0.6])


# quantile aggregation

def test_quantile_aggregation() -> None:
    err = np.arange(1, 41, dtype=float)  # 1..40
    # Single file, n=40. P90 with numpy linear interp on 1..40 == 36.1
    idx = np.zeros(40, dtype=int)
    files, values = aggregate_per_file(
        err, idx, "quantile", aggregation_quantile=0.9
    )
    np.testing.assert_array_equal(files, [0])
    np.testing.assert_allclose(values, [np.quantile(err, 0.9)])


def test_quantile_aggregation_validates_quantile_param() -> None:
    err = np.array([1.0])
    idx = np.array([0])
    with pytest.raises(ValueError):
        aggregate_per_file(
            err, idx, "quantile", aggregation_quantile=1.5
        )


# Error cases

def test_shape_mismatch_raises() -> None:
    err = np.array([1.0, 2.0, 3.0])
    idx = np.array([0, 0])  # short
    with pytest.raises(ValueError, match="shape mismatch"):
        aggregate_per_file(err, idx, "mean")


def test_unknown_aggregation_raises() -> None:
    err = np.array([1.0])
    idx = np.array([0])
    with pytest.raises(ValueError, match="unknown aggregation"):
        aggregate_per_file(err, idx, "bogus")
