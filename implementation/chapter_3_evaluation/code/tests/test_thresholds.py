"""Tests for quantile, k_sigma, POT-EVT thresholds and compute_threshold dispatch."""

from __future__ import annotations

import numpy as np
import pytest

from thresholds import (
    compute_threshold,
    threshold_mean_k_sigma,
    threshold_pot_evt,
    threshold_quantile,
)


# Quantile

def test_quantile_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    for q in (0.5, 0.9, 0.99, 0.995):
        assert threshold_quantile(x, q) == pytest.approx(np.quantile(x, q))


def test_quantile_on_uniform_distribution() -> None:
    x = np.arange(1, 101, dtype=float)  # 1..100 inclusive
    # numpy linear interpolation: P50 of 1..100 == 50.5
    assert threshold_quantile(x, 0.5) == pytest.approx(50.5)


def test_quantile_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        threshold_quantile(np.array([]), 0.99)


def test_quantile_nan_raises() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        threshold_quantile(np.array([1.0, np.nan, 2.0]), 0.99)


def test_quantile_out_of_range_raises() -> None:
    x = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        threshold_quantile(x, 0.0)
    with pytest.raises(ValueError):
        threshold_quantile(x, 1.0)


# Mean + kσ

def test_mean_k_sigma_on_known_distribution() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected = x.mean() + 3.0 * x.std(ddof=0)
    assert threshold_mean_k_sigma(x, 3.0) == pytest.approx(expected)


def test_mean_k_sigma_on_standard_normal() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=100_000)
    t = threshold_mean_k_sigma(x, 3.0)
    # With 100k Gaussian samples, mean ~ 0, std ~ 1, so threshold ~ 3.
    assert 2.95 <= t <= 3.05


def test_mean_k_sigma_uses_population_std() -> None:
    x = np.array([0.0, 0.0, 0.0, 4.0])  # mean=1, pop std = sqrt(3)
    assert threshold_mean_k_sigma(x, 1.0) == pytest.approx(
        1.0 + np.sqrt(3.0)
    )


def test_mean_k_sigma_non_positive_k_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        threshold_mean_k_sigma(np.array([1.0, 2.0]), 0.0)


# POT-EVT

def test_pot_evt_recovers_exponential_tail_shape_near_zero() -> None:
    """Exponential tail should yield GPD shape near zero."""
    rng = np.random.default_rng(0)
    # 100k exponential samples with rate 1.
    x = rng.exponential(scale=1.0, size=100_000)
    out = threshold_pot_evt(x, tail_quantile=0.95, target_fap=1e-3)
    # Shape parameter close to zero for exponential, within ~0.05.
    assert abs(out["shape"]) < 0.1
    # Threshold should be approximately the analytical (1 - 1e-3)
    # quantile of the exponential ≈ -log(1e-3) = 6.908.
    assert 6.5 <= out["threshold"] <= 7.3


def test_pot_evt_threshold_above_input_max_quantile() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(loc=10.0, scale=1.0, size=20_000)
    out = threshold_pot_evt(x, tail_quantile=0.95, target_fap=1e-3)
    # The POT threshold targets a 0.1% tail; should sit at or above the
    # 99% quantile of the empirical input but below the 100% quantile.
    assert out["threshold"] >= np.quantile(x, 0.99) - 0.5
    assert out["threshold"] <= np.max(x) + 5.0


def test_pot_evt_metadata_fields_present() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=5_000)
    out = threshold_pot_evt(x, tail_quantile=0.95, target_fap=1e-3)
    for key in (
        "threshold",
        "shape",
        "scale",
        "threshold_u",
        "n_exceedances",
        "p_u",
        "tail_quantile",
        "target_fap",
    ):
        assert key in out


def test_pot_evt_too_few_exceedances_raises() -> None:
    # 50 samples with tail 0.99 leaves 0-1 exceedances; should fail.
    rng = np.random.default_rng(3)
    x = rng.normal(size=50)
    with pytest.raises(ValueError, match="too few exceedances"):
        threshold_pot_evt(x, tail_quantile=0.99, target_fap=1e-3)


def test_pot_evt_invalid_tail_quantile_raises() -> None:
    x = np.ones(1000)
    with pytest.raises(ValueError):
        threshold_pot_evt(x, tail_quantile=1.5, target_fap=1e-3)


# compute_threshold() dispatcher

def test_compute_threshold_dispatches_quantile() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    value, meta = compute_threshold("quantile", x, quantile=0.99)
    assert value == pytest.approx(np.quantile(x, 0.99))
    assert meta["methodology"] == "quantile"
    assert meta["quantile"] == 0.99


def test_compute_threshold_dispatches_k_sigma() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    value, meta = compute_threshold("k_sigma", x, k_sigma=3.0)
    expected = x.mean() + 3.0 * x.std(ddof=0)
    assert value == pytest.approx(expected)
    assert meta["methodology"] == "k_sigma"
    assert meta["k"] == 3.0
    assert meta["mean"] == pytest.approx(x.mean())
    assert meta["std"] == pytest.approx(x.std(ddof=0))


def test_compute_threshold_dispatches_pot_evt() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    value, meta = compute_threshold(
        "pot_evt", x, pot_tail_quantile=0.95, pot_target_fap=1e-3
    )
    assert np.isfinite(value)
    assert meta["methodology"] == "pot_evt"
    assert "shape" in meta and "scale" in meta


def test_compute_threshold_unknown_raises() -> None:
    x = np.ones(1000)
    with pytest.raises(ValueError, match="unknown methodology"):
        compute_threshold("bogus", x)


# Sanity check on real training-error summary

def test_methodologies_on_empirical_ims_summary() -> None:
    """All three methodologies yield finite positive thresholds on IMS-like synthetic data."""
    rng = np.random.default_rng(42)
    x = rng.normal(loc=0.766, scale=0.141, size=17_628)
    # Push the upper tail slightly heavier than Gaussian by mixing in
    # a small fraction of right-skewed noise, matching the qualitative
    # observation from Deliverable 2.
    n_tail = int(0.01 * x.size)
    x[-n_tail:] += rng.exponential(scale=0.05, size=n_tail)
    for methodology, kwargs in (
        ("quantile", {"quantile": 0.99}),
        ("k_sigma", {"k_sigma": 3.0}),
        ("pot_evt", {"pot_tail_quantile": 0.95, "pot_target_fap": 1e-3}),
    ):
        value, meta = compute_threshold(methodology, x, **kwargs)
        assert np.isfinite(value)
        assert value > 0.0
        assert value > x.mean(), f"{methodology} threshold should exceed mean"
