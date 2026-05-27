"""Per-bin z-score normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline import (
    apply_zscore,
    compute_zscore_params,
    invert_zscore,
)


def _random_db(n_windows: int = 5000, n_bins: int = 154) -> np.ndarray:
    """Fake dB FFT training tensor for tests."""
    rng = np.random.default_rng(seed=42)
    base_means = rng.uniform(-30, 0, size=n_bins)
    base_stds = rng.uniform(0.5, 3.0, size=n_bins)
    return rng.normal(loc=base_means, scale=base_stds,
                      size=(n_windows, n_bins))


# compute_zscore_params()

def test_compute_zscore_params_shapes() -> None:
    db = _random_db()
    mean, std = compute_zscore_params(db)
    assert mean.shape == (154,)
    assert std.shape == (154,)


def test_compute_zscore_params_rejects_1d() -> None:
    with pytest.raises(ValueError):
        compute_zscore_params(np.zeros(154))


# apply_zscore — per-bin mean ≈ 0, std ≈ 1

def test_apply_zscore_per_bin_mean_zero() -> None:
    db = _random_db()
    mean, std = compute_zscore_params(db)
    z = apply_zscore(db, mean, std)
    # Per-bin mean across windows must be ~0 (within floating-point noise).
    per_bin_mean = z.mean(axis=0)
    assert np.all(np.abs(per_bin_mean) < 1e-10)


def test_apply_zscore_per_bin_std_one() -> None:
    db = _random_db()
    mean, std = compute_zscore_params(db)
    z = apply_zscore(db, mean, std)
    per_bin_std = z.std(axis=0, ddof=0)
    assert np.all(np.abs(per_bin_std - 1.0) < 1e-10)


def test_apply_zscore_raises_on_zero_std() -> None:
    """Constant bin across all windows should raise, not silently NaN."""
    db = _random_db()
    db[:, 17] = 5.0  # bin 17 is now constant
    mean, std = compute_zscore_params(db)
    with pytest.raises(ValueError, match="Zero standard deviation"):
        apply_zscore(db, mean, std)


# Round-trip (apply then invert)

def test_invert_zscore_recovers_input() -> None:
    """Round-trip: z-score then invert recovers dB values."""
    db = _random_db()
    mean, std = compute_zscore_params(db)
    z = apply_zscore(db, mean, std)
    recovered = invert_zscore(z, mean, std)
    # Should recover the original dB-scaled tensor to within FP precision.
    assert np.allclose(recovered, db, atol=1e-10, rtol=0)


def test_invert_zscore_idempotent_when_already_normalised() -> None:
    """Invert then forward z-score returns the original normalised tensor."""
    db = _random_db()
    mean, std = compute_zscore_params(db)
    z = apply_zscore(db, mean, std)
    round_trip = apply_zscore(invert_zscore(z, mean, std), mean, std)
    assert np.allclose(round_trip, z, atol=1e-10, rtol=0)


# Train stats applied to val/eval (not recomputed)

def test_apply_zscore_to_held_out_data_uses_training_params() -> None:
    """Train stats only — val/eval get the same mean/std, not recomputed."""
    db_train = _random_db(n_windows=4000)
    db_val = _random_db(n_windows=1000) + 1.0   # held-out, shifted

    mean, std = compute_zscore_params(db_train)
    z_val = apply_zscore(db_val, mean, std)

    # When applied to held-out data, per-bin mean is NOT exactly zero —
    # because the val distribution does not equal the training distribution.
    # But the transformation must be linear and reversible.
    recovered = invert_zscore(z_val, mean, std)
    assert np.allclose(recovered, db_val, atol=1e-10, rtol=0)
