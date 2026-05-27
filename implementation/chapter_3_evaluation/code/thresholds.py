"""
Threshold methods mapping healthy reconstruction errors to a scalar cutoff.

Pure functions on a 1-D array of training errors (typically
reconstruction_errors.npz['train'] from chapter 2). The threshold is then
applied to per-file aggregated eval errors.

Canonical primary run uses empirical quantile (P99). mean+k·σ and POT-EVT
are available for sensitivity via EvalConfig.threshold_methodology.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import genpareto


# Quantile threshold (P99 etc.)

def threshold_quantile(errors: np.ndarray, q: float) -> float:
    """Empirical q-quantile of errors.

    Distribution-free; under i.i.d. healthy data targets false-alarm rate
    1 - q. Uses numpy linear interpolation. Raises ValueError if errors is
    empty, non-finite, or q not in (0, 1)."""
    arr = np.asarray(errors).ravel()
    if arr.size == 0:
        raise ValueError("threshold_quantile: errors array is empty")
    if not np.isfinite(arr).all():
        raise ValueError("threshold_quantile: errors contain non-finite values")
    if not (0.0 < q < 1.0):
        raise ValueError(
            f"threshold_quantile: q must lie in (0, 1); got {q}"
        )
    return float(np.quantile(arr, q))


# Mean + k·σ (SPC-style)

def threshold_mean_k_sigma(errors: np.ndarray, k: float) -> float:
    """mean(errors) + k * std(errors) with population std (ddof=0).

    Under Gaussian tails, k=3 is roughly the 99.73rd percentile. IMS training
    tails are moderately heavier, so this can sit 5–10% below empirical
    quantiles. Raises ValueError on empty, non-finite, or non-positive k."""
    arr = np.asarray(errors).ravel()
    if arr.size == 0:
        raise ValueError("threshold_mean_k_sigma: errors array is empty")
    if not np.isfinite(arr).all():
        raise ValueError(
            "threshold_mean_k_sigma: errors contain non-finite values"
        )
    if k <= 0.0:
        raise ValueError(
            f"threshold_mean_k_sigma: k must be positive; got {k}"
        )
    return float(arr.mean() + k * arr.std(ddof=0))


# POT-EVT (Generalised Pareto on the upper tail)

def threshold_pot_evt(
    errors: np.ndarray,
    *,
    tail_quantile: float = 0.95,
    target_fap: float = 1e-3,
) -> dict[str, Any]:
    """GPD fit on upper-tail excesses; threshold for target_fap exceedance rate.

    Steps: u = quantile(errors, tail_quantile); fit GPD to excesses above u
    (genpareto, floc=0); invert survival at target_fap. Exponential limit when
    |shape| < 1e-9. Returns dict with threshold, shape, scale, threshold_u,
    n_exceedances, p_u, tail_quantile, target_fap. Raises ValueError if inputs
    invalid or fewer than 30 exceedances for a stable fit."""
    arr = np.asarray(errors).ravel()
    if arr.size == 0:
        raise ValueError("threshold_pot_evt: errors array is empty")
    if not np.isfinite(arr).all():
        raise ValueError(
            "threshold_pot_evt: errors contain non-finite values"
        )
    if not (0.0 < tail_quantile < 1.0):
        raise ValueError(
            f"threshold_pot_evt: tail_quantile must lie in (0, 1); "
            f"got {tail_quantile}"
        )
    if not (0.0 < target_fap < 1.0):
        raise ValueError(
            f"threshold_pot_evt: target_fap must lie in (0, 1); "
            f"got {target_fap}"
        )

    u = float(np.quantile(arr, tail_quantile))
    excesses = arr[arr > u] - u
    n_exceedances = int(excesses.size)
    if n_exceedances < 30:
        raise ValueError(
            f"threshold_pot_evt: too few exceedances above u="
            f"{u:.6e} for a stable GPD fit (have {n_exceedances}, "
            f"need >= 30). Lower tail_quantile or supply more samples."
        )

    # scipy parameterisation: c == shape (xi), loc, scale. Fixing
    # floc=0 enforces the conventional GPD-on-excesses formulation.
    shape, _loc, scale = genpareto.fit(excesses, floc=0.0)

    p_u = n_exceedances / arr.size

    if abs(shape) < 1e-9:
        # Exponential limit: x = u + sigma * ln(p_u / target_fap)
        threshold = u + scale * float(np.log(p_u / target_fap))
    else:
        threshold = (
            u
            + (scale / shape)
            * ((p_u / target_fap) ** shape - 1.0)
        )

    return {
        "threshold": float(threshold),
        "shape": float(shape),
        "scale": float(scale),
        "threshold_u": float(u),
        "n_exceedances": int(n_exceedances),
        "p_u": float(p_u),
        "tail_quantile": float(tail_quantile),
        "target_fap": float(target_fap),
    }


# compute_threshold() — picks the right function from EvalConfig

def compute_threshold(
    methodology: str,
    errors: np.ndarray,
    *,
    quantile: float = 0.99,
    k_sigma: float = 3.0,
    pot_tail_quantile: float = 0.95,
    pot_target_fap: float = 1e-3,
) -> tuple[float, dict[str, Any]]:
    """Route to quantile, k_sigma, or pot_evt.

    Returns (threshold_value, metadata) with a methodology key and parameters
    for persistence in detection_result.json."""
    if methodology == "quantile":
        value = threshold_quantile(errors, quantile)
        meta = {
            "methodology": "quantile",
            "quantile": float(quantile),
        }
    elif methodology == "k_sigma":
        value = threshold_mean_k_sigma(errors, k_sigma)
        meta = {
            "methodology": "k_sigma",
            "k": float(k_sigma),
            "mean": float(np.mean(np.asarray(errors).ravel())),
            "std": float(np.std(np.asarray(errors).ravel(), ddof=0)),
        }
    elif methodology == "pot_evt":
        record = threshold_pot_evt(
            errors,
            tail_quantile=pot_tail_quantile,
            target_fap=pot_target_fap,
        )
        value = record["threshold"]
        meta = {"methodology": "pot_evt", **record}
    else:
        raise ValueError(
            f"compute_threshold: unknown methodology {methodology!r}; "
            f"expected one of 'quantile', 'k_sigma', 'pot_evt'."
        )
    return float(value), meta
