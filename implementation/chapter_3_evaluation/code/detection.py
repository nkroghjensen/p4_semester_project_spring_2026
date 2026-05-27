"""
Sustained-exceedance detection on per-file reconstruction errors.

Functions take a per-file error trajectory (982 files in the canonical
IMS Test 2 run) and a scalar threshold. No model, I/O, or RNG dependency.

False alarms: each maximal contiguous run of length >= N in the healthy
region counts once. A run from file i to j contributes one false alarm when
j - i + 1 >= N.

Detection index: first file of the first qualifying run in the full range
(onset of sustained exceedance, not the Nth file within the run).
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Which per-file values exceed the threshold?

def exceedance_mask(
    per_file_errors: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Boolean mask where per-file error strictly exceeds threshold."""
    arr = np.asarray(per_file_errors).ravel()
    return arr > threshold


# Contiguous runs above threshold

def maximal_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal contiguous True runs as (start, end) inclusive pairs.

    Pad-diff implementation; empty input returns []."""
    m = np.asarray(mask, dtype=bool).ravel()
    if m.size == 0:
        return []
    # Pad with False so diff picks up run start/end cleanly
    padded = np.concatenate([[False], m, [False]]).astype(np.int8)
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]   # indices in m where a run starts
    ends_excl = np.where(diffs == -1)[0]  # indices in m one past run end
    assert len(starts) == len(ends_excl)
    return [(int(s), int(e - 1)) for s, e in zip(starts, ends_excl)]


# Counting false alarms in the healthy region

def count_false_detection_runs(
    per_file_errors: np.ndarray,
    threshold: float,
    n: int,
    healthy_end_inclusive: int,
) -> int:
    """Count distinct runs of length >= N in files [0, healthy_end_inclusive]
    whose values exceed threshold.

    Runs crossing the healthy boundary use clipped length. Raises ValueError
    if n < 1 or healthy_end_inclusive < 0. healthy_end_inclusive is typically
    531 (transition at file 532)."""
    if n < 1:
        raise ValueError(f"count_false_detection_runs: n must be >= 1; got {n}")
    arr = np.asarray(per_file_errors).ravel()
    if healthy_end_inclusive < 0:
        raise ValueError(
            f"count_false_detection_runs: healthy_end_inclusive must "
            f"be >= 0; got {healthy_end_inclusive}"
        )
    if healthy_end_inclusive >= arr.size:
        # Don't blow up if healthy_end is past the end of the array
        healthy_end_inclusive = arr.size - 1
    clipped = arr[: healthy_end_inclusive + 1]
    mask = exceedance_mask(clipped, threshold)
    runs = maximal_runs(mask)
    return int(sum(1 for s, e in runs if (e - s + 1) >= n))


# Where does detection fire?

def first_sustained_exceedance(
    per_file_errors: np.ndarray,
    threshold: float,
    n: int,
) -> int | None:
    """First file index of the first run of length >= N above threshold, or None.

    Index is the run start, not the Nth exceedance. Raises ValueError if n < 1."""
    if n < 1:
        raise ValueError(
            f"first_sustained_exceedance: n must be >= 1; got {n}"
        )
    arr = np.asarray(per_file_errors).ravel()
    mask = exceedance_mask(arr, threshold)
    for start, end in maximal_runs(mask):
        if (end - start + 1) >= n:
            return int(start)
    return None


# Sensitivity grid over threshold specs × N values

# Each threshold spec needs:
#   label             — row name in the table, e.g. "P99 (per_file)"
#   calibration_unit  — "per_window" or "per_file"
#   spec_type         — "quantile" or "k_sigma"
#   spec_param        — q or k depending on spec_type
#   threshold_value   — precomputed scalar threshold

def sensitivity_table(
    per_file_errors: np.ndarray,
    *,
    threshold_specs: list[dict[str, Any]],
    n_values: list[int] | tuple[int, ...] | np.ndarray,
    healthy_end_inclusive: int,
    transition_file: int,
    target_half_window: int,
) -> list[dict[str, Any]]:
    """Cross-product table over threshold specs and N values.

    Each row has label, calibration_unit (per_window or per_file),
    spec_type, spec_param, threshold_value, n, n_false_detections_healthy,
    first_detection_idx, deviation_from_target, detection_within_target_window.
    Spec-major, N-minor order; supports mixed quantile and k_sigma units."""
    n_arr = np.asarray(list(n_values), dtype=int)
    if (n_arr < 1).any():
        raise ValueError("sensitivity_table: every entry of n_values must be >= 1")
    _validate_threshold_specs(threshold_specs)
    target_min = transition_file - target_half_window
    target_max = transition_file + target_half_window
    rows: list[dict[str, Any]] = []
    for spec in threshold_specs:
        t_value = float(spec["threshold_value"])
        for n in n_arr:
            n_false = count_false_detection_runs(
                per_file_errors,
                t_value,
                int(n),
                healthy_end_inclusive=healthy_end_inclusive,
            )
            detection_idx = first_sustained_exceedance(
                per_file_errors, t_value, int(n)
            )
            if detection_idx is None:
                deviation: int | None = None
                in_window = False
            else:
                deviation = int(detection_idx) - int(transition_file)
                in_window = (
                    target_min <= int(detection_idx) <= target_max
                )
            rows.append({
                "label": str(spec["label"]),
                "calibration_unit": str(spec["calibration_unit"]),
                "spec_type": str(spec["spec_type"]),
                "spec_param": float(spec["spec_param"]),
                "threshold_value": t_value,
                "n": int(n),
                "n_false_detections_healthy": int(n_false),
                "first_detection_idx": (
                    int(detection_idx) if detection_idx is not None else None
                ),
                "deviation_from_target": deviation,
                "detection_within_target_window": bool(in_window),
            })
    return rows


def _validate_threshold_specs(specs: list[dict[str, Any]]) -> None:
    """Schema check on threshold_specs; catches typos at table-build time."""
    if not specs:
        raise ValueError("sensitivity_table: threshold_specs must be non-empty")
    required = ("label", "calibration_unit", "spec_type", "spec_param", "threshold_value")
    seen_labels: set[str] = set()
    for i, s in enumerate(specs):
        missing = [k for k in required if k not in s]
        if missing:
            raise ValueError(
                f"sensitivity_table: threshold_specs[{i}] missing keys "
                f"{missing}; got keys {sorted(s)}"
            )
        if s["calibration_unit"] not in ("per_window", "per_file"):
            raise ValueError(
                f"sensitivity_table: threshold_specs[{i}].calibration_unit "
                f"must be 'per_window' or 'per_file'; got "
                f"{s['calibration_unit']!r}"
            )
        if s["spec_type"] not in ("quantile", "k_sigma", "pot_evt"):
            raise ValueError(
                f"sensitivity_table: threshold_specs[{i}].spec_type must "
                f"be 'quantile', 'k_sigma' or 'pot_evt'; got "
                f"{s['spec_type']!r}"
            )
        label = str(s["label"])
        if label in seen_labels:
            raise ValueError(
                f"sensitivity_table: duplicate threshold_specs label "
                f"{label!r}; labels must be unique so select_canonical_n "
                f"can identify the canonical row unambiguously."
            )
        seen_labels.add(label)


def select_canonical_n(
    table: list[dict[str, Any]],
    *,
    canonical_label: str,
    n_max: int,
) -> tuple[int | None, str]:
    """Smallest N at canonical_label with zero false alarms in the healthy region.

    Returns (chosen_n, status): zero_false_alarms, or no_zero_fa_use_largest_n
    with n_max as fallback. False-alarm criterion only; target-window fit is
    checked separately by the verifier."""
    candidates = sorted(
        (row for row in table if row["label"] == canonical_label),
        key=lambda r: r["n"],
    )
    if not candidates:
        raise ValueError(
            f"select_canonical_n: no rows in sensitivity table match "
            f"canonical_label={canonical_label!r}. Available labels: "
            f"{sorted({row['label'] for row in table})}"
        )
    zero_fa = [
        r["n"]
        for r in candidates
        if r["n_false_detections_healthy"] == 0
    ]
    if zero_fa:
        return int(min(zero_fa)), "zero_false_alarms"
    return int(n_max), "no_zero_fa_use_largest_n"
