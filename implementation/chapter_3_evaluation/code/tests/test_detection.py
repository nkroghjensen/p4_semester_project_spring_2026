"""Tests for sustained-exceedance detection and sensitivity table helpers."""

from __future__ import annotations

import numpy as np
import pytest

from detection import (
    count_false_detection_runs,
    exceedance_mask,
    first_sustained_exceedance,
    maximal_runs,
    select_canonical_n,
    sensitivity_table,
)


# exceedance_mask()

def test_exceedance_mask_strict() -> None:
    x = np.array([0.5, 1.0, 1.5, 2.0, 0.0])
    out = exceedance_mask(x, threshold=1.0)
    np.testing.assert_array_equal(out, [False, False, True, True, False])


def test_exceedance_mask_empty() -> None:
    out = exceedance_mask(np.array([]), threshold=1.0)
    assert out.shape == (0,)
    assert out.dtype == bool


# maximal_runs()

def test_maximal_runs_all_false() -> None:
    assert maximal_runs(np.array([False, False, False])) == []


def test_maximal_runs_all_true() -> None:
    assert maximal_runs(np.array([True, True, True, True])) == [(0, 3)]


def test_maximal_runs_run_at_start() -> None:
    mask = np.array([True, True, False, False, False])
    assert maximal_runs(mask) == [(0, 1)]


def test_maximal_runs_run_at_end() -> None:
    mask = np.array([False, False, True, True, True])
    assert maximal_runs(mask) == [(2, 4)]


def test_maximal_runs_multiple_runs() -> None:
    mask = np.array([True, False, True, True, False, True])
    assert maximal_runs(mask) == [(0, 0), (2, 3), (5, 5)]


def test_maximal_runs_single_true_in_middle() -> None:
    mask = np.array([False, False, True, False, False])
    assert maximal_runs(mask) == [(2, 2)]


def test_maximal_runs_empty_input() -> None:
    assert maximal_runs(np.array([])) == []


# count_false_detection_runs()

def test_count_false_detections_simple_single_run() -> None:
    """Single length-5 run in healthy region counts as one false alarm at N=3."""
    # files 0..9: errors well below 1, then a 5-long spike at 3..7,
    # then back below. healthy_end = 8.
    err = np.array([
        0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5
    ])
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=3, healthy_end_inclusive=8
        )
        == 1
    )


def test_count_false_detections_multiple_runs() -> None:
    # Two separate runs of length 3, both inside healthy region.
    err = np.array([
        2.0, 2.0, 2.0, 0.5, 0.5, 2.0, 2.0, 2.0, 0.5
    ])
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=3, healthy_end_inclusive=8
        )
        == 2
    )


def test_count_false_detections_run_too_short() -> None:
    err = np.array([
        2.0, 2.0, 0.5, 0.5, 2.0, 2.0, 0.5
    ])
    # Two runs of length 2; N=3 -> zero false detections.
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=3, healthy_end_inclusive=6
        )
        == 0
    )


def test_count_false_detections_no_exceedance() -> None:
    err = np.array([0.5, 0.6, 0.7, 0.8])
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=1, healthy_end_inclusive=3
        )
        == 0
    )


def test_count_false_detections_run_spans_healthy_boundary_clipped() -> None:
    """Boundary-spanning run uses clipped length for false-alarm count."""
    err = np.array([0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 2.0, 0.5])
    # healthy_end = 3, so the clipped run is [2,3] of length 2.
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=3, healthy_end_inclusive=3
        )
        == 0
    )
    # Bump to healthy_end = 4: clipped run is [2,3,4] of length 3.
    assert (
        count_false_detection_runs(
            err, threshold=1.0, n=3, healthy_end_inclusive=4
        )
        == 1
    )


def test_count_false_detections_invalid_n_raises() -> None:
    err = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        count_false_detection_runs(
            err, threshold=1.0, n=0, healthy_end_inclusive=1
        )


# first_sustained_exceedance()

def test_first_sustained_returns_start_of_run() -> None:
    # First qualifying run of length >= 3 starts at index 4.
    err = np.array([2.0, 2.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 0.5])
    assert first_sustained_exceedance(err, 1.0, n=3) == 4


def test_first_sustained_n_equal_one_first_above() -> None:
    err = np.array([0.5, 0.5, 1.5, 0.5, 1.5, 1.5])
    assert first_sustained_exceedance(err, 1.0, n=1) == 2


def test_first_sustained_no_qualifying_returns_none() -> None:
    err = np.array([2.0, 2.0, 0.5, 2.0, 0.5])
    assert first_sustained_exceedance(err, 1.0, n=3) is None


def test_first_sustained_full_array_qualifies() -> None:
    err = np.array([2.0, 2.0, 2.0, 2.0])
    assert first_sustained_exceedance(err, 1.0, n=4) == 0


def test_first_sustained_returns_first_when_multiple_qualify() -> None:
    err = np.array([0.5, 2.0, 2.0, 2.0, 0.5, 2.0, 2.0, 2.0])
    assert first_sustained_exceedance(err, 1.0, n=3) == 1


def test_first_sustained_invalid_n_raises() -> None:
    err = np.array([1.0])
    with pytest.raises(ValueError):
        first_sustained_exceedance(err, 1.0, n=0)


# sensitivity_table()

def _spec(
    label: str,
    *,
    unit: str = "per_window",
    spec_type: str = "quantile",
    spec_param: float = 0.99,
    threshold_value: float = 1.0,
) -> dict:
    """Build one threshold_spec dict for tests."""
    return {
        "label": label,
        "calibration_unit": unit,
        "spec_type": spec_type,
        "spec_param": spec_param,
        "threshold_value": threshold_value,
    }


def test_sensitivity_table_shape() -> None:
    rng = np.random.default_rng(0)
    err = rng.uniform(0.0, 1.0, size=982)
    # Cross-product of 6 quantile specs (3 quantiles * 2 calibration
    # units) plus 4 k-sigma specs (2 k values * 2 calibration units) =
    # 10 specs * 20 N values = 200 rows, matching the production grid.
    specs = []
    for unit in ("per_window", "per_file"):
        for q, thr in [(0.99, 0.99), (0.995, 0.995), (0.999, 0.999)]:
            specs.append(_spec(
                f"P{q*100:g} ({unit})",
                unit=unit, spec_type="quantile",
                spec_param=q, threshold_value=thr,
            ))
        for k, thr in [(3.0, 0.95), (4.0, 0.97)]:
            specs.append(_spec(
                f"mean+{k:g}sigma ({unit})",
                unit=unit, spec_type="k_sigma",
                spec_param=k, threshold_value=thr,
            ))
    table = sensitivity_table(
        err,
        threshold_specs=specs,
        n_values=list(range(1, 21)),
        healthy_end_inclusive=531,
        transition_file=532,
        target_half_window=30,
    )
    assert len(table) == 10 * 20


def test_sensitivity_table_row_structure() -> None:
    err = np.array([2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
    table = sensitivity_table(
        err,
        threshold_specs=[_spec("P99 (per_window)", threshold_value=1.0)],
        n_values=[2],
        healthy_end_inclusive=2,
        transition_file=3,
        target_half_window=1,
    )
    assert len(table) == 1
    row = table[0]
    for key in (
        "label",
        "calibration_unit",
        "spec_type",
        "spec_param",
        "threshold_value",
        "n",
        "n_false_detections_healthy",
        "first_detection_idx",
        "deviation_from_target",
        "detection_within_target_window",
    ):
        assert key in row
    assert row["label"] == "P99 (per_window)"
    assert row["calibration_unit"] == "per_window"
    assert row["spec_type"] == "quantile"


def test_sensitivity_table_in_target_window() -> None:
    err = np.zeros(982)
    err[532:540] = 2.0
    table = sensitivity_table(
        err,
        threshold_specs=[_spec("P99 (per_window)", threshold_value=1.0)],
        n_values=[3],
        healthy_end_inclusive=531,
        transition_file=532,
        target_half_window=30,
    )
    assert len(table) == 1
    row = table[0]
    assert row["first_detection_idx"] == 532
    assert row["deviation_from_target"] == 0
    assert row["detection_within_target_window"] is True
    assert row["n_false_detections_healthy"] == 0


def test_sensitivity_table_detection_outside_window() -> None:
    err = np.zeros(982)
    err[700:705] = 2.0
    table = sensitivity_table(
        err,
        threshold_specs=[_spec("P99 (per_window)", threshold_value=1.0)],
        n_values=[3],
        healthy_end_inclusive=531,
        transition_file=532,
        target_half_window=30,
    )
    row = table[0]
    assert row["first_detection_idx"] == 700
    assert row["deviation_from_target"] == 168
    assert row["detection_within_target_window"] is False


def test_sensitivity_table_iteration_order_is_spec_major_n_minor() -> None:
    """Table iteration order is spec-major, N-minor."""
    err = np.zeros(10)
    specs = [
        _spec("A", threshold_value=1.0),
        _spec("B", threshold_value=2.0),
    ]
    table = sensitivity_table(
        err,
        threshold_specs=specs,
        n_values=[1, 2, 3],
        healthy_end_inclusive=9,
        transition_file=5,
        target_half_window=1,
    )
    assert [(r["label"], r["n"]) for r in table] == [
        ("A", 1), ("A", 2), ("A", 3),
        ("B", 1), ("B", 2), ("B", 3),
    ]


def test_sensitivity_table_empty_specs_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        sensitivity_table(
            np.zeros(10),
            threshold_specs=[],
            n_values=[1],
            healthy_end_inclusive=9,
            transition_file=5,
            target_half_window=1,
        )


def test_sensitivity_table_missing_spec_key_raises() -> None:
    bad = [{"label": "x"}]  # missing other required keys
    with pytest.raises(ValueError, match="missing keys"):
        sensitivity_table(
            np.zeros(10),
            threshold_specs=bad,
            n_values=[1],
            healthy_end_inclusive=9,
            transition_file=5,
            target_half_window=1,
        )


def test_sensitivity_table_duplicate_labels_raise() -> None:
    specs = [
        _spec("dup", threshold_value=1.0),
        _spec("dup", threshold_value=2.0),
    ]
    with pytest.raises(ValueError, match="duplicate threshold_specs label"):
        sensitivity_table(
            np.zeros(10),
            threshold_specs=specs,
            n_values=[1],
            healthy_end_inclusive=9,
            transition_file=5,
            target_half_window=1,
        )


def test_sensitivity_table_invalid_calibration_unit_raises() -> None:
    bad = [_spec("x", unit="per_batch")]
    with pytest.raises(ValueError, match="calibration_unit"):
        sensitivity_table(
            np.zeros(10),
            threshold_specs=bad,
            n_values=[1],
            healthy_end_inclusive=9,
            transition_file=5,
            target_half_window=1,
        )


# select_canonical_n()

def _row(label: str, n: int, n_false: int) -> dict:
    return {
        "label": label,
        "n": n,
        "n_false_detections_healthy": n_false,
    }


def test_select_canonical_n_picks_smallest_zero_fa() -> None:
    table = [
        _row("P99 (per_file)", 1, 5),
        _row("P99 (per_file)", 2, 2),
        _row("P99 (per_file)", 3, 0),
        _row("P99 (per_file)", 4, 0),
        _row("P99.5 (per_file)", 1, 0),
    ]
    n, status = select_canonical_n(
        table, canonical_label="P99 (per_file)", n_max=20
    )
    assert n == 3
    assert status == "zero_false_alarms"


def test_select_canonical_n_falls_back_when_no_zero_fa() -> None:
    table = [
        _row("mean+4sigma (per_file)", 1, 5),
        _row("mean+4sigma (per_file)", 2, 3),
        _row("mean+4sigma (per_file)", 3, 1),
    ]
    n, status = select_canonical_n(
        table, canonical_label="mean+4sigma (per_file)", n_max=20
    )
    assert n == 20
    assert status == "no_zero_fa_use_largest_n"


def test_select_canonical_n_unknown_label_raises() -> None:
    table = [_row("A", 1, 0)]
    with pytest.raises(ValueError, match="canonical_label"):
        select_canonical_n(table, canonical_label="B", n_max=20)


def test_select_canonical_n_picks_smallest_zero_fa_k_sigma_canonical() -> None:
    """select_canonical_n picks smallest N with zero false alarms for k_sigma label."""
    table = [
        _row("P99 (per_window)", 1, 0),
        _row("P99 (per_window)", 2, 0),
        _row("mean+4sigma (per_file)", 1, 0),
        _row("mean+4sigma (per_file)", 2, 0),
        _row("mean+4sigma (per_file)", 3, 0),
    ]
    n, status = select_canonical_n(
        table, canonical_label="mean+4sigma (per_file)", n_max=20
    )
    assert n == 1
    assert status == "zero_false_alarms"
