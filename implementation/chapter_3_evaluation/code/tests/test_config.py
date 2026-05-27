"""Tests for EvalConfig serialisation, hashing, validation, and resolve_model_run_dir."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from config import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_WANDB_PROJECT,
    EvalConfig,
    make_default_config,
    resolve_model_run_dir,
)


# Serialisation round-trip

def test_to_dict_round_trips_through_json() -> None:
    c = make_default_config(
        model_config_hash="cafebabe",
        pipeline_config_hash="deadbeef",
    )
    blob = c.to_json()
    record = json.loads(blob)
    rebuilt = EvalConfig(
        model_run_dir=Path(record["model_run_dir"]),
        output_root=Path(record["output_root"]),
        model_config_hash=record["model_config_hash"],
        pipeline_config_hash=record["pipeline_config_hash"],
        threshold_methodology=record["threshold_methodology"],
        threshold_quantile=record["threshold_quantile"],
        threshold_k_sigma=record["threshold_k_sigma"],
        threshold_pot_tail_quantile=record["threshold_pot_tail_quantile"],
        threshold_pot_target_fap=record["threshold_pot_target_fap"],
        threshold_calibration_unit=record["threshold_calibration_unit"],
        aggregation=record["aggregation"],
        aggregation_quantile=record["aggregation_quantile"],
        sustained_n=record["sustained_n"],
        sensitivity_n_max=record["sensitivity_n_max"],
        sensitivity_quantiles=tuple(record["sensitivity_quantiles"]),
        transition_file=record["transition_file"],
        target_half_window=record["target_half_window"],
        healthy_end_file=record["healthy_end_file"],
        seed=record["seed"],
        device=record["device"],
        allow_hash_mismatch=record["allow_hash_mismatch"],
        wandb_project=record["wandb_project"],
    )
    assert rebuilt.config_hash() == c.config_hash()


def test_to_dict_excludes_paths_wandb_and_override_when_requested() -> None:
    c = make_default_config()
    d_with = c.to_dict(include_paths=True)
    d_without = c.to_dict(include_paths=False)
    assert "model_run_dir" in d_with
    assert "output_root" in d_with
    assert "wandb_project" in d_with
    assert "allow_hash_mismatch" in d_with
    assert "model_run_dir" not in d_without
    assert "output_root" not in d_without
    assert "wandb_project" not in d_without
    assert "allow_hash_mismatch" not in d_without


def test_hash_payload_contains_only_hashable_fields() -> None:
    c = make_default_config()
    payload = c.to_dict(include_paths=False)
    expected_fields = set(c._HASH_FIELDS)
    assert set(payload.keys()) == expected_fields


def test_to_json_is_canonical_sorted_indented() -> None:
    c = make_default_config()
    s = c.to_json()
    obj = json.loads(s)
    keys = list(obj.keys())
    assert keys == sorted(keys)
    assert "\n" in s


def test_to_dict_serialises_tuples_as_lists() -> None:
    c = make_default_config(sensitivity_quantiles=(0.99, 0.995))
    d = c.to_dict(include_paths=True)
    assert isinstance(d["sensitivity_quantiles"], list)
    assert d["sensitivity_quantiles"] == [0.99, 0.995]


def test_to_dict_serialises_paths_as_strings() -> None:
    c = make_default_config(model_run_dir=Path("/tmp/some/path"))
    d = c.to_dict(include_paths=True)
    assert d["model_run_dir"] == "/tmp/some/path"


def test_config_hash_is_hex_8_chars() -> None:
    c = make_default_config()
    h = c.config_hash()
    assert len(h) == 8
    int(h, 16)  # parses as hex


def test_config_hash_deterministic() -> None:
    c1 = make_default_config()
    c2 = make_default_config()
    assert c1.config_hash() == c2.config_hash()


# Hash stability / sensitivity

def test_hash_invariant_to_environment_paths() -> None:
    c1 = make_default_config(model_run_dir=Path("/x/a"))
    c2 = make_default_config(model_run_dir=Path("/y/b"))
    assert c1.config_hash() == c2.config_hash()


def test_hash_invariant_to_output_root() -> None:
    c1 = make_default_config(output_root=Path("/x/a"))
    c2 = make_default_config(output_root=Path("/y/b"))
    assert c1.config_hash() == c2.config_hash()


def test_hash_invariant_to_wandb_project() -> None:
    c1 = make_default_config(wandb_project="proj_a")
    c2 = make_default_config(wandb_project="proj_b")
    assert c1.config_hash() == c2.config_hash()


def test_hash_invariant_to_allow_hash_mismatch() -> None:
    """allow_hash_mismatch does not change config_hash."""
    c1 = make_default_config(allow_hash_mismatch=False)
    c2 = make_default_config(allow_hash_mismatch=True)
    assert c1.config_hash() == c2.config_hash()


def test_hash_sensitive_to_threshold_methodology() -> None:
    c1 = make_default_config(threshold_methodology="quantile")
    c2 = make_default_config(threshold_methodology="k_sigma")
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_threshold_calibration_unit() -> None:
    """per_window and per_file calibration units produce different config hashes."""
    c1 = make_default_config(threshold_calibration_unit="per_window")
    c2 = make_default_config(threshold_calibration_unit="per_file")
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_threshold_quantile() -> None:
    c1 = make_default_config(threshold_quantile=0.99)
    c2 = make_default_config(threshold_quantile=0.995)
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_sustained_n() -> None:
    c1 = make_default_config(sustained_n=3)
    c2 = make_default_config(sustained_n=5)
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_pipeline_config_hash() -> None:
    c1 = make_default_config(pipeline_config_hash="aaaaaaaa")
    c2 = make_default_config(pipeline_config_hash="bbbbbbbb")
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_model_config_hash() -> None:
    c1 = make_default_config(model_config_hash="aaaaaaaa")
    c2 = make_default_config(model_config_hash="bbbbbbbb")
    assert c1.config_hash() != c2.config_hash()


def test_hash_sensitive_to_seed() -> None:
    c1 = make_default_config(seed=1)
    c2 = make_default_config(seed=2)
    assert c1.config_hash() != c2.config_hash()


# Validation errors on bad input

def test_invalid_methodology_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(threshold_methodology="bogus")


def test_invalid_quantile_zero_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(threshold_quantile=0.0)


def test_invalid_quantile_one_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(threshold_quantile=1.0)


def test_non_positive_k_sigma_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(threshold_k_sigma=0.0)


def test_invalid_aggregation_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(aggregation="bogus")


def test_invalid_sustained_n_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(sustained_n=0)


def test_invalid_device_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(device="tpu")


def test_invalid_calibration_unit_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(threshold_calibration_unit="per_batch")


def test_invalid_sensitivity_quantiles_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(sensitivity_quantiles=(0.99, 1.5))


def test_empty_sensitivity_quantiles_raises() -> None:
    with pytest.raises(ValueError):
        make_default_config(sensitivity_quantiles=())


# Frozen dataclass

def test_config_is_frozen() -> None:
    c = make_default_config()
    with pytest.raises(Exception):
        c.sustained_n = 99  # type: ignore[misc]


# run_dir_name()

def test_run_dir_name_format() -> None:
    c = make_default_config()
    ts = datetime(2026, 5, 15, 7, 31, 2)
    name = c.run_dir_name(ts)
    assert name.startswith("run_2026-05-15_073102_")
    assert name.endswith(c.config_hash())


def test_run_dir_name_uses_now_when_none() -> None:
    c = make_default_config()
    name = c.run_dir_name(None)
    assert name.startswith("run_")
    assert name.endswith(c.config_hash())


# resolve_model_run_dir()

def test_resolve_model_run_dir_missing_root_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(RuntimeError, match="not found"):
        resolve_model_run_dir(missing)


def test_resolve_model_run_dir_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="No 'run_\\*'"):
        resolve_model_run_dir(tmp_path)


def test_resolve_model_run_dir_single_returns_path(tmp_path: Path) -> None:
    only = tmp_path / "run_2026-05-15_073102_abcd1234"
    only.mkdir()
    resolved = resolve_model_run_dir(tmp_path)
    assert resolved == only


def test_resolve_model_run_dir_multiple_raises(tmp_path: Path) -> None:
    (tmp_path / "run_2026-05-14_120000_deadbeef").mkdir()
    (tmp_path / "run_2026-05-15_073102_cafebabe").mkdir()
    with pytest.raises(RuntimeError, match="Multiple"):
        resolve_model_run_dir(tmp_path)


def test_resolve_model_run_dir_ignores_non_run_subdirs(tmp_path: Path) -> None:
    (tmp_path / "run_2026-05-15_073102_abcd1234").mkdir()
    (tmp_path / "not_a_run_dir").mkdir()
    (tmp_path / "scratch").mkdir()
    resolved = resolve_model_run_dir(tmp_path)
    assert resolved.name == "run_2026-05-15_073102_abcd1234"


def test_default_constants_present() -> None:
    assert DEFAULT_OUTPUT_ROOT.name == "output"
    assert DEFAULT_WANDB_PROJECT == "ims-bearings-autoencoder"
