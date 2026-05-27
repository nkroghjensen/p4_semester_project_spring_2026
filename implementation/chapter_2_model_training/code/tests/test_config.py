"""Tests for the ModelConfig dataclass and the pipeline-run-dir resolver."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from config import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_WANDB_PROJECT,
    ModelConfig,
    make_default_config,
    read_pipeline_config_hash,
    resolve_pipeline_run_dir,
)


# Serialisation round-trip

def test_to_dict_round_trips_through_json() -> None:
    c = make_default_config(pipeline_config_hash="deadbeef")
    blob = c.to_json()
    record = json.loads(blob)
    rebuilt = ModelConfig(
        pipeline_run_dir=Path(record["pipeline_run_dir"]),
        output_root=Path(record["output_root"]),
        input_dim=record["input_dim"],
        encoder_widths=tuple(record["encoder_widths"]),
        decoder_widths=tuple(record["decoder_widths"]),
        leaky_slope=record["leaky_slope"],
        dropout=record["dropout"],
        lr=record["lr"],
        betas=tuple(record["betas"]),
        eps=record["eps"],
        weight_decay=record["weight_decay"],
        batch_size=record["batch_size"],
        max_epochs=record["max_epochs"],
        early_stopping_patience=record["early_stopping_patience"],
        early_stopping_min_delta=record["early_stopping_min_delta"],
        early_stopping_monitor=record["early_stopping_monitor"],
        num_workers=record["num_workers"],
        seed=record["seed"],
        device=record["device"],
        pipeline_config_hash=record["pipeline_config_hash"],
        wandb_project=record["wandb_project"],
    )
    assert rebuilt.config_hash() == c.config_hash()


def test_to_dict_excludes_paths_and_wandb_when_requested() -> None:
    c = make_default_config()
    d_with = c.to_dict(include_paths=True)
    d_without = c.to_dict(include_paths=False)
    assert "pipeline_run_dir" in d_with
    assert "output_root" in d_with
    assert "wandb_project" in d_with
    assert "pipeline_run_dir" not in d_without
    assert "output_root" not in d_without
    assert "wandb_project" not in d_without


# Hash stability / sensitivity

def test_config_hash_is_stable_under_path_changes() -> None:
    """Hash covers what is computed, not where data lives or metrics stream."""
    a = make_default_config()
    b = make_default_config(
        pipeline_run_dir=Path("/some/other/place"),
        output_root=Path("/yet/another/place"),
        wandb_project="some-other-project",
    )
    assert a.config_hash() == b.config_hash()


def test_config_hash_is_stable_across_repeated_calls() -> None:
    c = make_default_config()
    assert c.config_hash() == c.config_hash()


def test_config_hash_is_eight_hex_chars() -> None:
    h = make_default_config().config_hash()
    assert len(h) == 8
    assert all(ch in "0123456789abcdef" for ch in h)


@pytest.mark.parametrize(
    "overrides,changed_label",
    [
        ({"seed": 99}, "seed"),
        ({"dropout": 0.2}, "dropout"),
        ({"lr": 5e-4}, "lr"),
        ({"weight_decay": 0.0}, "weight_decay"),
        ({"batch_size": 64}, "batch_size"),
        ({"max_epochs": 100}, "max_epochs"),
        ({"early_stopping_patience": 10}, "early_stopping_patience"),
        ({"early_stopping_min_delta": 1e-6}, "early_stopping_min_delta"),
        ({"early_stopping_monitor": "train"}, "early_stopping_monitor"),
        ({"num_workers": 2}, "num_workers"),
        ({"leaky_slope": 0.05}, "leaky_slope"),
        # ``input_dim`` and ``decoder_widths[-1]`` are coupled by the
        # constructor's invariant, so they must be changed together. Two
        # cases below exercise each end of the coupling.
        ({"input_dim": 100, "decoder_widths": (32, 64, 100)}, "input_dim"),
        ({"encoder_widths": (32, 16, 8)}, "encoder_widths"),
        ({"input_dim": 100, "decoder_widths": (16, 32, 100)}, "decoder_widths"),
        ({"eps": 1e-7}, "eps"),
        ({"betas": (0.95, 0.999)}, "betas"),
        ({"device": "cuda"}, "device"),
        ({"pipeline_config_hash": "different"}, "pipeline_config_hash"),
    ],
)
def test_config_hash_changes_when_a_hashed_field_changes(
    overrides: dict, changed_label: str
) -> None:
    """Every ``_HASH_FIELDS`` entry must change the hash when varied.

    ``input_dim`` and ``decoder_widths`` are tested together because the
    constructor requires ``decoder_widths[-1] == input_dim``.
    """
    a = make_default_config()
    b = make_default_config(**overrides)
    assert a.config_hash() != b.config_hash(), (
        f"Changing fields {sorted(overrides)} did not change the config hash "
        f"(label: {changed_label})."
    )


def test_pipeline_config_hash_cross_reference_is_honoured() -> None:
    """Different ``pipeline_config_hash`` values yield different model-run hashes."""
    a = make_default_config(pipeline_config_hash="aaaaaaaa")
    b = make_default_config(pipeline_config_hash="bbbbbbbb")
    assert a.config_hash() != b.config_hash()


# Validation errors on bad input

@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"leaky_slope": -0.01}, "leaky_slope"),
        ({"lr": 0.0}, "lr"),
        ({"lr": -1e-3}, "lr"),
        ({"weight_decay": -0.01}, "weight_decay"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"early_stopping_patience": 0}, "early_stopping_patience"),
        ({"early_stopping_min_delta": -1e-6}, "early_stopping_min_delta"),
        ({"early_stopping_monitor": "wat"}, "early_stopping_monitor"),
        ({"num_workers": -1}, "num_workers"),
        ({"device": "tpu"}, "device"),
        ({"decoder_widths": (32, 64, 153)}, "input_dim"),
    ],
)
def test_constructor_rejects_invalid_values(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ModelConfig(**kwargs)


# run_dir_name()

def test_run_dir_name_format() -> None:
    c = make_default_config()
    ts = datetime(2026, 5, 14, 12, 34, 56)
    name = c.run_dir_name(ts)
    assert name == f"run_2026-05-14_123456_{c.config_hash()}"


def test_run_dir_name_uses_now_when_no_timestamp() -> None:
    name = make_default_config().run_dir_name()
    assert name.startswith("run_")
    assert name.endswith(make_default_config().config_hash())


# resolve_pipeline_run_dir() — expects exactly one run on disk

def test_resolve_pipeline_run_dir_returns_unique_match(tmp_path: Path) -> None:
    (tmp_path / "run_2026-05-14_120000_abcd1234").mkdir()
    resolved = resolve_pipeline_run_dir(tmp_path)
    assert resolved.name == "run_2026-05-14_120000_abcd1234"


def test_resolve_pipeline_run_dir_raises_on_zero_matches(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="No 'run_\\*'"):
        resolve_pipeline_run_dir(tmp_path)


def test_resolve_pipeline_run_dir_raises_on_multiple_matches(
    tmp_path: Path,
) -> None:
    (tmp_path / "run_2026-05-14_120000_aaaa1111").mkdir()
    (tmp_path / "run_2026-05-14_130000_bbbb2222").mkdir()
    with pytest.raises(RuntimeError, match="Multiple 'run_\\*'"):
        resolve_pipeline_run_dir(tmp_path)


def test_resolve_pipeline_run_dir_ignores_non_run_directories(
    tmp_path: Path,
) -> None:
    (tmp_path / "run_2026-05-14_120000_abcd1234").mkdir()
    (tmp_path / "not_a_run").mkdir()
    (tmp_path / "tmp").mkdir()
    resolved = resolve_pipeline_run_dir(tmp_path)
    assert resolved.name == "run_2026-05-14_120000_abcd1234"


def test_resolve_pipeline_run_dir_raises_on_missing_root(
    tmp_path: Path,
) -> None:
    nonexistent = tmp_path / "no_such_dir"
    with pytest.raises(RuntimeError, match="not found"):
        resolve_pipeline_run_dir(nonexistent)


# read_pipeline_config_hash()

def test_read_pipeline_config_hash(tmp_path: Path) -> None:
    record = {"config_hash": "7aba513c", "shapes": {}}
    (tmp_path / "config.json").write_text(json.dumps(record))
    assert read_pipeline_config_hash(tmp_path) == "7aba513c"


def test_read_pipeline_config_hash_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="config.json"):
        read_pipeline_config_hash(tmp_path)


def test_read_pipeline_config_hash_missing_field_raises(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"shapes": {}}))
    with pytest.raises(RuntimeError, match="config_hash"):
        read_pipeline_config_hash(tmp_path)


# Default constant values

def test_default_wandb_project_constant() -> None:
    assert DEFAULT_WANDB_PROJECT == "ims-bearings-autoencoder"


def test_default_output_root_under_chapter_dir() -> None:
    assert DEFAULT_OUTPUT_ROOT.name == "output"
    assert DEFAULT_OUTPUT_ROOT.parent.name == "chapter_2_model_training"


def test_defaults_match_specification() -> None:
    """Default hashed fields match the expected architecture and training values."""
    c = make_default_config()
    assert c.input_dim == 154
    assert c.encoder_widths == (64, 32, 16)
    assert c.decoder_widths == (32, 64, 154)
    assert c.leaky_slope == 0.01
    assert c.dropout == 0.1
    assert c.lr == 1e-3
    assert c.betas == (0.9, 0.999)
    assert c.eps == 1e-8
    assert c.weight_decay == 1e-5
    assert c.batch_size == 128
    assert c.max_epochs == 200
    assert c.early_stopping_patience == 20
    assert c.early_stopping_min_delta == 1e-5
    assert c.early_stopping_monitor == "val"
    assert c.num_workers == 0
    assert c.seed == 42
    assert c.device == "cpu"
