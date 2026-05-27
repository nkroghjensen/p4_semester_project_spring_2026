"""Tests for pipeline hash cross-reference: hard error on mismatch, warn on override."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from config import (
    check_pipeline_hash_match,
    read_model_config_record,
    read_pipeline_config_hash,
)


# Helpers

def _write_model_run(model_run_dir: Path, pipeline_hash: str) -> None:
    """Minimal model_config.json with pipeline_config_hash for tests."""
    model_run_dir.mkdir(parents=True, exist_ok=True)
    (model_run_dir / "model_config.json").write_text(
        json.dumps(
            {
                "config": {"input_dim": 154},
                "config_hash": "modelhash",
                "pipeline_config_hash": pipeline_hash,
                "pipeline_run_dir": "/whatever",
                "wandb_project": "ims-bearings-autoencoder",
                "wandb_run_id": "modelhash",
            },
            sort_keys=True,
            indent=2,
        )
    )


def _write_pipeline_run(pipeline_run_dir: Path, pipeline_hash: str) -> None:
    """Minimal chapter 1 config.json with config_hash for tests."""
    pipeline_run_dir.mkdir(parents=True, exist_ok=True)
    (pipeline_run_dir / "config.json").write_text(
        json.dumps(
            {
                "config": {"bearing_col": 0},
                "config_hash": pipeline_hash,
            },
            sort_keys=True,
            indent=2,
        )
    )


# Default: hash mismatch is a hard error

def test_match_returns_pair(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "7aba513c")
    _write_pipeline_run(pdir, "7aba513c")
    model_hash, pipeline_hash = check_pipeline_hash_match(
        model_run_dir=mdir,
        pipeline_run_dir=pdir,
        allow_override=False,
    )
    assert model_hash == "7aba513c"
    assert pipeline_hash == "7aba513c"


def test_mismatch_raises_by_default(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "7aba513c")
    _write_pipeline_run(pdir, "aaaaaaaa")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )


def test_mismatch_error_message_mentions_both_hashes(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "MMMMMMMM")
    _write_pipeline_run(pdir, "PPPPPPPP")
    with pytest.raises(RuntimeError) as exc:
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )
    msg = str(exc.value)
    assert "MMMMMMMM" in msg
    assert "PPPPPPPP" in msg


def test_mismatch_with_override_warns_and_returns(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "MMMMMMMM")
    _write_pipeline_run(pdir, "PPPPPPPP")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model_hash, pipeline_hash = check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=True,
        )
    assert model_hash == "MMMMMMMM"
    assert pipeline_hash == "PPPPPPPP"
    assert any("mismatch overridden" in str(w.message) for w in caught)


def test_missing_model_config_raises_filenotfound(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    mdir.mkdir()
    _write_pipeline_run(pdir, "7aba513c")
    with pytest.raises(FileNotFoundError, match="model_config.json"):
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )


def test_missing_pipeline_config_raises_filenotfound(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "7aba513c")
    pdir.mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )


def test_model_config_without_pipeline_hash_raises(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    mdir.mkdir()
    (mdir / "model_config.json").write_text(json.dumps({"config_hash": "x"}))
    _write_pipeline_run(pdir, "7aba513c")
    with pytest.raises(RuntimeError, match="pipeline_config_hash"):
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )


def test_pipeline_config_without_config_hash_raises(tmp_path: Path) -> None:
    mdir = tmp_path / "model_run"
    pdir = tmp_path / "pipeline_run"
    _write_model_run(mdir, "7aba513c")
    pdir.mkdir()
    (pdir / "config.json").write_text(json.dumps({"config": {}}))
    with pytest.raises(RuntimeError, match="config_hash"):
        check_pipeline_hash_match(
            model_run_dir=mdir,
            pipeline_run_dir=pdir,
            allow_override=False,
        )


# read_pipeline_config_hash() and read_model_config_record()

def test_read_pipeline_config_hash_round_trip(tmp_path: Path) -> None:
    _write_pipeline_run(tmp_path, "7aba513c")
    assert read_pipeline_config_hash(tmp_path) == "7aba513c"


def test_read_model_config_record_returns_dict(tmp_path: Path) -> None:
    _write_model_run(tmp_path, "7aba513c")
    record = read_model_config_record(tmp_path)
    assert isinstance(record, dict)
    assert record["pipeline_config_hash"] == "7aba513c"
