"""Stopped-machine file exclusion."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config import DEFAULT_EXCLUDED_FILES, PipelineConfig
from pipeline import list_test2_files


# Helpers

def _make_test_dir(tmp_path: Path, filenames: list[str]) -> Path:
    """Create empty stub files in ``tmp_path``."""
    for name in filenames:
        (tmp_path / name).write_text("")
    return tmp_path


# Sample filenames around the two stopped-machine files
# (lexicographic order = chronological for this naming scheme)
SAMPLE_FILENAMES = [
    "2004.02.12.10.32.39",
    "2004.02.12.10.42.39",
    "2004.02.18.16.32.39",
    "2004.02.19.05.52.39",
    "2004.02.19.06.02.39",
    "2004.02.19.06.12.39",  # excluded
    "2004.02.19.06.22.39",  # excluded
]


# Tests

def test_default_exclusion_list_contains_two_test2_files() -> None:
    """Default exclusion: two Test 2 stopped-machine files (third is Test 3)."""
    assert DEFAULT_EXCLUDED_FILES == (
        "2004.02.19.06.12.39",
        "2004.02.19.06.22.39",
    )


def test_list_test2_files_removes_excluded(tmp_path: Path) -> None:
    test_dir = _make_test_dir(tmp_path, SAMPLE_FILENAMES)
    kept = list_test2_files(
        test_dir,
        excluded_files=DEFAULT_EXCLUDED_FILES,
        expected_count=5,
    )
    assert kept == [
        "2004.02.12.10.32.39",
        "2004.02.12.10.42.39",
        "2004.02.18.16.32.39",
        "2004.02.19.05.52.39",
        "2004.02.19.06.02.39",
    ]
    # Excluded names must not appear in the result.
    for excluded in DEFAULT_EXCLUDED_FILES:
        assert excluded not in kept


def test_list_test2_files_returns_sorted(tmp_path: Path) -> None:
    """Sorted filenames = chronological order."""
    shuffled = list(reversed(SAMPLE_FILENAMES))
    test_dir = _make_test_dir(tmp_path, shuffled)
    kept = list_test2_files(
        test_dir,
        excluded_files=DEFAULT_EXCLUDED_FILES,
        expected_count=5,
    )
    assert kept == sorted(kept)


def test_list_test2_files_raises_when_count_mismatched(tmp_path: Path) -> None:
    """Wrong expected_count raises RuntimeError."""
    test_dir = _make_test_dir(tmp_path, SAMPLE_FILENAMES)
    with pytest.raises(RuntimeError, match="File count after exclusion"):
        list_test2_files(
            test_dir,
            excluded_files=DEFAULT_EXCLUDED_FILES,
            expected_count=99,  # wrong on purpose
        )


def test_list_test2_files_raises_when_dir_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        list_test2_files(
            missing,
            excluded_files=DEFAULT_EXCLUDED_FILES,
            expected_count=982,
        )


def test_list_test2_files_when_no_exclusion_needed(tmp_path: Path) -> None:
    """No exclusions configured → all files kept."""
    no_excluded = [
        "2004.02.12.10.32.39",
        "2004.02.12.10.42.39",
        "2004.02.18.16.32.39",
    ]
    test_dir = _make_test_dir(tmp_path, no_excluded)
    kept = list_test2_files(
        test_dir,
        excluded_files=DEFAULT_EXCLUDED_FILES,
        expected_count=3,
    )
    assert kept == no_excluded


def test_pipeline_config_default_exclusion_matches() -> None:
    """PipelineConfig default matches module DEFAULT_EXCLUDED_FILES."""
    c = PipelineConfig()
    assert c.excluded_files == DEFAULT_EXCLUDED_FILES
