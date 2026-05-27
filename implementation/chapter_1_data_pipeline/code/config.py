"""
Frozen ``PipelineConfig`` for the IMS Test 2 pipeline.

Same params → same outputs. Hashed fields (everything except ``test_dir`` and
``output_root``) determine the short hash in the run folder name. Config is
also written to JSON on each run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Paths anchored here, not to cwd
_CODE_DIR = Path(__file__).resolve().parent
_CHAPTER_DIR = _CODE_DIR.parent
_IMS_ROOT = _CHAPTER_DIR.parent.parent

DEFAULT_TEST_DIR = _IMS_ROOT / "2nd_test"
DEFAULT_OUTPUT_ROOT = _CHAPTER_DIR / "output"

# Files to skip (stopped-machine recordings from EDA Ch. 1)
# Spec says "three" but only two are in Test 2 — see logbook.
DEFAULT_EXCLUDED_FILES: tuple[str, ...] = (
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
)


@dataclass(frozen=True)
class PipelineConfig:
    """One pipeline run's settings.

    ``test_dir`` / ``output_root`` are not hashed. Everything else — window
    size, overlap, fs, file ranges, seed, etc. — is.
    """

    # Not part of the config hash
    test_dir: Path = DEFAULT_TEST_DIR
    output_root: Path = DEFAULT_OUTPUT_ROOT

    # Hashed pipeline params
    bearing_col: int = 0
    window_size: int = 1024
    overlap: float = 0.5
    fs: int = 20000
    freq_max_hz: float = 3000.0
    epsilon: float = 1e-12

    # Hashed dataset/selection params
    excluded_files: tuple[str, ...] = DEFAULT_EXCLUDED_FILES
    expected_file_count: int = 982
    healthy_start: int = 0
    healthy_end: int = 531        # inclusive
    eval_start: int = 0
    eval_end: int = 981           # inclusive
    val_fraction: float = 0.15
    seed: int = 42

    # Explicit field list for hashing — update deliberately if you add a field
    _HASH_FIELDS: tuple[str, ...] = field(
        default=(
            "bearing_col",
            "window_size",
            "overlap",
            "fs",
            "freq_max_hz",
            "epsilon",
            "excluded_files",
            "expected_file_count",
            "healthy_start",
            "healthy_end",
            "eval_start",
            "eval_end",
            "val_fraction",
            "seed",
        ),
        repr=False,
        compare=False,
    )

    # Validation
    def __post_init__(self) -> None:
        if not (0.0 <= self.overlap < 1.0):
            raise ValueError(
                f"overlap must lie in [0, 1); got {self.overlap}"
            )
        if not (0.0 < self.val_fraction < 1.0):
            raise ValueError(
                f"val_fraction must lie in (0, 1); got {self.val_fraction}"
            )
        if self.window_size <= 0 or self.fs <= 0:
            raise ValueError("window_size and fs must be positive")
        if self.healthy_end < self.healthy_start:
            raise ValueError(
                f"healthy_end ({self.healthy_end}) < healthy_start "
                f"({self.healthy_start})"
            )
        if self.eval_end < self.eval_start:
            raise ValueError(
                f"eval_end ({self.eval_end}) < eval_start ({self.eval_start})"
            )

    # Derived properties
    @property
    def stride(self) -> int:
        """Hop between windows in samples."""
        return int(self.window_size * (1.0 - self.overlap))

    @property
    def n_healthy_files(self) -> int:
        return self.healthy_end - self.healthy_start + 1

    @property
    def n_eval_files(self) -> int:
        return self.eval_end - self.eval_start + 1

    @property
    def delta_f(self) -> float:
        """FFT bin width in Hz."""
        return self.fs / self.window_size

    # Serialisation
    def to_dict(self, include_paths: bool = True) -> dict[str, Any]:
        """Dict ready for JSON. Paths as strings; skip ``_HASH_FIELDS``."""
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name.startswith("_"):
                continue
            if not include_paths and f.name in ("test_dir", "output_root"):
                continue
            value = getattr(self, f.name)
            if isinstance(value, Path):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            out[f.name] = value
        return out

    def to_json(self, include_paths: bool = True) -> str:
        """Sorted-key JSON string."""
        return json.dumps(
            self.to_dict(include_paths=include_paths),
            sort_keys=True,
            indent=2,
        )

    def config_hash(self) -> str:
        """First 8 hex chars of SHA-256 over hashable config (no paths)."""
        payload = json.dumps(
            self.to_dict(include_paths=False),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:8]

    def run_dir_name(self, timestamp: datetime | None = None) -> str:
        """``run_{date}_{time}_{hash}`` — pass ``timestamp`` to fix the name in tests."""
        ts = timestamp if timestamp is not None else datetime.now()
        return (
            f"run_{ts.strftime('%Y-%m-%d')}_"
            f"{ts.strftime('%H%M%S')}_{self.config_hash()}"
        )


def make_default_config(**overrides: Any) -> PipelineConfig:
    """Default config with optional field overrides."""
    return PipelineConfig(**overrides)
