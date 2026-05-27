"""
Model and training configuration for the autoencoder.

Frozen ``ModelConfig`` dataclass: serialised to JSON on disk, with an
8-character SHA-256 hash over canonical JSON (paths and W&B fields excluded)
naming each run directory.

Every field that affects trained weights or training history is hashed.
``pipeline_run_dir``, ``output_root``, and ``wandb_project`` are excluded.
``pipeline_config_hash`` links to the upstream pipeline run and is included
so a different pipeline output yields a different model-run hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

# Paths anchored here, not to cwd
_CODE_DIR = Path(__file__).resolve().parent
_CHAPTER_DIR = _CODE_DIR.parent
_IMS_ROOT = _CHAPTER_DIR.parent.parent
_PIPELINE_OUTPUT_ROOT = (
    _IMS_ROOT / "implementation" / "chapter_1_data_pipeline" / "output"
)

DEFAULT_OUTPUT_ROOT = _CHAPTER_DIR / "output"
DEFAULT_PIPELINE_OUTPUT_ROOT = _PIPELINE_OUTPUT_ROOT

# Default W&B project name
DEFAULT_WANDB_PROJECT: str = "ims-bearings-autoencoder"


def resolve_pipeline_run_dir(
    pipeline_output_root: Path = DEFAULT_PIPELINE_OUTPUT_ROOT,
) -> Path:
    """Return the single ``run_*`` directory under ``pipeline_output_root``.

    If exactly one exists, return it. If none or several exist, raise
    ``RuntimeError`` listing what was found; pass ``--pipeline-run-dir``
    explicitly instead of guessing.
    """
    root = Path(pipeline_output_root)
    if not root.is_dir():
        raise RuntimeError(
            f"Pipeline output root not found: {root}\n"
            f"Run Deliverable 1's verify.py first to produce a pipeline run, "
            f"or pass --pipeline-run-dir explicitly."
        )
    candidates = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        raise RuntimeError(
            f"No 'run_*' subdirectory found under {root}.\n"
            f"Run Deliverable 1's verify.py first, or pass "
            f"--pipeline-run-dir explicitly."
        )
    listing = "\n  ".join(p.name for p in candidates)
    raise RuntimeError(
        f"Multiple 'run_*' subdirectories under {root} "
        f"({len(candidates)} found):\n  {listing}\n"
        f"Refusing to silently pick one. Pass --pipeline-run-dir explicitly "
        f"to choose which Deliverable 1 run this model run consumes."
    )


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for one autoencoder training run.

    Paths (``pipeline_run_dir``, ``output_root``) and ``wandb_project`` sit
    outside the hash. Numerical and topology fields are hashed — any change
    alters the run directory. ``pipeline_config_hash`` is hashed for lineage
    to the upstream pipeline run.
    """

    # Not part of the config hash
    pipeline_run_dir: Path = field(default_factory=Path)
    output_root: Path = DEFAULT_OUTPUT_ROOT

    # Architecture (fixed by Ch. 4 §4.6)
    input_dim: int = 154
    encoder_widths: tuple[int, int, int] = (64, 32, 16)
    decoder_widths: tuple[int, int, int] = (32, 64, 154)
    leaky_slope: float = 0.01
    dropout: float = 0.1

    # Optimiser settings
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-5
    batch_size: int = 128

    # Training loop params
    max_epochs: int = 200
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-5
    early_stopping_monitor: str = "val"  # "val" or "train"
    num_workers: int = 0

    # Seed and device
    seed: int = 42
    device: str = "cpu"

    # Link back to Deliverable 1 pipeline run
    pipeline_config_hash: str = ""

    # W&B (not hashed)
    wandb_project: str = DEFAULT_WANDB_PROJECT

    # Explicit field list for hashing — update deliberately if you add a field
    _HASH_FIELDS: tuple[str, ...] = field(
        default=(
            "input_dim",
            "encoder_widths",
            "decoder_widths",
            "leaky_slope",
            "dropout",
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "batch_size",
            "max_epochs",
            "early_stopping_patience",
            "early_stopping_min_delta",
            "early_stopping_monitor",
            "num_workers",
            "seed",
            "device",
            "pipeline_config_hash",
        ),
        repr=False,
        compare=False,
    )

    # Validation
    def __post_init__(self) -> None:
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout must lie in [0, 1); got {self.dropout}"
            )
        if self.leaky_slope < 0.0:
            raise ValueError(
                f"leaky_slope must be non-negative; got {self.leaky_slope}"
            )
        if self.lr <= 0.0:
            raise ValueError(f"lr must be positive; got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be non-negative; got {self.weight_decay}"
            )
        if self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be positive; got {self.batch_size}"
            )
        if self.max_epochs <= 0:
            raise ValueError(
                f"max_epochs must be positive; got {self.max_epochs}"
            )
        if self.early_stopping_patience <= 0:
            raise ValueError(
                f"early_stopping_patience must be positive; "
                f"got {self.early_stopping_patience}"
            )
        if self.early_stopping_min_delta < 0.0:
            raise ValueError(
                f"early_stopping_min_delta must be non-negative; "
                f"got {self.early_stopping_min_delta}"
            )
        if self.early_stopping_monitor not in ("val", "train"):
            raise ValueError(
                f"early_stopping_monitor must be 'val' or 'train'; "
                f"got {self.early_stopping_monitor!r}"
            )
        if self.num_workers < 0:
            raise ValueError(
                f"num_workers must be non-negative; got {self.num_workers}"
            )
        if self.device not in ("cpu", "cuda"):
            raise ValueError(
                f"device must be 'cpu' or 'cuda'; got {self.device!r}"
            )
        if self.input_dim != self.decoder_widths[-1]:
            raise ValueError(
                f"decoder_widths[-1] ({self.decoder_widths[-1]}) must equal "
                f"input_dim ({self.input_dim})"
            )

    # Serialisation
    def to_dict(self, include_paths: bool = True) -> dict[str, Any]:
        """JSON-friendly dict view; paths as strings, tuples as lists.

        With ``include_paths=False``, omits paths and W&B — the hashable
        payload.
        """
        excluded = (
            {"pipeline_run_dir", "output_root", "wandb_project"}
            if not include_paths
            else set()
        )
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name.startswith("_"):
                continue
            if f.name in excluded:
                continue
            value = getattr(self, f.name)
            if isinstance(value, Path):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            out[f.name] = value
        return out

    def to_json(self, include_paths: bool = True) -> str:
        """Canonical JSON string (sorted keys)."""
        return json.dumps(
            self.to_dict(include_paths=include_paths),
            sort_keys=True,
            indent=2,
        )

    def config_hash(self) -> str:
        """First 8 hex chars of SHA-256 over the hashable config (paths and
        W&B excluded)."""
        payload = json.dumps(
            self.to_dict(include_paths=False),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:8]

    def run_dir_name(self, timestamp: datetime | None = None) -> str:
        """Output dir name ``run_{YYYY-MM-DD}_{HHMMSS}_{short_hash}``.

        ``timestamp`` is injectable for tests.
        """
        ts = timestamp if timestamp is not None else datetime.now()
        return (
            f"run_{ts.strftime('%Y-%m-%d')}_"
            f"{ts.strftime('%H%M%S')}_{self.config_hash()}"
        )


def read_pipeline_config_hash(pipeline_run_dir: Path) -> str:
    """Read ``config_hash`` from the pipeline run's ``config.json``.

    Populates ``ModelConfig.pipeline_config_hash`` before the model-run hash
    is computed. Raises ``FileNotFoundError`` or ``RuntimeError`` if missing.
    """
    config_path = Path(pipeline_run_dir) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Pipeline config.json not found at {config_path}. "
            f"Is --pipeline-run-dir pointing at a Deliverable 1 run "
            f"directory?"
        )
    with open(config_path, "r") as fh:
        record = json.load(fh)
    if "config_hash" not in record:
        raise RuntimeError(
            f"Pipeline config.json at {config_path} is missing the "
            f"'config_hash' field; cannot cross-reference."
        )
    return str(record["config_hash"])


def make_default_config(**overrides: Any) -> ModelConfig:
    """Default ``ModelConfig`` with optional field overrides."""
    return ModelConfig(**overrides)
