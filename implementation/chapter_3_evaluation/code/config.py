"""
Frozen evaluation configuration for operational detection.

Identical parameters yield identical outputs. Serialises to JSON; an
8-character SHA-256 hash over the hashable payload names each run directory
(paths, W&B, and allow_hash_mismatch excluded).

model_config_hash and pipeline_config_hash tie artefacts to the chapter 2
model run and chapter 1 pipeline run. allow_hash_mismatch is not hashed.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

# Paths anchored here, not to cwd
_CODE_DIR = Path(__file__).resolve().parent
_CHAPTER_DIR = _CODE_DIR.parent
_IMS_ROOT = _CHAPTER_DIR.parent.parent
_MODEL_OUTPUT_ROOT = (
    _IMS_ROOT / "implementation" / "chapter_2_model_training" / "output"
)

DEFAULT_OUTPUT_ROOT = _CHAPTER_DIR / "output"
DEFAULT_MODEL_OUTPUT_ROOT = _MODEL_OUTPUT_ROOT

# Default W&B project name
DEFAULT_WANDB_PROJECT: str = "ims-bearings-autoencoder"

# Allowed values for string enum fields
_VALID_THRESHOLD_METHODOLOGIES: tuple[str, ...] = (
    "quantile",
    "k_sigma",
    "pot_evt",
)
_VALID_AGGREGATIONS: tuple[str, ...] = ("mean", "median", "max", "quantile")
_VALID_DEVICES: tuple[str, ...] = ("cpu", "cuda")
_VALID_CALIBRATION_UNITS: tuple[str, ...] = ("per_window", "per_file")


def resolve_model_run_dir(
    model_output_root: Path = DEFAULT_MODEL_OUTPUT_ROOT,
) -> Path:
    """Resolve the chapter 2 model run directory (exactly one run_* required).

    Raises RuntimeError if zero or multiple run_* dirs exist; use
    --model-run-dir to choose explicitly."""
    root = Path(model_output_root)
    if not root.is_dir():
        raise RuntimeError(
            f"Model output root not found: {root}\n"
            f"Run Deliverable 2's verify.py first to produce a model run, "
            f"or pass --model-run-dir explicitly."
        )
    candidates = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        raise RuntimeError(
            f"No 'run_*' subdirectory found under {root}.\n"
            f"Run Deliverable 2's verify.py first, or pass "
            f"--model-run-dir explicitly."
        )
    listing = "\n  ".join(p.name for p in candidates)
    raise RuntimeError(
        f"Multiple 'run_*' subdirectories under {root} "
        f"({len(candidates)} found):\n  {listing}\n"
        f"Refusing to silently pick one. Pass --model-run-dir explicitly "
        f"to choose which Deliverable 2 run this evaluation consumes."
    )


def read_model_config_record(model_run_dir: Path) -> dict[str, Any]:
    """Load model_config.json from a chapter 2 run directory.

    Supplies architecture fields, model config hash, and pipeline hash
    cross-reference."""
    config_path = Path(model_run_dir) / "model_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model config.json not found at {config_path}. "
            f"Is --model-run-dir pointing at a Deliverable 2 run "
            f"directory?"
        )
    with open(config_path, "r") as fh:
        return json.load(fh)


def read_pipeline_config_hash(pipeline_run_dir: Path) -> str:
    """Read config_hash from chapter 1 config.json in a pipeline run directory."""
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


def check_pipeline_hash_match(
    *,
    model_run_dir: Path,
    pipeline_run_dir: Path,
    allow_override: bool = False,
) -> tuple[str, str]:
    """Compare pipeline hash in model_config.json with chapter 1 config.json.

    Returns (model_recorded_hash, pipeline_actual_hash). Mismatch raises
    RuntimeError unless allow_override is True (warns and returns)."""
    model_record = read_model_config_record(model_run_dir)
    if "pipeline_config_hash" not in model_record:
        raise RuntimeError(
            f"Model config.json at {Path(model_run_dir) / 'model_config.json'} "
            f"is missing the 'pipeline_config_hash' field; cannot "
            f"cross-reference."
        )
    model_hash = str(model_record["pipeline_config_hash"])
    pipeline_hash = read_pipeline_config_hash(pipeline_run_dir)
    if model_hash != pipeline_hash:
        msg = (
            f"Pipeline config hash mismatch between consumed model run and "
            f"consumed pipeline run.\n"
            f"  model_run_dir     : {model_run_dir}\n"
            f"  model pipeline_config_hash (recorded at training time): "
            f"{model_hash}\n"
            f"  pipeline_run_dir  : {pipeline_run_dir}\n"
            f"  pipeline config_hash (current artefact on disk)        : "
            f"{pipeline_hash}\n"
            f"The model was trained on a different pipeline output than "
            f"the one this evaluation is being run against. Refusing to "
            f"proceed because the resulting detection would not be "
            f"traceable to the model's training data. Pass "
            f"--allow-hash-mismatch to override deliberately."
        )
        if not allow_override:
            raise RuntimeError(msg)
        warnings.warn(
            f"Pipeline-hash mismatch overridden by --allow-hash-mismatch. "
            f"Model recorded {model_hash}; pipeline currently provides "
            f"{pipeline_hash}. Proceeding under explicit override."
        )
    return model_hash, pipeline_hash


@dataclass(frozen=True)
class EvalConfig:
    """Immutable settings for one evaluation run.

    Hashed: numerical params, model_config_hash, pipeline_config_hash.
    Not hashed: paths, wandb_project, allow_hash_mismatch."""

    # Not part of the config hash
    model_run_dir: Path = field(default_factory=Path)
    output_root: Path = DEFAULT_OUTPUT_ROOT

    # Link back to Deliverables 1 and 2
    model_config_hash: str = ""
    pipeline_config_hash: str = ""

    # Threshold settings
    # Defaults after 2026-05-16 design correction:
    #   per_file calibration — threshold and detection use the same distribution
    #   k_sigma k=4 — P99 on per_file (0.821) sits below healthy max (0.838);
    #                   mean+4σ (0.857) gives a small margin above it
    # Old per_window P99 canonical still works via CLI flags (different hash)
    threshold_methodology: str = "k_sigma"
    threshold_quantile: float = 0.99
    threshold_k_sigma: float = 4.0
    threshold_pot_tail_quantile: float = 0.95
    threshold_pot_target_fap: float = 1e-3
    threshold_calibration_unit: str = "per_file"

    # Per-file aggregation
    aggregation: str = "mean"
    aggregation_quantile: float = 0.9  # only used when aggregation == "quantile"

    # Sustained exceedance window length
    sustained_n: int = 1  # canonical N; resolved from sensitivity by CLI
    sensitivity_n_max: int = 20
    sensitivity_quantiles: tuple[float, ...] = (0.99, 0.995, 0.999)

    # Detection target window (file 532 ± 30)
    transition_file: int = 532
    target_half_window: int = 30
    healthy_end_file: int = 531

    # Seed and device
    seed: int = 42
    device: str = "cpu"

    # Runtime override (not hashed)
    allow_hash_mismatch: bool = False

    # W&B (not hashed)
    wandb_project: str = DEFAULT_WANDB_PROJECT

    # Explicit field list for hashing — update deliberately if you add a field
    _HASH_FIELDS: tuple[str, ...] = field(
        default=(
            "model_config_hash",
            "pipeline_config_hash",
            "threshold_methodology",
            "threshold_quantile",
            "threshold_k_sigma",
            "threshold_pot_tail_quantile",
            "threshold_pot_target_fap",
            "threshold_calibration_unit",
            "aggregation",
            "aggregation_quantile",
            "sustained_n",
            "sensitivity_n_max",
            "sensitivity_quantiles",
            "transition_file",
            "target_half_window",
            "healthy_end_file",
            "seed",
            "device",
        ),
        repr=False,
        compare=False,
    )

    # Validation
    def __post_init__(self) -> None:
        if self.threshold_methodology not in _VALID_THRESHOLD_METHODOLOGIES:
            raise ValueError(
                f"threshold_methodology must be one of "
                f"{_VALID_THRESHOLD_METHODOLOGIES}; got "
                f"{self.threshold_methodology!r}"
            )
        if not (0.0 < self.threshold_quantile < 1.0):
            raise ValueError(
                f"threshold_quantile must lie in (0, 1); "
                f"got {self.threshold_quantile}"
            )
        if self.threshold_k_sigma <= 0.0:
            raise ValueError(
                f"threshold_k_sigma must be positive; "
                f"got {self.threshold_k_sigma}"
            )
        if not (0.0 < self.threshold_pot_tail_quantile < 1.0):
            raise ValueError(
                f"threshold_pot_tail_quantile must lie in (0, 1); "
                f"got {self.threshold_pot_tail_quantile}"
            )
        if not (0.0 < self.threshold_pot_target_fap < 1.0):
            raise ValueError(
                f"threshold_pot_target_fap must lie in (0, 1); "
                f"got {self.threshold_pot_target_fap}"
            )
        if self.aggregation not in _VALID_AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {_VALID_AGGREGATIONS}; "
                f"got {self.aggregation!r}"
            )
        if not (0.0 < self.aggregation_quantile < 1.0):
            raise ValueError(
                f"aggregation_quantile must lie in (0, 1); "
                f"got {self.aggregation_quantile}"
            )
        if self.sustained_n < 1:
            raise ValueError(
                f"sustained_n must be >= 1; got {self.sustained_n}"
            )
        if self.sensitivity_n_max < 1:
            raise ValueError(
                f"sensitivity_n_max must be >= 1; "
                f"got {self.sensitivity_n_max}"
            )
        if not self.sensitivity_quantiles:
            raise ValueError("sensitivity_quantiles must be non-empty")
        for q in self.sensitivity_quantiles:
            if not (0.0 < q < 1.0):
                raise ValueError(
                    f"every entry of sensitivity_quantiles must lie in "
                    f"(0, 1); got {q}"
                )
        if self.transition_file < 0:
            raise ValueError(
                f"transition_file must be non-negative; "
                f"got {self.transition_file}"
            )
        if self.target_half_window < 0:
            raise ValueError(
                f"target_half_window must be non-negative; "
                f"got {self.target_half_window}"
            )
        if self.healthy_end_file < 0:
            raise ValueError(
                f"healthy_end_file must be non-negative; "
                f"got {self.healthy_end_file}"
            )
        if self.device not in _VALID_DEVICES:
            raise ValueError(
                f"device must be one of {_VALID_DEVICES}; "
                f"got {self.device!r}"
            )
        if self.threshold_calibration_unit not in _VALID_CALIBRATION_UNITS:
            raise ValueError(
                f"threshold_calibration_unit must be one of "
                f"{_VALID_CALIBRATION_UNITS}; got "
                f"{self.threshold_calibration_unit!r}"
            )

    # Serialisation
    def to_dict(self, include_paths: bool = True) -> dict[str, Any]:
        """JSON-friendly dict; paths as strings, tuples as lists.

        With include_paths=False, omits paths, wandb_project, and
        allow_hash_mismatch (hashable payload only)."""
        excluded = (
            {
                "model_run_dir",
                "output_root",
                "wandb_project",
                "allow_hash_mismatch",
            }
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
        """Canonical sorted-key JSON string."""
        return json.dumps(
            self.to_dict(include_paths=include_paths),
            sort_keys=True,
            indent=2,
        )

    def config_hash(self) -> str:
        """First 8 hex chars of SHA-256 over the hashable payload."""
        payload = json.dumps(
            self.to_dict(include_paths=False),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:8]

    def run_dir_name(self, timestamp: datetime | None = None) -> str:
        """Output dir name run_{date}_{time}_{hash}; timestamp optional for tests."""
        ts = timestamp if timestamp is not None else datetime.now()
        return (
            f"run_{ts.strftime('%Y-%m-%d')}_"
            f"{ts.strftime('%H%M%S')}_{self.config_hash()}"
        )


def make_default_config(**overrides: Any) -> EvalConfig:
    """EvalConfig with defaults and optional field overrides."""
    return EvalConfig(**overrides)
