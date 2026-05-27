"""
Evaluation and detection orchestration.

Entry points: evaluate(config) and a CLI whose last stdout line is the
output directory path. Inference only (no training); torch deterministic
mode enabled. Model in eval(), batched torch.no_grad MSE.

Per-run output under output/run_{date}_{time}_{hash}/:
eval_window_errors.npy (38298,), eval_file_errors.npz (982 files),
detection_result.json, eval_config.json, detection_plot.png.
"""

from __future__ import annotations

# Must set before importing torch (cuBLAS reads it once)
# cuBLAS reads this only at first use; setting it after torch is imported is
# too late on CUDA. On CPU the variable is harmless.
import os as _os
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import random
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import (
    EvalConfig,
    check_pipeline_hash_match,
    read_model_config_record,
    read_pipeline_config_hash,
    resolve_model_run_dir,
)
from detection import (
    count_false_detection_runs,
    first_sustained_exceedance,
    select_canonical_n,
    sensitivity_table,
)
from plot import detection_plot
from thresholds import compute_threshold


# Import AutoEncoder from Deliverable 2 instead of copying the class
# Model lives in chapter_2/code/model.py — less chance of the two drifting apart.
# Tests that don't touch the model loader don't need Deliverable 2 on the path.

_CODE_DIR = Path(__file__).resolve().parent
_CHAPTER_DIR = _CODE_DIR.parent
_IMS_ROOT = _CHAPTER_DIR.parent.parent
_DELIVERABLE_2_CODE = (
    _IMS_ROOT / "implementation" / "chapter_2_model_training" / "code"
)
if str(_DELIVERABLE_2_CODE) not in sys.path:
    sys.path.insert(0, str(_DELIVERABLE_2_CODE))

from model import AutoEncoder  # noqa: E402  (sys.path manipulated above)


# Per-file aggregation (mean/median/max/quantile)

def aggregate_per_file(
    per_window_errors: np.ndarray,
    file_indices: np.ndarray,
    aggregation: str = "mean",
    *,
    aggregation_quantile: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-window errors to one value per file.

    Returns (sorted_unique_file_indices, per_file_values). aggregation is
    mean, median, max, or quantile (use aggregation_quantile for the latter).
    Raises ValueError on shape mismatch, unknown aggregation, or bad quantile."""
    err = np.asarray(per_window_errors).ravel()
    idx = np.asarray(file_indices).ravel()
    if err.shape != idx.shape:
        raise ValueError(
            f"aggregate_per_file: shape mismatch "
            f"per_window_errors {err.shape} vs file_indices {idx.shape}"
        )
    if aggregation not in ("mean", "median", "max", "quantile"):
        raise ValueError(
            f"aggregate_per_file: unknown aggregation {aggregation!r}; "
            f"expected one of 'mean', 'median', 'max', 'quantile'."
        )
    if aggregation == "quantile" and not (0.0 < aggregation_quantile < 1.0):
        raise ValueError(
            f"aggregate_per_file: aggregation_quantile must lie in "
            f"(0, 1); got {aggregation_quantile}"
        )

    sorted_unique = np.unique(idx)
    n_files = sorted_unique.size
    out = np.empty(n_files, dtype=np.float64)
    for i, fidx in enumerate(sorted_unique):
        mask = idx == fidx
        sub = err[mask]
        if aggregation == "mean":
            out[i] = float(sub.mean())
        elif aggregation == "median":
            out[i] = float(np.median(sub))
        elif aggregation == "max":
            out[i] = float(sub.max())
        else:  # quantile
            out[i] = float(np.quantile(sub, aggregation_quantile))
    return sorted_unique.astype(np.int64), out


# Inference — same _per_window_mse logic as Deliverable 2

def _per_window_mse(
    model: torch.nn.Module,
    tensor_np: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Per-window MSE for every row of tensor_np; 1-D float64 output.

    Same cast/forward path as chapter 2 _per_window_mse for train-error
    reproduction checks."""
    model.eval()
    n = tensor_np.shape[0]
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            chunk = torch.from_numpy(
                tensor_np[i : i + batch_size].astype(np.float32)
            ).to(device)
            recon = model(chunk)
            per_row = ((recon - chunk) ** 2).mean(dim=1)
            out[i : i + batch_size] = per_row.detach().cpu().numpy().astype(
                np.float64
            )
    return out


def _load_model(model_run_dir: Path, device: torch.device) -> AutoEncoder:
    """Build AutoEncoder from model_config.json and load model.pt in eval mode."""
    record = read_model_config_record(model_run_dir)
    cfg = record["config"]
    model = AutoEncoder(
        input_dim=cfg["input_dim"],
        encoder_widths=tuple(cfg["encoder_widths"]),
        decoder_widths=tuple(cfg["decoder_widths"]),
        leaky_slope=cfg["leaky_slope"],
        dropout=cfg["dropout"],
    ).to(device)
    state = torch.load(model_run_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


# Seeding (mostly defensive here; eval has no randomness)

def _seed_everything(seed: int, device: str) -> None:
    """Seed Python, NumPy, and torch; enable deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


# W&B (optional)

class _WandbShim:
    """No-op stand-in when wandb is missing or failed to initialise."""

    enabled: bool = False

    def log(self, *_a: Any, **_k: Any) -> None: ...
    def finish(self, *_a: Any, **_k: Any) -> None: ...
    def save(self, *_a: Any, **_k: Any) -> None: ...
    def log_artifact(self, *_a: Any, **_k: Any) -> None: ...

    @staticmethod
    def Histogram(*_a: Any, **_k: Any) -> None:
        return None

    class _ArtifactShim:
        def add_file(self, *_a: Any, **_k: Any) -> "_WandbShim._ArtifactShim":
            return self

    @classmethod
    def Artifact(cls, *_a: Any, **_k: Any) -> "_WandbShim._ArtifactShim":
        return cls._ArtifactShim()


def _init_wandb(config: EvalConfig, enabled: bool):
    if not enabled:
        return _WandbShim(), None
    try:
        import wandb  # type: ignore[import-not-found]

        run = wandb.init(
            project=config.wandb_project,
            id=f"eval-{config.config_hash()}",
            resume="allow",
            config=config.to_dict(include_paths=False),
            mode="online",
            reinit=False,
        )

        class _RealWandb:
            enabled = True

            def __init__(self, mod):
                self._wandb = mod
                self.Histogram = mod.Histogram
                self.Artifact = mod.Artifact

            def log(self, *a: Any, **k: Any):
                try:
                    self._wandb.log(*a, **k)
                except Exception as e:
                    warnings.warn(f"W&B log() failed: {e}")

            def log_artifact(self, *a: Any, **k: Any):
                try:
                    self._wandb.log_artifact(*a, **k)
                except Exception as e:
                    warnings.warn(f"W&B log_artifact() failed: {e}")

            def save(self, *a: Any, **k: Any):
                try:
                    self._wandb.save(*a, **k)
                except Exception as e:
                    warnings.warn(f"W&B save() failed: {e}")

            def finish(self, *a: Any, **k: Any):
                try:
                    self._wandb.finish(*a, **k)
                except Exception:
                    pass

        return _RealWandb(wandb), run
    except Exception as e:
        warnings.warn(
            f"W&B disabled ({type(e).__name__}: {e}). Evaluation will "
            f"continue; the JSON/numpy artefacts on disk are the source "
            f"of truth and are unaffected."
        )
        return _WandbShim(), None


# evaluate() — load model, run inference, calibrate threshold, detect

@dataclass
class EvalResult:
    """Results from evaluate(); CLI prints output_dir as its last line."""

    config: EvalConfig
    output_dir: Path
    threshold: float
    threshold_metadata: dict[str, Any]
    sustained_n: int | None
    detection_file_index: int | None
    deviation_from_target: int | None
    detection_within_target_window: bool
    false_alarms_in_healthy_region: int
    selection_status: str


def evaluate(
    config: EvalConfig,
    *,
    enable_wandb: bool = True,
    timestamp: datetime | None = None,
) -> EvalResult:
    """Run inference, calibrate threshold, detect, and write run artefacts."""
    if timestamp is None:
        timestamp = datetime.now()

    _seed_everything(config.seed, config.device)
    device = torch.device(config.device)

    # Resolve pipeline run dir from model record
    model_record = read_model_config_record(config.model_run_dir)
    pipeline_run_dir = Path(model_record["pipeline_run_dir"]).resolve()

    # Pipeline hash must match (unless allow_hash_mismatch is set)
    check_pipeline_hash_match(
        model_run_dir=config.model_run_dir,
        pipeline_run_dir=pipeline_run_dir,
        allow_override=config.allow_hash_mismatch,
    )

    # Load model and eval tensors
    model = _load_model(config.model_run_dir, device)
    eval_tensor = np.load(pipeline_run_dir / "eval_tensor.npy")
    eval_file_indices = np.load(pipeline_run_dir / "eval_file_indices.npy")
    train_errors = np.load(
        config.model_run_dir / "reconstruction_errors.npz"
    )["train"]

    batch_size = int(model_record["config"]["batch_size"])

    # W&B init after model load
    _wb, _run = _init_wandb(config, enabled=enable_wandb)

    # Per-window MSE on full eval tensor
    window_errors = _per_window_mse(model, eval_tensor, batch_size, device)

    # Aggregate to one value per file
    file_indices_unique, per_file_mean = aggregate_per_file(
        window_errors, eval_file_indices, "mean"
    )
    _, per_file_std = aggregate_per_file(
        window_errors, eval_file_indices, "max"
    )
    # Also save std/max for diagnostics; detection uses config.aggregation
    _, per_file_std_series = _aggregate_std(
        window_errors, eval_file_indices
    )
    # Series fed to the detector
    if config.aggregation == "mean":
        per_file_detection_series = per_file_mean
    else:
        _, per_file_detection_series = aggregate_per_file(
            window_errors,
            eval_file_indices,
            config.aggregation,
            aggregation_quantile=config.aggregation_quantile,
        )

    # Calibrate threshold — compute both per_window and per_file distributions
    # so the sensitivity table can mix calibration units in one grid.
    # per_window: raw training window errors (broader, n≈17k)
    # per_file:   one mean per train file (narrower, n=452)
    # Canonical run thresholds on per_file, so calibrate on per_file too.
    train_file_indices_arr = np.load(
        pipeline_run_dir / "train_file_indices.npy"
    )
    n_windows_per_train_file = (
        train_errors.size // train_file_indices_arr.size
    )
    train_per_file_mean = train_errors.reshape(
        -1, n_windows_per_train_file
    ).mean(axis=1)

    calibration_distributions: dict[str, np.ndarray] = {
        "per_window": train_errors,
        "per_file": train_per_file_mean,
    }
    canonical_calibration_arr = calibration_distributions[
        config.threshold_calibration_unit
    ]
    canonical_threshold, threshold_meta = compute_threshold(
        config.threshold_methodology,
        canonical_calibration_arr,
        quantile=config.threshold_quantile,
        k_sigma=config.threshold_k_sigma,
        pot_tail_quantile=config.threshold_pot_tail_quantile,
        pot_target_fap=config.threshold_pot_target_fap,
    )
    # Tag threshold metadata with calibration unit for downstream readers
    threshold_meta = dict(threshold_meta)
    threshold_meta["calibration_unit"] = config.threshold_calibration_unit
    threshold_meta["calibration_n"] = int(canonical_calibration_arr.size)

    # Sensitivity grid: 2 calibration units × (3 quantiles + 2 kσ) × N values
    SENSITIVITY_K_VALUES: tuple[float, ...] = (3.0, 4.0)
    sensitivity_specs: list[dict[str, Any]] = []
    for unit_name, dist_arr in calibration_distributions.items():
        for q in config.sensitivity_quantiles:
            sensitivity_specs.append({
                "label": f"P{q * 100:g} ({unit_name})",
                "calibration_unit": unit_name,
                "spec_type": "quantile",
                "spec_param": float(q),
                "threshold_value": float(np.quantile(dist_arr, q)),
            })
        m = float(dist_arr.mean())
        s = float(dist_arr.std(ddof=0))
        for k in SENSITIVITY_K_VALUES:
            sensitivity_specs.append({
                "label": f"mean+{k:g}sigma ({unit_name})",
                "calibration_unit": unit_name,
                "spec_type": "k_sigma",
                "spec_param": float(k),
                "threshold_value": float(m + k * s),
            })
    sens_table = sensitivity_table(
        per_file_detection_series,
        threshold_specs=sensitivity_specs,
        n_values=list(range(1, config.sensitivity_n_max + 1)),
        healthy_end_inclusive=config.healthy_end_file,
        transition_file=config.transition_file,
        target_half_window=config.target_half_window,
    )

    # Pick canonical N from sensitivity table (or use user-supplied value)
    canonical_label = _canonical_threshold_label(
        methodology=config.threshold_methodology,
        quantile=config.threshold_quantile,
        k_sigma=config.threshold_k_sigma,
        calibration_unit=config.threshold_calibration_unit,
    )
    if config.sustained_n is not None and config.sustained_n > 1:
        chosen_n = int(config.sustained_n)
        selection_status = "user_supplied"
    elif canonical_label in {row["label"] for row in sens_table}:
        chosen_n, selection_status = select_canonical_n(
            sens_table,
            canonical_label=canonical_label,
            n_max=config.sensitivity_n_max,
        )
    else:
        # Canonical methodology (e.g. POT-EVT) may not be in the sensitivity table —
        # fall back to scanning N directly against the threshold value
        chosen_n, selection_status = _select_canonical_n_direct(
            per_file_detection_series,
            threshold=canonical_threshold,
            n_max=config.sensitivity_n_max,
            healthy_end_inclusive=config.healthy_end_file,
        )

    # Run detection with canonical threshold and N
    detection_idx = first_sustained_exceedance(
        per_file_detection_series, canonical_threshold, chosen_n
    )
    n_false = count_false_detection_runs(
        per_file_detection_series,
        canonical_threshold,
        chosen_n,
        healthy_end_inclusive=config.healthy_end_file,
    )
    if detection_idx is None:
        deviation = None
        in_window = False
    else:
        deviation = int(detection_idx) - int(config.transition_file)
        in_window = (
            abs(int(detection_idx) - int(config.transition_file))
            <= int(config.target_half_window)
        )

    # Write run artefacts to disk
    run_dir = Path(config.output_root) / config.run_dir_name(timestamp)
    run_dir.mkdir(parents=True, exist_ok=True)

    np.save(run_dir / "eval_window_errors.npy", window_errors)
    np.savez(
        run_dir / "eval_file_errors.npz",
        file_indices=file_indices_unique.astype(np.int64),
        mean=per_file_mean,
        std=per_file_std_series,
        max=per_file_std,  # actually the per-file max series
    )

    detection_result = {
        "threshold_methodology": config.threshold_methodology,
        "threshold_calibration_unit": config.threshold_calibration_unit,
        "threshold_calibration_n": int(canonical_calibration_arr.size),
        "canonical_threshold_label": canonical_label,
        "threshold_value": float(canonical_threshold),
        "threshold_metadata": threshold_meta,
        "threshold_quantile_or_k": (
            float(config.threshold_quantile)
            if config.threshold_methodology == "quantile"
            else float(config.threshold_k_sigma)
            if config.threshold_methodology == "k_sigma"
            else None
        ),
        "aggregation": config.aggregation,
        "sustained_exceedance_n": (
            int(chosen_n) if chosen_n is not None else None
        ),
        "selection_status": selection_status,
        "detection_file_index": (
            int(detection_idx) if detection_idx is not None else None
        ),
        "deviation_from_target": deviation,
        "target_window_min": int(
            config.transition_file - config.target_half_window
        ),
        "target_window_max": int(
            config.transition_file + config.target_half_window
        ),
        "detection_within_target_window": bool(in_window),
        "false_alarms_in_healthy_region": int(n_false),
        "transition_file": int(config.transition_file),
        "healthy_end_file": int(config.healthy_end_file),
        "model_config_hash": config.model_config_hash,
        "pipeline_config_hash": config.pipeline_config_hash,
        "train_per_window_stats": {
            "n": int(train_errors.size),
            "mean": float(train_errors.mean()),
            "std": float(train_errors.std(ddof=0)),
            "min": float(train_errors.min()),
            "max": float(train_errors.max()),
            "P50": float(np.percentile(train_errors, 50)),
            "P90": float(np.percentile(train_errors, 90)),
            "P99": float(np.percentile(train_errors, 99)),
            "P99.5": float(np.percentile(train_errors, 99.5)),
            "P99.9": float(np.percentile(train_errors, 99.9)),
        },
        "train_per_file_stats": {
            "n": int(train_per_file_mean.size),
            "mean": float(train_per_file_mean.mean()),
            "std": float(train_per_file_mean.std(ddof=0)),
            "min": float(train_per_file_mean.min()),
            "max": float(train_per_file_mean.max()),
            "P50": float(np.percentile(train_per_file_mean, 50)),
            "P90": float(np.percentile(train_per_file_mean, 90)),
            "P99": float(np.percentile(train_per_file_mean, 99)),
        },
        "sensitivity_table": sens_table,
    }
    with open(run_dir / "detection_result.json", "w") as fh:
        json.dump(detection_result, fh, indent=2, sort_keys=True)

    eval_config_record = _build_eval_config_record(
        config=config,
        run_timestamp=timestamp,
        canonical_threshold=canonical_threshold,
        chosen_n=chosen_n,
        detection_file_index=detection_idx,
        deviation_from_target=deviation,
    )
    with open(run_dir / "eval_config.json", "w") as fh:
        json.dump(eval_config_record, fh, indent=2, sort_keys=True)

    # detection_plot.png
    detection_plot(
        per_file_indices=file_indices_unique,
        per_file_errors=per_file_detection_series,
        threshold=canonical_threshold,
        threshold_label=_format_threshold_label(
            config.threshold_methodology, config.threshold_quantile,
            config.threshold_k_sigma,
            calibration_unit=config.threshold_calibration_unit,
        ),
        transition_file=config.transition_file,
        target_half_window=config.target_half_window,
        healthy_end_file=config.healthy_end_file,
        detection_file_index=(
            int(detection_idx) if detection_idx is not None else None
        ),
        sustained_n=int(chosen_n),
        config_hash=config.config_hash(),
        out_path=run_dir / "detection_plot.png",
    )

    # W&B end-of-run summary
    try:
        scalar_payload = {
            "detection/threshold": float(canonical_threshold),
            "detection/sustained_n": int(chosen_n),
            "detection/file_index": (
                int(detection_idx) if detection_idx is not None else -1
            ),
            "detection/deviation_from_target": (
                int(deviation) if deviation is not None else -10_000
            ),
            "detection/false_alarms_healthy": int(n_false),
            "detection/in_target_window": int(in_window),
        }
        _wb.log(scalar_payload)
        artifact = _wb.Artifact("detection_plot", type="report")
        artifact.add_file(str(run_dir / "detection_plot.png"))
        _wb.log_artifact(artifact)
    except Exception as e:
        warnings.warn(f"W&B end-of-run payload skipped: {e}")
    finally:
        _wb.finish()

    return EvalResult(
        config=config,
        output_dir=run_dir,
        threshold=float(canonical_threshold),
        threshold_metadata=threshold_meta,
        sustained_n=int(chosen_n),
        detection_file_index=(
            int(detection_idx) if detection_idx is not None else None
        ),
        deviation_from_target=deviation,
        detection_within_target_window=bool(in_window),
        false_alarms_in_healthy_region=int(n_false),
        selection_status=selection_status,
    )


def _aggregate_std(
    per_window_errors: np.ndarray,
    file_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-file population std for diagnostics (not used in detection)."""
    err = np.asarray(per_window_errors).ravel()
    idx = np.asarray(file_indices).ravel()
    sorted_unique = np.unique(idx)
    out = np.empty(sorted_unique.size, dtype=np.float64)
    for i, fidx in enumerate(sorted_unique):
        sub = err[idx == fidx]
        out[i] = float(sub.std(ddof=0))
    return sorted_unique.astype(np.int64), out


def _format_threshold_label(
    methodology: str,
    quantile: float,
    k_sigma: float,
    *,
    calibration_unit: str = "per_window",
) -> str:
    """Plot legend label for threshold methodology and calibration unit."""
    unit_suffix = f" [{calibration_unit}]"
    if methodology == "quantile":
        return f"Threshold (P{quantile * 100:g} of train){unit_suffix}"
    if methodology == "k_sigma":
        return f"Threshold (mean + {k_sigma:g}σ){unit_suffix}"
    return f"Threshold (POT-EVT){unit_suffix}"


def _canonical_threshold_label(
    *,
    methodology: str,
    quantile: float,
    k_sigma: float,
    calibration_unit: str,
) -> str:
    """Canonical sensitivity-table row label (ASCII-only for JSON/CSV safety)."""
    if methodology == "quantile":
        return f"P{quantile * 100:g} ({calibration_unit})"
    if methodology == "k_sigma":
        return f"mean+{k_sigma:g}sigma ({calibration_unit})"
    return f"POT-EVT ({calibration_unit})"


def _select_canonical_n_direct(
    per_file_errors: np.ndarray,
    *,
    threshold: float,
    n_max: int,
    healthy_end_inclusive: int,
) -> tuple[int, str]:
    """Pick smallest N with zero false alarms when canonical row is absent (e.g. POT-EVT).

    Falls back to n_max if none qualify."""
    for n in range(1, n_max + 1):
        if count_false_detection_runs(
            per_file_errors,
            threshold,
            n,
            healthy_end_inclusive=healthy_end_inclusive,
        ) == 0:
            return int(n), "zero_false_alarms"
    return int(n_max), "no_zero_fa_use_largest_n"


def _build_eval_config_record(
    *,
    config: EvalConfig,
    run_timestamp: datetime,
    canonical_threshold: float,
    chosen_n: int | None,
    detection_file_index: int | None,
    deviation_from_target: int | None,
) -> dict[str, Any]:
    """Build the eval_config.json record dict."""
    import scipy
    return {
        "config": config.to_dict(include_paths=True),
        "config_hash": config.config_hash(),
        "model_config_hash": config.model_config_hash,
        "pipeline_config_hash": config.pipeline_config_hash,
        "model_run_dir": str(config.model_run_dir),
        "wandb_run_id": f"eval-{config.config_hash()}",
        "wandb_project": config.wandb_project,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "run_timestamp_utc": run_timestamp.astimezone(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "run_timestamp_local": run_timestamp.isoformat(timespec="seconds"),
        "detection_summary": {
            "canonical_threshold": float(canonical_threshold),
            "chosen_n": int(chosen_n) if chosen_n is not None else None,
            "detection_file_index": (
                int(detection_file_index)
                if detection_file_index is not None
                else None
            ),
            "deviation_from_target": deviation_from_target,
        },
    }


# CLI

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run the Deliverable 3 evaluation and detection. The last "
            "stdout line is the resolved per-run output directory "
            "(parsed by the verifier)."
        )
    )
    p.add_argument(
        "--model-run-dir",
        type=Path,
        default=None,
        help=(
            "Path to a Deliverable 2 run directory. If omitted, the "
            "strict single-run resolver is used: there must be exactly "
            "one run_* under chapter_2_model_training/output/."
        ),
    )
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument(
        "--threshold-methodology",
        choices=("quantile", "k_sigma", "pot_evt"),
        default=None,
    )
    p.add_argument("--threshold-quantile", type=float, default=None)
    p.add_argument("--threshold-k-sigma", type=float, default=None)
    p.add_argument("--threshold-pot-tail-quantile", type=float, default=None)
    p.add_argument("--threshold-pot-target-fap", type=float, default=None)
    p.add_argument(
        "--threshold-calibration-unit",
        choices=("per_window", "per_file"),
        default=None,
        help=(
            "Distribution used to calibrate the threshold. 'per_file' "
            "(the canonical default after the 2026-05-16 design "
            "correction) calibrates on the per-file mean training "
            "distribution, eliminating the calibration-application "
            "mismatch. 'per_window' preserves the original behaviour "
            "for backward compatibility and replay."
        ),
    )
    p.add_argument(
        "--aggregation",
        choices=("mean", "median", "max", "quantile"),
        default=None,
    )
    p.add_argument("--aggregation-quantile", type=float, default=None)
    p.add_argument("--sustained-n", type=int, default=None)
    p.add_argument("--sensitivity-n-max", type=int, default=None)
    p.add_argument("--transition-file", type=int, default=None)
    p.add_argument("--target-half-window", type=int, default=None)
    p.add_argument("--healthy-end-file", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    p.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help=(
            "Override the hard error on a pipeline-hash mismatch "
            "between the consumed model run and the consumed pipeline "
            "run. Surfaces a warnings.warn; use only when overriding "
            "is intentional."
        ),
    )
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging for this run.",
    )
    return p


def _resolve_config_from_args(args: argparse.Namespace) -> EvalConfig:
    """EvalConfig from CLI args and defaults; resolves model dir and hashes."""
    model_run_dir: Path = (
        args.model_run_dir
        if args.model_run_dir is not None
        else resolve_model_run_dir()
    )
    model_run_dir = Path(model_run_dir).resolve()

    model_record = read_model_config_record(model_run_dir)
    model_config_hash = str(model_record["config_hash"])
    pipeline_run_dir = Path(model_record["pipeline_run_dir"]).resolve()
    pipeline_config_hash = read_pipeline_config_hash(pipeline_run_dir)

    overrides: dict[str, Any] = {
        "model_run_dir": model_run_dir,
        "model_config_hash": model_config_hash,
        "pipeline_config_hash": pipeline_config_hash,
        "allow_hash_mismatch": bool(args.allow_hash_mismatch),
    }
    for cli_name, field_name in [
        ("output_root", "output_root"),
        ("threshold_methodology", "threshold_methodology"),
        ("threshold_quantile", "threshold_quantile"),
        ("threshold_k_sigma", "threshold_k_sigma"),
        ("threshold_pot_tail_quantile", "threshold_pot_tail_quantile"),
        ("threshold_pot_target_fap", "threshold_pot_target_fap"),
        ("threshold_calibration_unit", "threshold_calibration_unit"),
        ("aggregation", "aggregation"),
        ("aggregation_quantile", "aggregation_quantile"),
        ("sustained_n", "sustained_n"),
        ("sensitivity_n_max", "sensitivity_n_max"),
        ("transition_file", "transition_file"),
        ("target_half_window", "target_half_window"),
        ("healthy_end_file", "healthy_end_file"),
        ("seed", "seed"),
        ("device", "device"),
        ("wandb_project", "wandb_project"),
    ]:
        value = getattr(args, cli_name)
        if value is not None:
            overrides[field_name] = value

    return EvalConfig(**overrides)


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config = _resolve_config_from_args(args)

    print("=" * 72, flush=True)
    print(" Evaluation & Detection — Deliverable 3", flush=True)
    print("=" * 72, flush=True)
    print(f"  model_run_dir       : {config.model_run_dir}", flush=True)
    print(f"  model_config_hash   : {config.model_config_hash}", flush=True)
    print(f"  pipeline_hash       : {config.pipeline_config_hash}", flush=True)
    print(f"  eval config_hash    : {config.config_hash()}", flush=True)
    print(
        f"  methodology         : {config.threshold_methodology} "
        f"(q={config.threshold_quantile}, k={config.threshold_k_sigma})",
        flush=True,
    )
    print(
        f"  calibration unit    : {config.threshold_calibration_unit}",
        flush=True,
    )
    print(
        f"  aggregation         : {config.aggregation}", flush=True
    )
    print(
        f"  sustained_n (input) : {config.sustained_n} "
        f"(>1 = explicit; 1 = auto-select)",
        flush=True,
    )
    print(
        f"  allow_hash_mismatch : {config.allow_hash_mismatch}", flush=True
    )
    print(f"  wandb enabled       : {not args.no_wandb}", flush=True)
    print("", flush=True)

    result = evaluate(config, enable_wandb=not args.no_wandb)

    print("", flush=True)
    print("Evaluation complete.", flush=True)
    print(f"  threshold              : {result.threshold:.6e}", flush=True)
    print(f"  sustained_n (chosen)   : {result.sustained_n}", flush=True)
    print(f"  detection file index   : {result.detection_file_index}", flush=True)
    print(
        f"  deviation from target  : {result.deviation_from_target}", flush=True
    )
    print(
        f"  within +/-30 target    : {result.detection_within_target_window}",
        flush=True,
    )
    print(
        f"  false alarms (healthy) : {result.false_alarms_in_healthy_region}",
        flush=True,
    )
    print(f"  selection status       : {result.selection_status}", flush=True)
    # Last stdout line is the output dir — verifier parses it
    print(str(result.output_dir), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
