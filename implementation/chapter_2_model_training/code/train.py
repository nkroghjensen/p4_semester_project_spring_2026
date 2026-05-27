"""
Training loop for the dense undercomplete autoencoder.

Entry points: ``train(config, ...)`` for programmatic use, and the ``__main__``
CLI (last stdout line is the resolved output directory).

``CUBLAS_WORKSPACE_CONFIG=:4096:8`` is set before importing ``torch``. Seeds
and ``torch.use_deterministic_algorithms(True)`` run before model construction;
W&B init sits between seeding and construction with a re-seed afterwards.

Each run writes ``output/run_{YYYY-MM-DD}_{HHMMSS}_{short_hash}/`` with
``model.pt``, ``training_history.json``, ``reconstruction_errors.npz``,
``model_config.json``, and ``sanity_check.txt``.
"""

from __future__ import annotations

# Must set before importing torch (cuBLAS reads it once)
# cuBLAS reads this only at first use; setting it after torch is imported is
# too late on CUDA. On CPU the variable is harmless.
import os as _os
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import dataclasses
import json
import random
import sys
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    ModelConfig,
    read_pipeline_config_hash,
    resolve_pipeline_run_dir,
)
from model import AutoEncoder


# Early stopping — extracted so we can unit-test it

class EarlyStopper:
    """Early stopping on the best monitored loss with patience and min_delta.

    Each ``update`` compares the value to ``best - min_delta`` (strictly lower
    counts as improvement). After ``patience`` consecutive non-improvements,
    ``should_stop`` latches True. Exposes ``patience``, ``min_delta``, ``best``,
    ``counter``, and ``should_stop``.
    """

    def __init__(self, patience: int, min_delta: float) -> None:
        if patience <= 0:
            raise ValueError(f"patience must be positive; got {patience}")
        if min_delta < 0.0:
            raise ValueError(
                f"min_delta must be non-negative; got {min_delta}"
            )
        self.patience = patience
        self.min_delta = min_delta
        self.best: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def update(self, value: float) -> bool:
        """Feed the next monitored value; returns ``should_stop``.

        Improvement resets the counter; otherwise it increments until
        ``patience`` is reached.
        """
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# W&B logging (optional — JSON/numpy on disk is the source of truth)

class _WandbShim:
    """No-op ``wandb`` stand-in when the package is missing or init fails.

    Lets the training loop call ``_wb.log(...)`` without branching.
    """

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


def _init_wandb(config: ModelConfig, enabled: bool):
    """Try to initialise W&B; return a (handle, run) pair or the shim on failure."""
    if not enabled:
        return _WandbShim(), None
    try:
        import wandb  # type: ignore[import-not-found]

        run = wandb.init(
            project=config.wandb_project,
            id=config.config_hash(),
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
            f"W&B disabled ({type(e).__name__}: {e}). Training will "
            f"continue; the JSON/numpy artefacts on disk are the source "
            f"of truth and are unaffected."
        )
        return _WandbShim(), None


# Seeding and deterministic torch settings

def _seed_everything(seed: int, device: str) -> None:
    """Seed all RNGs used in training; idempotent."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Strict deterministic algorithms — raise rather than silently downgrade
    torch.use_deterministic_algorithms(True)


# Training loop

@dataclass
class TrainResult:
    """Results from ``train``; CLI prints ``output_dir`` on its last line."""

    config: ModelConfig
    output_dir: Path
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    final_epoch: int
    stopped_early: bool


def _build_loaders(
    train_tensor: np.ndarray,
    val_tensor: np.ndarray,
    config: ModelConfig,
) -> tuple[DataLoader, DataLoader]:
    """Training and validation DataLoaders; train shuffles with a seeded generator."""
    train_ds = TensorDataset(
        torch.from_numpy(train_tensor.astype(np.float32))
    )
    val_ds = TensorDataset(
        torch.from_numpy(val_tensor.astype(np.float32))
    )

    gen = torch.Generator()
    gen.manual_seed(config.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=gen,
        num_workers=config.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        drop_last=False,
    )
    return train_loader, val_loader


def _epoch_pass(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    """One loader pass; trains if ``optimiser`` is given, else evaluates.

    Returns the sample-weighted mean MSE.
    """
    is_train = optimiser is not None
    model.train(mode=is_train)
    total_loss = 0.0
    total_samples = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=False)
            if is_train:
                optimiser.zero_grad(set_to_none=True)
            output = model(batch)
            loss = loss_fn(output, batch)
            if is_train:
                loss.backward()
                optimiser.step()
            n = batch.shape[0]
            total_loss += float(loss.detach().item()) * n
            total_samples += n

    return total_loss / max(total_samples, 1)


def _per_window_mse(
    model: nn.Module,
    tensor_np: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Per-row MSE for every window in ``tensor_np``; 1-D float64 array.

    Used for reconstruction errors and the sanity-check report.
    """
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


def _build_sanity_check(
    *,
    train_tensor: np.ndarray,
    val_tensor: np.ndarray,
    eval_tensor: np.ndarray,
    eval_file_indices: np.ndarray,
    train_file_indices: np.ndarray,
    val_file_indices: np.ndarray,
    train_errors: np.ndarray,
    val_errors: np.ndarray,
    model: nn.Module,
    config: ModelConfig,
    device: torch.device,
    file_200_idx: int = 200,
) -> str:
    """Build the textual sanity-check report."""
    rng = np.random.default_rng(config.seed)
    train_idx = int(rng.integers(0, train_tensor.shape[0]))
    val_idx = int(rng.integers(0, val_tensor.shape[0]))

    train_window_mse = float(train_errors[train_idx])
    val_window_mse = float(val_errors[val_idx])

    file_200_mask = (eval_file_indices == file_200_idx)
    file_200_windows = eval_tensor[file_200_mask]
    file_200_errors = _per_window_mse(
        model, file_200_windows, config.batch_size, device
    )

    train_mean = float(train_errors.mean())
    train_std = float(train_errors.std(ddof=0))
    val_mean = float(val_errors.mean())
    val_std = float(val_errors.std(ddof=0))

    def _quantile_bin(value: float) -> str:
        q = float((train_errors <= value).mean()) * 100.0
        return f"P{q:.2f}"

    if file_200_idx in train_file_indices.tolist():
        file_200_subset = "train"
    elif file_200_idx in val_file_indices.tolist():
        file_200_subset = "val"
    else:
        file_200_subset = "eval-only (not in train nor val)"

    lines: list[str] = []
    lines.append("Sanity Check Report — Deliverable 2 (model training)")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"Config hash         : {config.config_hash()}")
    lines.append(
        f"Pipeline reference  : {config.pipeline_config_hash} "
        f"({config.pipeline_run_dir})"
    )
    lines.append(f"Seed                : {config.seed}")
    lines.append("")
    lines.append("Training-set reconstruction-error distribution")
    lines.append("-" * 72)
    lines.append(f"  mean   : {train_mean:.6e}")
    lines.append(f"  std    : {train_std:.6e}")
    lines.append(f"  min    : {float(train_errors.min()):.6e}")
    lines.append(f"  max    : {float(train_errors.max()):.6e}")
    for q in (50.0, 90.0, 99.0, 99.9):
        lines.append(
            f"  P{q:5.2f} : {float(np.percentile(train_errors, q)):.6e}"
        )
    lines.append("")
    lines.append("Validation-set reconstruction-error distribution")
    lines.append("-" * 72)
    lines.append(f"  mean   : {val_mean:.6e}")
    lines.append(f"  std    : {val_std:.6e}")
    lines.append("")
    lines.append(
        f"Random training window (idx {train_idx})"
    )
    lines.append("-" * 72)
    lines.append(f"  per-window MSE : {train_window_mse:.6e}")
    lines.append(
        f"  position       : {_quantile_bin(train_window_mse)} of training"
    )
    lines.append("")
    lines.append(
        f"Random validation window (idx {val_idx})"
    )
    lines.append("-" * 72)
    lines.append(f"  per-window MSE : {val_window_mse:.6e}")
    lines.append(
        f"  position       : {_quantile_bin(val_window_mse)} of training"
    )
    lines.append("")
    lines.append(
        f"File index {file_200_idx} (EDA canonical healthy reference)"
    )
    lines.append("-" * 72)
    lines.append(f"  subset assignment : {file_200_subset}")
    lines.append(f"  n_windows         : {file_200_windows.shape[0]}")
    lines.append(f"  per-window mean   : {float(file_200_errors.mean()):.6e}")
    lines.append(f"  per-window max    : {float(file_200_errors.max()):.6e}")
    lines.append(
        f"  position of mean  : "
        f"{_quantile_bin(float(file_200_errors.mean()))} of training"
    )
    lines.append("")
    lines.append(
        "Interpretation note: file 200's reconstruction errors should sit "
        "broadly inside or near the upper tail of the training distribution "
        "(it is healthy and was not seen during training unless the random "
        "split placed it in train). A large excursion above the training "
        "P99.9 would suggest the model has not learned a stable healthy "
        "representation."
    )
    lines.append("")
    return "\n".join(lines)


def train(
    config: ModelConfig,
    *,
    enable_wandb: bool = True,
    timestamp: datetime | None = None,
) -> TrainResult:
    """Full training loop; persists artefacts and returns run metadata.

    Disk files are the source of truth.
    """
    if timestamp is None:
        timestamp = datetime.now()

    # Seed everything before touching tensors
    _seed_everything(config.seed, config.device)

    device = torch.device(config.device)

    # Load train/val tensors from Deliverable 1
    pipeline_run_dir = config.pipeline_run_dir
    train_tensor = np.load(pipeline_run_dir / "train_tensor.npy")
    val_tensor = np.load(pipeline_run_dir / "val_tensor.npy")
    eval_tensor = np.load(pipeline_run_dir / "eval_tensor.npy")
    eval_file_indices = np.load(pipeline_run_dir / "eval_file_indices.npy")
    train_file_indices = np.load(pipeline_run_dir / "train_file_indices.npy")
    val_file_indices = np.load(pipeline_run_dir / "val_file_indices.npy")

    if train_tensor.shape[1] != config.input_dim:
        raise RuntimeError(
            f"train_tensor has {train_tensor.shape[1]} bins; ModelConfig "
            f"expects {config.input_dim}."
        )

    # W&B init after seeding, before model construction
    _wb, _run = _init_wandb(config, enabled=enable_wandb)
    # Belt-and-braces: re-seed after W&B init in case its threads touched the RNG
    torch.manual_seed(config.seed)

    # Model, data loaders, loss, optimiser
    model = AutoEncoder(
        input_dim=config.input_dim,
        encoder_widths=config.encoder_widths,
        decoder_widths=config.decoder_widths,
        leaky_slope=config.leaky_slope,
        dropout=config.dropout,
    ).to(device)

    train_loader, val_loader = _build_loaders(
        train_tensor, val_tensor, config
    )

    loss_fn = nn.MSELoss(reduction="mean")
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )

    early_stopper = EarlyStopper(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
    )

    # Main training loop
    history: list[dict[str, Any]] = []
    best_state: OrderedDict | None = None
    best_epoch = 0
    best_val_loss = float("inf")
    stopped_early = False

    # Epoch 0 baseline loss (before any weight updates)
    initial_train_loss = _epoch_pass(model, train_loader, loss_fn, None, device)
    initial_val_loss = _epoch_pass(model, val_loader, loss_fn, None, device)
    history.append({
        "epoch": 0,
        "train_loss": float(initial_train_loss),
        "val_loss": float(initial_val_loss),
        "elapsed_s": 0.0,
        "lr": float(config.lr),
        "es_counter": 0,
    })
    _wb.log({
        "epoch": 0,
        "train_loss": float(initial_train_loss),
        "val_loss": float(initial_val_loss),
        "elapsed_s": 0.0,
        "lr": float(config.lr),
        "es_counter": 0,
    }, step=0)
    print(
        f"epoch 000 | train_loss={initial_train_loss:.6e} "
        f"val_loss={initial_val_loss:.6e} (baseline, no update)",
        flush=True,
    )

    monitor_name = config.early_stopping_monitor
    final_epoch = 0

    try:
        for epoch in range(1, config.max_epochs + 1):
            t0 = time.perf_counter()
            train_loss = _epoch_pass(
                model, train_loader, loss_fn, optimiser, device
            )
            val_loss = _epoch_pass(model, val_loader, loss_fn, None, device)
            elapsed = time.perf_counter() - t0

            monitored = val_loss if monitor_name == "val" else train_loss

            # Track best before early-stopper update
            if monitored < best_val_loss:
                best_val_loss = float(monitored)
                best_epoch = epoch
                best_state = OrderedDict(
                    (k, v.detach().clone().cpu())
                    for k, v in model.state_dict().items()
                )

            early_stopper.update(monitored)

            entry = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "elapsed_s": float(elapsed),
                "lr": float(optimiser.param_groups[0]["lr"]),
                "es_counter": int(early_stopper.counter),
            }
            history.append(entry)
            _wb.log(entry, step=epoch)

            print(
                f"epoch {epoch:03d} | "
                f"train_loss={train_loss:.6e} val_loss={val_loss:.6e} "
                f"es_counter={early_stopper.counter:02d}/"
                f"{config.early_stopping_patience} "
                f"elapsed={elapsed:.2f}s",
                flush=True,
            )

            final_epoch = epoch
            if early_stopper.should_stop:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best monitored value {best_val_loss:.6e} at "
                    f"epoch {best_epoch}). Restoring best weights.",
                    flush=True,
                )
                break

        # Reload best checkpoint weights
        if best_state is not None:
            model.load_state_dict(best_state)

        # Reconstruction errors on train/val (original window order)
        train_errors = _per_window_mse(
            model, train_tensor, config.batch_size, device
        )
        val_errors = _per_window_mse(
            model, val_tensor, config.batch_size, device
        )

        # sanity_check.txt
        sanity_text = _build_sanity_check(
            train_tensor=train_tensor,
            val_tensor=val_tensor,
            eval_tensor=eval_tensor,
            eval_file_indices=eval_file_indices,
            train_file_indices=train_file_indices,
            val_file_indices=val_file_indices,
            train_errors=train_errors,
            val_errors=val_errors,
            model=model,
            config=config,
            device=device,
        )

        # Write run artefacts to disk
        run_dir = Path(config.output_root) / config.run_dir_name(timestamp)
        run_dir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), run_dir / "model.pt")

        with open(run_dir / "training_history.json", "w") as fh:
            json.dump(history, fh, indent=2, sort_keys=True)

        np.savez(
            run_dir / "reconstruction_errors.npz",
            train=train_errors,
            val=val_errors,
        )

        model_config_record = _build_model_config_record(
            config=config,
            run_timestamp=timestamp,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            final_epoch=final_epoch,
            stopped_early=stopped_early,
            initial_val_loss=float(initial_val_loss),
        )
        with open(run_dir / "model_config.json", "w") as fh:
            json.dump(model_config_record, fh, indent=2, sort_keys=True)

        sanity_path = run_dir / "sanity_check.txt"
        with open(sanity_path, "w") as fh:
            fh.write(sanity_text)

        # W&B end-of-run summary
        try:
            _wb.log({
                "final/train_recon_error": _wb.Histogram(train_errors),
                "final/val_recon_error": _wb.Histogram(val_errors),
                "final/best_epoch": best_epoch,
                "final/best_val_loss": best_val_loss,
                "final/final_epoch": final_epoch,
                "final/stopped_early": int(stopped_early),
            })
            artifact = _wb.Artifact("sanity_check", type="report")
            artifact.add_file(str(sanity_path))
            _wb.log_artifact(artifact)
        except Exception as e:
            warnings.warn(f"W&B end-of-training payload skipped: {e}")

        return TrainResult(
            config=config,
            output_dir=run_dir,
            history=history,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            final_epoch=final_epoch,
            stopped_early=stopped_early,
        )
    finally:
        _wb.finish()


def _build_model_config_record(
    *,
    config: ModelConfig,
    run_timestamp: datetime,
    best_epoch: int,
    best_val_loss: float,
    final_epoch: int,
    stopped_early: bool,
    initial_val_loss: float,
) -> dict[str, Any]:
    """Dict written as ``model_config.json``."""
    return {
        "config": config.to_dict(include_paths=True),
        "config_hash": config.config_hash(),
        "pipeline_config_hash": config.pipeline_config_hash,
        "pipeline_run_dir": str(config.pipeline_run_dir),
        "wandb_run_id": config.config_hash(),
        "wandb_project": config.wandb_project,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "run_timestamp_utc": run_timestamp.astimezone(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "run_timestamp_local": run_timestamp.isoformat(timespec="seconds"),
        "training_summary": {
            "initial_val_loss": float(initial_val_loss),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "final_epoch": int(final_epoch),
            "stopped_early": bool(stopped_early),
        },
    }


# CLI

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train the IMS Test 2 autoencoder. The last stdout line is the "
            "resolved per-run output directory (parsed by the verifier)."
        )
    )
    p.add_argument(
        "--pipeline-run-dir",
        type=Path,
        default=None,
        help=(
            "Path to a Deliverable 1 run directory. If omitted, the "
            "strict single-run resolver is used: there must be exactly one "
            "run_* under chapter_1_data_pipeline/output/."
        ),
    )
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument(
        "--early-stopping-patience", type=int, default=None
    )
    p.add_argument(
        "--early-stopping-min-delta", type=float, default=None
    )
    p.add_argument(
        "--early-stopping-monitor",
        choices=("val", "train"),
        default=None,
    )
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging for this run.",
    )
    return p


def _resolve_config_from_args(args: argparse.Namespace) -> ModelConfig:
    """``ModelConfig`` from CLI args and defaults.

    Resolves ``pipeline_run_dir`` if omitted and reads ``pipeline_config_hash``
    from the pipeline run's ``config.json``.
    """
    pipeline_run_dir: Path = (
        args.pipeline_run_dir
        if args.pipeline_run_dir is not None
        else resolve_pipeline_run_dir()
    )
    pipeline_run_dir = Path(pipeline_run_dir).resolve()
    pipeline_config_hash = read_pipeline_config_hash(pipeline_run_dir)

    # Only pass CLI args that were explicitly set
    overrides: dict[str, Any] = {
        "pipeline_run_dir": pipeline_run_dir,
        "pipeline_config_hash": pipeline_config_hash,
    }
    for cli_name, field_name in [
        ("output_root", "output_root"),
        ("seed", "seed"),
        ("max_epochs", "max_epochs"),
        ("batch_size", "batch_size"),
        ("lr", "lr"),
        ("weight_decay", "weight_decay"),
        ("dropout", "dropout"),
        ("early_stopping_patience", "early_stopping_patience"),
        ("early_stopping_min_delta", "early_stopping_min_delta"),
        ("early_stopping_monitor", "early_stopping_monitor"),
        ("num_workers", "num_workers"),
        ("device", "device"),
        ("wandb_project", "wandb_project"),
    ]:
        value = getattr(args, cli_name)
        if value is not None:
            overrides[field_name] = value

    return ModelConfig(**overrides)


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config = _resolve_config_from_args(args)

    print("=" * 72, flush=True)
    print(" Autoencoder training — Deliverable 2", flush=True)
    print("=" * 72, flush=True)
    print(f"  pipeline_run_dir   : {config.pipeline_run_dir}", flush=True)
    print(
        f"  pipeline_hash      : {config.pipeline_config_hash}",
        flush=True,
    )
    print(f"  model config hash  : {config.config_hash()}", flush=True)
    print(f"  seed               : {config.seed}", flush=True)
    print(f"  device             : {config.device}", flush=True)
    print(f"  max_epochs         : {config.max_epochs}", flush=True)
    print(
        f"  wandb enabled      : {not args.no_wandb}", flush=True
    )
    print("", flush=True)

    result = train(config, enable_wandb=not args.no_wandb)

    print("", flush=True)
    print("Training complete.", flush=True)
    print(
        f"  best epoch     : {result.best_epoch}", flush=True
    )
    print(
        f"  best val loss  : {result.best_val_loss:.6e}", flush=True
    )
    print(
        f"  final epoch    : {result.final_epoch} "
        f"({'early-stopped' if result.stopped_early else 'max epochs'})",
        flush=True,
    )
    # Last stdout line is the output dir — verifier parses it
    print(str(result.output_dir), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
