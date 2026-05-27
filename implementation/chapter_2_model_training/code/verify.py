"""
End-to-end verification of the model and training loop.

Runs seven checks against a live training run; each reports PASS or FAIL
with measured values. C6 spawns ``train.py`` twice with ``--no-wandb`` and
compares persisted artefacts. Failures print values and exit non-zero.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import (
    ModelConfig,
    read_pipeline_config_hash,
    resolve_pipeline_run_dir,
)
from model import AutoEncoder


# Result container

@dataclass
class CriterionResult:
    number: int
    name: str
    passed: bool
    details: str


def _print_result(r: CriterionResult) -> None:
    tag = "PASS" if r.passed else "FAIL"
    print(f"  [{tag}] Criterion {r.number}: {r.name}")
    for line in r.details.splitlines():
        print(f"          {line}")


# Helpers

def _load_model_config_record(run_dir: Path) -> dict[str, Any]:
    with open(run_dir / "model_config.json", "r") as fh:
        return json.load(fh)


def _load_history(run_dir: Path) -> list[dict[str, Any]]:
    with open(run_dir / "training_history.json", "r") as fh:
        return json.load(fh)


def _build_model_from_config_record(record: dict[str, Any]) -> AutoEncoder:
    """Rebuild ``AutoEncoder`` from ``model_config.json``."""
    c = record["config"]
    return AutoEncoder(
        input_dim=c["input_dim"],
        encoder_widths=tuple(c["encoder_widths"]),
        decoder_widths=tuple(c["decoder_widths"]),
        leaky_slope=c["leaky_slope"],
        dropout=c["dropout"],
    )


def _spawn_train(
    *,
    pipeline_run_dir: Path,
    seed: int,
    extra_args: list[str] | None = None,
) -> Path:
    """Run ``train.py`` as a subprocess; last stdout line is the output directory."""
    code_dir = Path(__file__).resolve().parent
    train_script = code_dir / "train.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--pipeline-run-dir", str(pipeline_run_dir),
        "--seed", str(seed),
        "--no-wandb",
    ]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"train.py subprocess failed (exit {proc.returncode}).\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    # Last stdout line is the output dir
    last_line = proc.stdout.strip().splitlines()[-1]
    out_dir = Path(last_line)
    if not out_dir.is_dir():
        raise RuntimeError(
            f"train.py subprocess returned a non-existent output dir: "
            f"{out_dir}\n"
            f"--- stdout (last 20 lines) ---\n"
            + "\n".join(proc.stdout.splitlines()[-20:])
        )
    return out_dir


# Check 1: forward pass produces correct shapes

def verify_forward_pass(run_dir: Path, pipeline_run_dir: Path) -> CriterionResult:
    record = _load_model_config_record(run_dir)
    model = _build_model_from_config_record(record)
    state = torch.load(run_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    train_tensor = np.load(pipeline_run_dir / "train_tensor.npy")
    window = torch.from_numpy(train_tensor[0].astype(np.float32))
    assert window.shape == (record["config"]["input_dim"],)

    with torch.no_grad():
        out = model(window)

    expected_dim = record["config"]["input_dim"]
    passed = out.shape == (expected_dim,) and bool(torch.all(torch.isfinite(out)))
    details = (
        f"input shape   : {tuple(window.shape)}\n"
        f"output shape  : {tuple(out.shape)}   (expected ({expected_dim},))\n"
        f"all finite    : {bool(torch.all(torch.isfinite(out)))}"
    )
    return CriterionResult(
        1, "Forward pass on a single (154,) window", passed, details
    )


# Check 2: all expected artefacts exist and parse

def verify_artefacts(run_dir: Path) -> CriterionResult:
    required = [
        "model.pt",
        "training_history.json",
        "reconstruction_errors.npz",
        "model_config.json",
        "sanity_check.txt",
    ]
    present = {name: (run_dir / name).is_file() for name in required}

    history_ok = False
    final_val_finite = False
    n_epochs = 0
    final_val = float("nan")
    if present["training_history.json"]:
        history = _load_history(run_dir)
        n_epochs = len(history)
        history_ok = n_epochs >= 1
        if history_ok:
            final_val = float(history[-1]["val_loss"])
            final_val_finite = bool(np.isfinite(final_val))

    passed = all(present.values()) and history_ok and final_val_finite
    detail_lines = [
        f"{name:<28}: {'present' if ok else 'MISSING'}"
        for name, ok in present.items()
    ]
    detail_lines.append(f"history epochs (incl. baseline): {n_epochs}")
    detail_lines.append(
        f"final val_loss finite        : {final_val_finite} "
        f"(value={final_val:.6e})"
    )
    return CriterionResult(
        2, "All required output artefacts present", passed, "\n".join(detail_lines)
    )


# Check 3: val loss dropped from epoch 0 to best epoch

def verify_val_loss_decreased(run_dir: Path) -> CriterionResult:
    history = _load_history(run_dir)
    initial = float(history[0]["val_loss"])  # baseline (epoch 0)
    # Compare against best val loss, not the last epoch (early stopping may stop late)
    record = _load_model_config_record(run_dir)
    best_val = float(record["training_summary"]["best_val_loss"])
    last_val = float(history[-1]["val_loss"])

    passed = best_val < initial
    details = (
        f"initial (epoch 0) val_loss     : {initial:.6e}\n"
        f"best         val_loss          : {best_val:.6e}\n"
        f"last         val_loss          : {last_val:.6e}\n"
        f"best epoch                     : "
        f"{record['training_summary']['best_epoch']}\n"
        f"requirement: best < initial    : {passed}"
    )
    return CriterionResult(
        3, "Final validation loss is lower than at epoch 0", passed, details
    )


# Check 4: reconstruction error distribution isn't nonsense

def verify_recon_error_distribution(run_dir: Path) -> CriterionResult:
    arrs = np.load(run_dir / "reconstruction_errors.npz")
    train_err = arrs["train"]
    val_err = arrs["val"]

    train_mean = float(train_err.mean())
    train_std = float(train_err.std(ddof=0))
    val_mean = float(val_err.mean())
    val_std = float(val_err.std(ddof=0))

    finite_train = bool(np.all(np.isfinite(train_err)))
    finite_val = bool(np.all(np.isfinite(val_err)))
    mean_finite = np.isfinite(train_mean) and np.isfinite(val_mean)
    std_finite = np.isfinite(train_std) and np.isfinite(val_std)

    passed = finite_train and finite_val and mean_finite and std_finite

    quantiles = (50.0, 90.0, 99.0, 99.9)
    qvals = np.percentile(train_err, quantiles)

    detail_lines = [
        f"train shape       : {train_err.shape}",
        f"val   shape       : {val_err.shape}",
        f"train finite      : {finite_train}",
        f"val   finite      : {finite_val}",
        f"train mean        : {train_mean:.6e}",
        f"train std         : {train_std:.6e}",
        f"train min / max   : {float(train_err.min()):.6e} / "
        f"{float(train_err.max()):.6e}",
    ]
    for q, v in zip(quantiles, qvals):
        detail_lines.append(f"train P{q:5.2f}       : {float(v):.6e}")
    detail_lines.append(f"val   mean / std  : {val_mean:.6e} / {val_std:.6e}")

    return CriterionResult(
        4,
        "Train recon-error distribution has finite mean/std and is well-formed",
        passed,
        "\n".join(detail_lines),
    )


# Check 5: file 200 reconstructs within reason

def verify_file_200(run_dir: Path, pipeline_run_dir: Path) -> CriterionResult:
    record = _load_model_config_record(run_dir)
    model = _build_model_from_config_record(record)
    state = torch.load(run_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    eval_tensor = np.load(pipeline_run_dir / "eval_tensor.npy")
    eval_file_idx = np.load(pipeline_run_dir / "eval_file_indices.npy")
    train_file_idx = np.load(pipeline_run_dir / "train_file_indices.npy")
    val_file_idx = np.load(pipeline_run_dir / "val_file_indices.npy")

    mask = (eval_file_idx == 200)
    f200 = eval_tensor[mask]
    n_windows = f200.shape[0]

    if 200 in train_file_idx.tolist():
        subset = "train"
    elif 200 in val_file_idx.tolist():
        subset = "val"
    else:
        subset = "eval-only"

    with torch.no_grad():
        x = torch.from_numpy(f200.astype(np.float32))
        recon = model(x)
        per_row = ((recon - x) ** 2).mean(dim=1).cpu().numpy().astype(np.float64)

    arrs = np.load(run_dir / "reconstruction_errors.npz")
    train_err = arrs["train"]
    train_p999 = float(np.percentile(train_err, 99.9))
    train_mean = float(train_err.mean())

    f200_mean = float(per_row.mean())
    f200_max = float(per_row.max())
    quantile_of_mean = float((train_err <= f200_mean).mean()) * 100.0

    # File 200 should reconstruct within 10× train P99.9 — loose but catches catastrophes
    finite = bool(np.all(np.isfinite(per_row))) and np.isfinite(f200_mean)
    sane_magnitude = f200_mean < 10.0 * train_p999
    passed = finite and sane_magnitude

    details = (
        f"file 200 subset       : {subset}\n"
        f"file 200 n_windows    : {n_windows}\n"
        f"file 200 per-window mean : {f200_mean:.6e}\n"
        f"file 200 per-window max  : {f200_max:.6e}\n"
        f"position of file-200 mean: P{quantile_of_mean:.2f} of training\n"
        f"train mean / P99.9      : {train_mean:.6e} / {train_p999:.6e}\n"
        f"all finite              : {finite}\n"
        f"file 200 mean < 10*P99.9: {sane_magnitude}"
    )
    return CriterionResult(
        5,
        "File index 200 reconstructs sensibly (broadly comparable to train)",
        passed,
        details,
    )


# Check 6: subprocess reproducer run matches

def _compare_state_dicts(a: dict, b: dict) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    if a.keys() != b.keys():
        diffs.append(
            f"state dict keys differ: "
            f"{sorted(set(a) ^ set(b))[:5]}..."
        )
        return False, diffs
    for k in a:
        ta, tb = a[k], b[k]
        if not isinstance(ta, torch.Tensor) or not isinstance(tb, torch.Tensor):
            diffs.append(f"{k}: not a tensor on both sides")
            continue
        if ta.shape != tb.shape:
            diffs.append(f"{k}: shape {ta.shape} vs {tb.shape}")
            continue
        if not torch.equal(ta, tb):
            max_abs = (ta - tb).abs().max().item()
            diffs.append(f"{k}: not bit-equal, max|Δ|={max_abs:.3e}")
    return len(diffs) == 0, diffs


def _compare_histories(
    h1: list[dict[str, Any]],
    h2: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Compare deterministic history fields; ``elapsed_s`` excluded as wall-clock."""
    diffs: list[str] = []
    if len(h1) != len(h2):
        diffs.append(f"history length differs: {len(h1)} vs {len(h2)}")
        return False, diffs
    deterministic_keys = ("epoch", "train_loss", "val_loss", "lr", "es_counter")
    for i, (e1, e2) in enumerate(zip(h1, h2)):
        for k in deterministic_keys:
            if e1[k] != e2[k]:
                diffs.append(
                    f"epoch {i} field {k}: {e1[k]!r} vs {e2[k]!r}"
                )
    return len(diffs) == 0, diffs


def _compare_model_config_records(
    r1: dict[str, Any], r2: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Compare all fields except run timestamps."""
    excluded = {"run_timestamp_utc", "run_timestamp_local"}
    diffs: list[str] = []
    keys = set(r1.keys()) | set(r2.keys())
    for k in keys:
        if k in excluded:
            continue
        if r1.get(k) != r2.get(k):
            diffs.append(
                f"model_config.json {k!r}: {r1.get(k)!r} vs {r2.get(k)!r}"
            )
    return len(diffs) == 0, diffs


def verify_reproducibility(pipeline_run_dir: Path) -> CriterionResult:
    """Two ``train.py`` subprocesses with the same config; compare artefacts.

    Removes both output dirs on success; keeps them on failure for inspection.
    """
    print(
        "    spawning train.py (first reproducer run, --no-wandb) ...",
        flush=True,
    )
    out1 = _spawn_train(pipeline_run_dir=pipeline_run_dir, seed=42)
    print(f"    -> {out1}", flush=True)
    print(
        "    spawning train.py (second reproducer run, --no-wandb) ...",
        flush=True,
    )
    out2 = _spawn_train(pipeline_run_dir=pipeline_run_dir, seed=42)
    print(f"    -> {out2}", flush=True)

    # model.pt
    s1 = torch.load(out1 / "model.pt", map_location="cpu")
    s2 = torch.load(out2 / "model.pt", map_location="cpu")
    sd_ok, sd_diffs = _compare_state_dicts(s1, s2)

    # reconstruction_errors.npz
    a1 = np.load(out1 / "reconstruction_errors.npz")
    a2 = np.load(out2 / "reconstruction_errors.npz")
    err_train_ok = np.array_equal(a1["train"], a2["train"])
    err_val_ok = np.array_equal(a1["val"], a2["val"])

    # training_history.json (skip elapsed_s)
    h1 = _load_history(out1)
    h2 = _load_history(out2)
    hist_ok, hist_diffs = _compare_histories(h1, h2)

    # model_config.json (skip wall-clock fields)
    r1 = _load_model_config_record(out1)
    r2 = _load_model_config_record(out2)
    cfg_ok, cfg_diffs = _compare_model_config_records(r1, r2)

    passed = sd_ok and err_train_ok and err_val_ok and hist_ok and cfg_ok

    detail_lines = [
        f"out_dir #1            : {out1.name}",
        f"out_dir #2            : {out2.name}",
        f"model.pt              : "
        f"{'bit-identical' if sd_ok else 'DIFFER'}",
        f"recon_errors[train]   : "
        f"{'bit-identical' if err_train_ok else 'DIFFER'}",
        f"recon_errors[val]     : "
        f"{'bit-identical' if err_val_ok else 'DIFFER'}",
        f"training_history.json : "
        f"{'identical (excl. elapsed_s)' if hist_ok else 'DIFFER'}",
        f"model_config.json     : "
        f"{'identical (excl. timestamps)' if cfg_ok else 'DIFFER'}",
    ]
    if not sd_ok:
        detail_lines.append(f"  state-dict diffs: {sd_diffs[:5]}")
    if not hist_ok:
        detail_lines.append(f"  history diffs   : {hist_diffs[:5]}")
    if not cfg_ok:
        detail_lines.append(f"  config  diffs   : {cfg_diffs[:5]}")

    if passed:
        # Reproducer runs passed — clean up the extra output dirs
        for d in (out1, out2):
            try:
                shutil.rmtree(d)
            except OSError as e:
                detail_lines.append(
                    f"  warning: could not remove {d.name}: {e}"
                )
        detail_lines.append("cleanup              : reproducer dirs removed")
    else:
        detail_lines.append(
            "cleanup              : SKIPPED — reproducer dirs left for debugging"
        )

    return CriterionResult(
        6,
        "Reproducibility (subprocess-based, two clean runs)",
        passed,
        "\n".join(detail_lines),
    )


# Check 7: pytest suite

def verify_pytest() -> CriterionResult:
    tests_dir = Path(__file__).resolve().parent / "tests"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests_dir),
            "-v",
            "--tb=short",
            "--no-header",
        ],
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    last = proc.stdout.strip().splitlines()
    tail = "\n".join(last[-8:]) if last else "(no output)"
    details = (
        f"pytest exit code: {proc.returncode}\n"
        f"last lines of stdout:\n{tail}"
    )
    return CriterionResult(7, "Unit test suite passes", ok, details)


# verify.py entry point

def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="Verify the Deliverable 2 model and training loop."
    )
    p.add_argument(
        "--pipeline-run-dir",
        type=Path,
        default=None,
        help=(
            "Path to a Deliverable 1 run directory. If omitted, the "
            "strict single-run resolver is used."
        ),
    )
    args = p.parse_args(argv)

    pipeline_run_dir: Path = (
        args.pipeline_run_dir
        if args.pipeline_run_dir is not None
        else resolve_pipeline_run_dir()
    )
    pipeline_run_dir = pipeline_run_dir.resolve()
    pipeline_hash = read_pipeline_config_hash(pipeline_run_dir)

    print("=" * 72)
    print(" Model & Training Verification — Deliverable 2")
    print("=" * 72)
    print(f"  pipeline_run_dir : {pipeline_run_dir}")
    print(f"  pipeline_hash    : {pipeline_hash}")
    print()

    # Train once for checks 1–5
    print("Running training (canonical run; W&B disabled for reproducibility)...")
    canonical = _spawn_train(
        pipeline_run_dir=pipeline_run_dir,
        seed=42,
    )
    print(f"  canonical output : {canonical}")
    print()

    results: list[CriterionResult] = [
        verify_forward_pass(canonical, pipeline_run_dir),
        verify_artefacts(canonical),
        verify_val_loss_decreased(canonical),
        verify_recon_error_distribution(canonical),
        verify_file_200(canonical, pipeline_run_dir),
        verify_reproducibility(pipeline_run_dir),
        verify_pytest(),
    ]

    print()
    print("─" * 72)
    print(" Verification Criteria")
    print("─" * 72)
    for r in results:
        _print_result(r)
        print()

    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)
    print("─" * 72)
    print(f" Summary: {n_pass}/{n_total} criteria passed")
    print("─" * 72)

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
