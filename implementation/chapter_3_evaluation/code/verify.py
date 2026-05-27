"""End-to-end verification of evaluation and detection runs."""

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
    EvalConfig,
    read_model_config_record,
    read_pipeline_config_hash,
    resolve_model_run_dir,
)
from evaluate import _load_model, _per_window_mse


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

def _spawn_evaluate(
    *,
    model_run_dir: Path,
    extra_args: list[str] | None = None,
) -> Path:
    """Subprocess evaluate.py; return output dir from its last stdout line."""
    code_dir = Path(__file__).resolve().parent
    evaluate_script = code_dir / "evaluate.py"
    cmd = [
        sys.executable,
        str(evaluate_script),
        "--model-run-dir", str(model_run_dir),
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
            f"evaluate.py subprocess failed (exit {proc.returncode}).\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    last_line = proc.stdout.strip().splitlines()[-1]
    out_dir = Path(last_line)
    if not out_dir.is_dir():
        raise RuntimeError(
            f"evaluate.py subprocess returned a non-existent output dir: "
            f"{out_dir}\n"
            f"--- stdout (last 20 lines) ---\n"
            + "\n".join(proc.stdout.splitlines()[-20:])
        )
    return out_dir


# Check 1: eval reproduces Deliverable 2 train reconstruction errors

def verify_train_error_reproduction(
    run_dir: Path, model_run_dir: Path, pipeline_run_dir: Path
) -> CriterionResult:
    """Re-run train_tensor inference and match reconstruction_errors.npz['train'].

    Uses np.allclose(atol=1e-6) against chapter 2 persisted train errors."""
    device = torch.device("cpu")
    model = _load_model(model_run_dir, device)
    train_tensor = np.load(pipeline_run_dir / "train_tensor.npy")
    saved = np.load(model_run_dir / "reconstruction_errors.npz")["train"]
    record = read_model_config_record(model_run_dir)
    batch_size = int(record["config"]["batch_size"])

    fresh = _per_window_mse(model, train_tensor, batch_size, device)

    close = bool(np.allclose(fresh, saved, atol=1e-6))
    max_abs = float(np.abs(fresh - saved).max())
    max_rel = float(
        np.abs(fresh - saved).max() / max(1e-12, float(np.abs(saved).max()))
    )

    details = (
        f"saved shape           : {saved.shape}\n"
        f"fresh shape           : {fresh.shape}\n"
        f"max |fresh - saved|   : {max_abs:.3e}\n"
        f"max relative          : {max_rel:.3e}\n"
        f"np.allclose(atol=1e-6): {close}"
    )
    return CriterionResult(
        1, "Model reproduces Deliverable 2 training errors", close, details
    )


# Check 2: eval output shapes

def verify_eval_shapes(run_dir: Path) -> CriterionResult:
    window_errors = np.load(run_dir / "eval_window_errors.npy")
    file_errors = np.load(run_dir / "eval_file_errors.npz")

    wnd_shape_ok = window_errors.shape == (38298,)
    wnd_finite = bool(np.all(np.isfinite(window_errors)))
    file_indices = file_errors["file_indices"]
    mean_arr = file_errors["mean"]
    file_shape_ok = mean_arr.shape == (982,) and file_indices.shape == (982,)
    file_finite = bool(np.all(np.isfinite(mean_arr)))

    passed = wnd_shape_ok and wnd_finite and file_shape_ok and file_finite
    details = (
        f"eval_window_errors shape       : {window_errors.shape}  "
        f"(expected (38298,))\n"
        f"eval_window_errors all finite  : {wnd_finite}\n"
        f"eval_file_errors['mean'] shape : {mean_arr.shape}  "
        f"(expected (982,))\n"
        f"eval_file_errors['mean'] finite: {file_finite}\n"
        f"file_indices spans 0..max      : {int(file_indices.min())}..{int(file_indices.max())}"
    )
    return CriterionResult(
        2, "Eval shapes and finiteness", passed, details
    )


# Check 3: pipeline config hash matches

def verify_hash_cross_reference(
    run_dir: Path, model_run_dir: Path, pipeline_run_dir: Path
) -> CriterionResult:
    model_record = read_model_config_record(model_run_dir)
    model_recorded = str(model_record["pipeline_config_hash"])
    pipeline_actual = read_pipeline_config_hash(pipeline_run_dir)

    passed = model_recorded == pipeline_actual
    details = (
        f"model run pipeline_config_hash (recorded): {model_recorded}\n"
        f"pipeline run config_hash       (on disk) : {pipeline_actual}\n"
        f"match                                     : {passed}\n"
        f"override flag was not used (default behaviour). A mismatch "
        f"would have raised inside evaluate.py before reaching here."
    )
    return CriterionResult(
        3, "Pipeline config hash cross-reference", passed, details
    )


# Check 4: threshold is finite and positive (+ print diagnostic stats)

def verify_threshold_finite(
    run_dir: Path, model_run_dir: Path
) -> CriterionResult:
    result = json.loads((run_dir / "detection_result.json").read_text())
    threshold = float(result["threshold_value"])
    finite = bool(np.isfinite(threshold))
    positive = threshold > 0.0
    passed = finite and positive

    train_pw = result["train_per_window_stats"]
    train_pf = result["train_per_file_stats"]
    calib_unit = result.get("threshold_calibration_unit", "per_window")
    if calib_unit == "per_file":
        calib_note = (
            "(The threshold is calibrated on the per-file mean training "
            "distribution and applied to per-file mean evaluation "
            "values: the canonical post-correction design that matches "
            "the calibration distribution to the application "
            "distribution. The per-window distribution is reported as a "
            "diagnostic only.)"
        )
    else:
        calib_note = (
            "(The threshold is calibrated on the per-window training "
            "distribution but applied to per-file mean evaluation "
            "values: the original pre-correction design. The "
            "per-file mean distribution is reported below to make the "
            "calibration-application narrowing visible.)"
        )

    details = (
        f"methodology         : {result['threshold_methodology']}\n"
        f"calibration unit    : {calib_unit}\n"
        f"calibration n       : {result.get('threshold_calibration_n')}\n"
        f"threshold value     : {threshold:.6e}\n"
        f"threshold finite    : {finite}\n"
        f"threshold positive  : {positive}\n"
        f"\n"
        f"Training per-window distribution (n={train_pw['n']}):\n"
        f"  mean   : {train_pw['mean']:.6e}\n"
        f"  std    : {train_pw['std']:.6e}\n"
        f"  P50    : {train_pw['P50']:.6e}\n"
        f"  P90    : {train_pw['P90']:.6e}\n"
        f"  P99    : {train_pw['P99']:.6e}\n"
        f"  P99.5  : {train_pw['P99.5']:.6e}\n"
        f"  P99.9  : {train_pw['P99.9']:.6e}\n"
        f"\n"
        f"Training per-file mean distribution (n={train_pf['n']}):\n"
        f"  mean   : {train_pf['mean']:.6e}\n"
        f"  std    : {train_pf['std']:.6e}\n"
        f"  min    : {train_pf['min']:.6e}\n"
        f"  max    : {train_pf['max']:.6e}\n"
        f"  P50    : {train_pf['P50']:.6e}\n"
        f"  P90    : {train_pf['P90']:.6e}\n"
        f"  P99    : {train_pf['P99']:.6e}\n"
        f"\n"
        f"{calib_note}"
    )
    return CriterionResult(
        4,
        "Threshold finite/positive with per-window AND per-file diagnostics",
        passed,
        details,
    )


# Check 5: detection result recorded in JSON

def verify_detection_result(run_dir: Path) -> CriterionResult:
    """Check detection_result.json exists with all required fields recorded."""
    path = run_dir / "detection_result.json"
    if not path.is_file():
        return CriterionResult(
            5, "Detection result recorded", False,
            f"detection_result.json not found at {path}"
        )
    record = json.loads(path.read_text())
    required = (
        "threshold_methodology",
        "threshold_value",
        "sustained_exceedance_n",
        "detection_file_index",
        "deviation_from_target",
        "target_window_min",
        "target_window_max",
        "detection_within_target_window",
        "false_alarms_in_healthy_region",
        "sensitivity_table",
    )
    missing = [k for k in required if k not in record]
    passed = len(missing) == 0

    detail_lines = [
        f"file                                  : {path.name}",
        f"missing fields                        : "
        f"{missing if missing else 'none'}",
        f"methodology                           : "
        f"{record.get('threshold_methodology')}",
        f"threshold value                       : "
        f"{record.get('threshold_value'):.6e}",
        f"sustained_exceedance_n                : "
        f"{record.get('sustained_exceedance_n')}",
        f"detection file index                  : "
        f"{record.get('detection_file_index')}",
        f"deviation from target                 : "
        f"{record.get('deviation_from_target')}",
        f"target window (file 532 +/- 30)       : "
        f"[{record.get('target_window_min')}, "
        f"{record.get('target_window_max')}]",
        f"detection within target window        : "
        f"{record.get('detection_within_target_window')}",
        f"false alarms in healthy region (0-531): "
        f"{record.get('false_alarms_in_healthy_region')}",
        f"sensitivity table rows                : "
        f"{len(record.get('sensitivity_table', []))}",
        f"selection status                      : "
        f"{record.get('selection_status')}",
        f"",
        f"Note: C5 passes if detection_result.json is complete — not "
        f"because detection hit file 532 +/- 30. The point is an "
        f"honest recorded result.",
    ]
    return CriterionResult(
        5, "Detection result recorded", passed, "\n".join(detail_lines)
    )


# Check 6: PNG exists and isn't tiny/corrupt

def verify_png(run_dir: Path) -> CriterionResult:
    png = run_dir / "detection_plot.png"
    if not png.is_file():
        return CriterionResult(
            6, "Detection plot PNG produced", False,
            f"{png} does not exist"
        )
    size = png.stat().st_size
    # Under 50 KB probably means matplotlib wrote an empty/broken file
    passed = size >= 50_000
    details = (
        f"path           : {png.name}\n"
        f"size on disk   : {size} bytes ({size / 1024:.1f} KB)\n"
        f"size >= 50 KB  : {passed}"
    )
    return CriterionResult(
        6, "Detection plot PNG produced", passed, details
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


# Check 8: subprocess reproducer run matches

def _compare_npz(p1: Path, p2: Path) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    a = np.load(p1)
    b = np.load(p2)
    keys = set(a.files) | set(b.files)
    if set(a.files) != set(b.files):
        diffs.append(f"{p1.name} keys differ: {sorted(set(a.files) ^ set(b.files))}")
        return False, diffs
    for k in keys:
        if not np.array_equal(a[k], b[k]):
            diffs.append(
                f"{p1.name}['{k}'] differs: "
                f"max|delta|={float(np.abs(a[k] - b[k]).max()):.3e}"
            )
    return len(diffs) == 0, diffs


def _compare_json_excluding(
    p1: Path, p2: Path, excluded_keys: set[str]
) -> tuple[bool, list[str]]:
    r1 = json.loads(p1.read_text())
    r2 = json.loads(p2.read_text())
    diffs: list[str] = []
    keys = set(r1.keys()) | set(r2.keys())
    for k in keys:
        if k in excluded_keys:
            continue
        if r1.get(k) != r2.get(k):
            diffs.append(f"{p1.name} key {k!r} differs")
    return len(diffs) == 0, diffs


def verify_reproducibility(model_run_dir: Path) -> CriterionResult:
    """Two subprocess evaluate runs; compare numpy/JSON artefacts bit-for-bit.

    PNG presence and size only (metadata timestamps differ). Timestamps
    excluded from eval_config.json comparison."""
    print(
        "    spawning evaluate.py (first reproducer run, --no-wandb) ...",
        flush=True,
    )
    out1 = _spawn_evaluate(model_run_dir=model_run_dir)
    print(f"    -> {out1}", flush=True)
    print(
        "    spawning evaluate.py (second reproducer run, --no-wandb) ...",
        flush=True,
    )
    out2 = _spawn_evaluate(model_run_dir=model_run_dir)
    print(f"    -> {out2}", flush=True)

    diffs_summary: list[str] = []

    # eval_window_errors.npy
    wnd_ok = np.array_equal(
        np.load(out1 / "eval_window_errors.npy"),
        np.load(out2 / "eval_window_errors.npy"),
    )

    # eval_file_errors.npz (all arrays)
    file_ok, file_diffs = _compare_npz(
        out1 / "eval_file_errors.npz",
        out2 / "eval_file_errors.npz",
    )
    diffs_summary.extend(file_diffs)

    # detection_result.json (ignore wall-clock fields)
    det_ok, det_diffs = _compare_json_excluding(
        out1 / "detection_result.json",
        out2 / "detection_result.json",
        excluded_keys=set(),
    )
    diffs_summary.extend(det_diffs)

    # eval_config.json (ignore wall-clock fields)
    cfg_ok, cfg_diffs = _compare_json_excluding(
        out1 / "eval_config.json",
        out2 / "eval_config.json",
        excluded_keys={"run_timestamp_utc", "run_timestamp_local"},
    )
    diffs_summary.extend(cfg_diffs)

    # PNG present and reasonable size on both runs
    png_ok = (
        (out1 / "detection_plot.png").is_file()
        and (out1 / "detection_plot.png").stat().st_size >= 50_000
        and (out2 / "detection_plot.png").is_file()
        and (out2 / "detection_plot.png").stat().st_size >= 50_000
    )

    passed = wnd_ok and file_ok and det_ok and cfg_ok and png_ok

    detail_lines = [
        f"out_dir #1                       : {out1.name}",
        f"out_dir #2                       : {out2.name}",
        f"eval_window_errors.npy           : "
        f"{'bit-identical' if wnd_ok else 'DIFFER'}",
        f"eval_file_errors.npz             : "
        f"{'bit-identical' if file_ok else 'DIFFER'}",
        f"detection_result.json            : "
        f"{'identical' if det_ok else 'DIFFER'}",
        f"eval_config.json                 : "
        f"{'identical (excl. timestamps)' if cfg_ok else 'DIFFER'}",
        f"detection_plot.png               : "
        f"{'present & sized on both sides (not bit-checked)' if png_ok else 'MISSING'}",
    ]
    if diffs_summary:
        detail_lines.append(f"  diffs: {diffs_summary[:5]}")

    if passed:
        for d in (out1, out2):
            try:
                shutil.rmtree(d)
            except OSError as e:
                detail_lines.append(
                    f"  warning: could not remove {d.name}: {e}"
                )
        detail_lines.append(
            "cleanup                          : reproducer dirs removed"
        )
    else:
        detail_lines.append(
            "cleanup                          : SKIPPED — reproducer dirs left for debugging"
        )

    return CriterionResult(
        8,
        "Reproducibility (subprocess-based, two clean runs)",
        passed,
        "\n".join(detail_lines),
    )


# verify.py entry point

def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="Verify the Deliverable 3 evaluation and detection."
    )
    p.add_argument(
        "--model-run-dir",
        type=Path,
        default=None,
        help=(
            "Path to a Deliverable 2 run directory. If omitted, the "
            "strict single-run resolver is used."
        ),
    )
    args = p.parse_args(argv)

    model_run_dir: Path = (
        args.model_run_dir
        if args.model_run_dir is not None
        else resolve_model_run_dir()
    )
    model_run_dir = model_run_dir.resolve()
    model_record = read_model_config_record(model_run_dir)
    pipeline_run_dir = Path(model_record["pipeline_run_dir"]).resolve()

    print("=" * 72)
    print(" Evaluation & Detection Verification — Deliverable 3")
    print("=" * 72)
    print(f"  model_run_dir    : {model_run_dir}")
    print(f"  pipeline_run_dir : {pipeline_run_dir}")
    print(f"  model_config_hash    : {model_record['config_hash']}")
    print(f"  pipeline_config_hash : {model_record['pipeline_config_hash']}")
    print()

    # Run once for checks 1–6
    print("Running evaluation (canonical run; W&B disabled for reproducibility)...")
    canonical = _spawn_evaluate(model_run_dir=model_run_dir)
    print(f"  canonical output : {canonical}")
    print()

    results: list[CriterionResult] = [
        verify_train_error_reproduction(
            canonical, model_run_dir, pipeline_run_dir
        ),
        verify_eval_shapes(canonical),
        verify_hash_cross_reference(
            canonical, model_run_dir, pipeline_run_dir
        ),
        verify_threshold_finite(canonical, model_run_dir),
        verify_detection_result(canonical),
        verify_png(canonical),
        verify_pytest(),
        verify_reproducibility(model_run_dir),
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
