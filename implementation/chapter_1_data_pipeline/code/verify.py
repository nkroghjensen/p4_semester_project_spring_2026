"""
Run the pipeline on real IMS Test 2 data and print PASS/FAIL for each check.

Seven checks: shapes, file counts, FFT bins, z-score stats, spot files,
reproducibility, pytest. Exits non-zero on any failure.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import PipelineConfig
from pipeline import (
    EXPECTED_ROWS_PER_FILE,
    PipelineResult,
    count_windows,
    fft_frequencies,
    file_to_db_windows,
    list_test2_files,
    n_bins_for,
    run_pipeline,
)


# Result object and pretty-print helper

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


# Check 1: output tensor shapes

def verify_shapes(result: PipelineResult) -> CriterionResult:
    n_bins = result.train_tensor.shape[1]
    # Expected: 452 train files * 39 = 17628, 80 val files * 39 = 3120,
    # 982 eval files * 39 = 38298. These follow from the defaults; computed
    # rather than hardcoded so a config change is reflected here.
    train_files = result.train_file_indices.size
    val_files = result.val_file_indices.size
    expected_train = train_files * 39
    expected_val = val_files * 39
    expected_eval = 982 * 39

    ok_train = result.train_tensor.shape == (expected_train, n_bins)
    ok_val = result.val_tensor.shape == (expected_val, n_bins)
    ok_eval = result.eval_tensor.shape == (expected_eval, n_bins)
    ok_n_bins = n_bins == 154
    ok_idx = result.eval_file_indices.shape == (expected_eval,)

    passed = ok_train and ok_val and ok_eval and ok_n_bins and ok_idx
    details = (
        f"train_tensor       : {result.train_tensor.shape}  (expected "
        f"({expected_train}, 154))\n"
        f"val_tensor         : {result.val_tensor.shape}  (expected "
        f"({expected_val}, 154))\n"
        f"eval_tensor        : {result.eval_tensor.shape}  (expected "
        f"({expected_eval}, 154))\n"
        f"eval_file_indices  : {result.eval_file_indices.shape}  (expected "
        f"({expected_eval},))\n"
        f"n_bins             : {n_bins}  (expected 154)"
    )
    return CriterionResult(1, "End-to-end output shapes", passed, details)


# Check 2: file count, healthy range, windows per file

def verify_file_counts(result: PipelineResult) -> CriterionResult:
    config = result.config
    n_files = len(result.filenames)
    n_healthy = config.n_healthy_files
    wins_per_file = count_windows(
        EXPECTED_ROWS_PER_FILE, config.window_size, config.overlap
    )

    ok = (
        n_files == 982
        and n_healthy == 532
        and wins_per_file == 39
    )
    details = (
        f"file count after exclusion : {n_files}  (expected 982)\n"
        f"healthy range length       : {n_healthy}  (expected 532)\n"
        f"windows per file (defaults): {wins_per_file}  (expected 39)"
    )
    return CriterionResult(2, "File counts and windows per file", ok, details)


# Check 3: FFT bin count matches ceil(3000/Δf)

def verify_bin_count_and_frequency(
    result: PipelineResult,
) -> CriterionResult:
    """Bin 153 must be below 3 kHz, bin 154 above — the ceil(3000/Δf) rule."""
    config = result.config
    n_bins = n_bins_for(config.fs, config.window_size, config.freq_max_hz)
    freqs = fft_frequencies(config.window_size, config.fs)
    bin_153_freq = float(freqs[153])
    bin_154_freq = float(freqs[154])
    ok = (
        n_bins == 154
        and bin_153_freq < 3000.0
        and bin_154_freq > 3000.0
    )
    details = (
        f"n_bins kept       : {n_bins}                  (expected 154)\n"
        f"bin 153 frequency : {bin_153_freq:.6f} Hz   (must be <  3000.0)\n"
        f"bin 154 frequency : {bin_154_freq:.6f} Hz   (must be >  3000.0)\n"
        f"bin spacing Δf    : {config.delta_f:.5f} Hz"
    )
    return CriterionResult(
        3, "Bin restriction follows ceil(3000/Δf) convention", ok, details
    )


# Check 4: z-score looks right (mean ≈ 0, std ≈ 1 per bin)

def verify_zscore_stats(result: PipelineResult) -> CriterionResult:
    mu = result.train_tensor.mean(axis=0)
    sd = result.train_tensor.std(axis=0, ddof=0)
    mean_abs_max = float(np.abs(mu).max())
    std_dev_abs_max = float(np.abs(sd - 1.0).max())
    tol = 1e-6
    ok = mean_abs_max < tol and std_dev_abs_max < tol
    details = (
        f"per-bin |mean| max     : {mean_abs_max:.3e}   (tolerance {tol:.0e})\n"
        f"per-bin |std-1| max    : {std_dev_abs_max:.3e}   "
        f"(tolerance {tol:.0e})"
    )
    return CriterionResult(
        4, "Per-bin z-score: mean ≈ 0, std ≈ 1", ok, details
    )


# Check 5: spot-check file 200 (healthy) and 900 (degraded)

def verify_sanity_files(
    result: PipelineResult,
    healthy_idx: int = 200,
    degraded_idx: int = 900,
) -> CriterionResult:
    config = result.config
    fpath_healthy = Path(config.test_dir) / result.filenames[healthy_idx]
    fpath_degraded = Path(config.test_dir) / result.filenames[degraded_idx]

    db_healthy = file_to_db_windows(fpath_healthy, config)
    db_degraded = file_to_db_windows(fpath_degraded, config)
    z_healthy = (db_healthy - result.norm_mean) / result.norm_std
    z_degraded = (db_degraded - result.norm_mean) / result.norm_std

    finite_healthy = np.all(np.isfinite(z_healthy))
    finite_degraded = np.all(np.isfinite(z_degraded))
    healthy_within_envelope = float(np.abs(z_healthy).max()) < 10.0
    healthy_max = float(np.abs(z_healthy).max())
    degraded_max = float(np.abs(z_degraded).max())
    healthy_mean = float(np.abs(z_healthy).mean())
    degraded_mean = float(np.abs(z_degraded).mean())

    ok = (
        finite_healthy
        and finite_degraded
        and healthy_within_envelope
    )
    details = (
        f"healthy (idx {healthy_idx})  -> shape {z_healthy.shape}, "
        f"finite={finite_healthy}, max|z|={healthy_max:.2f}, "
        f"mean|z|={healthy_mean:.2f}\n"
        f"degraded (idx {degraded_idx}) -> shape {z_degraded.shape}, "
        f"finite={finite_degraded}, max|z|={degraded_max:.2f}, "
        f"mean|z|={degraded_mean:.2f}\n"
        f"healthy max|z| must be < 10.0 (within the training envelope)"
    )
    return CriterionResult(
        5,
        "Sanity-check normalised vectors for files idx 200 / idx 900",
        ok,
        details,
    )


# Check 6: two runs with same config → identical output

def verify_reproducibility(
    config: PipelineConfig,
    first: PipelineResult,
) -> CriterionResult:
    """Second in-memory run must match the first bit-for-bit."""
    second = run_pipeline(config, persist=False)

    checks = {
        "train_tensor": np.array_equal(first.train_tensor, second.train_tensor),
        "val_tensor": np.array_equal(first.val_tensor, second.val_tensor),
        "eval_tensor": np.array_equal(first.eval_tensor, second.eval_tensor),
        "eval_file_indices": np.array_equal(
            first.eval_file_indices, second.eval_file_indices
        ),
        "train_file_indices": np.array_equal(
            first.train_file_indices, second.train_file_indices
        ),
        "val_file_indices": np.array_equal(
            first.val_file_indices, second.val_file_indices
        ),
        "norm_mean": np.array_equal(first.norm_mean, second.norm_mean),
        "norm_std": np.array_equal(first.norm_std, second.norm_std),
    }
    ok = all(checks.values())
    detail_lines = [
        f"{name:<22}: {'bit-identical' if eq else 'DIFFER'}"
        for name, eq in checks.items()
    ]
    return CriterionResult(
        6, "Reproducibility (two runs, same config)", ok, "\n".join(detail_lines)
    )


# Check 7: pytest suite

def verify_pytest() -> CriterionResult:
    tests_dir = Path(__file__).resolve().parent / "tests"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tests_dir), "-v",
         "--tb=short", "--no-header"],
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

def main() -> int:
    config = PipelineConfig()
    print("=" * 72)
    print(" Data Pipeline Verification — Deliverable 1")
    print("=" * 72)
    print(f"  test_dir    : {config.test_dir}")
    print(f"  output_root : {config.output_root}")
    print(f"  config hash : {config.config_hash()}")
    print()

    print("Running pipeline (first run, persisted) ...")
    first = run_pipeline(config)
    print(f"  output dir  : {first.output_dir}")
    print()

    results: list[CriterionResult] = [
        verify_shapes(first),
        verify_file_counts(first),
        verify_bin_count_and_frequency(first),
        verify_zscore_stats(first),
        verify_sanity_files(first),
        verify_reproducibility(config, first),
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
