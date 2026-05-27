"""
IMS Test 2 data pipeline — load raw files, window, FFT, normalise.

Each step is a plain function; ``run_pipeline`` wires them together.
No model, plotting, or threshold logic here.

Takes a ``PipelineConfig`` and returns normalised train/val/eval tensors
(N×154), eval file indices, per-bin z-score params, and writes everything
to ``output/run_{date}_{time}_{hash}/``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.fft import rfft, rfftfreq

from config import PipelineConfig

# Hard constants for IMS Test 2 file layout
N_CHANNELS_TEST2 = 4
EXPECTED_ROWS_PER_FILE = 20_480


# Load files and zero-centre

def list_test2_files(
    test_dir: Path,
    excluded_files: Iterable[str],
    expected_count: int,
) -> list[str]:
    """Sorted Test 2 filenames after dropping ``excluded_files``.

    Lexicographic sort on the timestamp names equals chronological order.
    Raises FileNotFoundError if ``test_dir`` is missing, RuntimeError if
    the count after exclusion is not ``expected_count``.
    """
    test_dir = Path(test_dir)
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test 2 directory not found: {test_dir}")

    all_files = sorted(os.listdir(test_dir))
    excluded_set = set(excluded_files)
    kept = [f for f in all_files if f not in excluded_set]

    if len(kept) != expected_count:
        raise RuntimeError(
            f"File count after exclusion does not match expectation: "
            f"expected {expected_count}, got {len(kept)} "
            f"(found {len(all_files)} total before exclusion, "
            f"removed {len(all_files) - len(kept)})"
        )

    return kept


def load_bearing_signal(
    filepath: Path,
    bearing_col: int,
    n_channels: int = N_CHANNELS_TEST2,
    expected_rows: int = EXPECTED_ROWS_PER_FILE,
) -> np.ndarray:
    """Load one IMS file and return bearing column ``bearing_col`` as float64.

    Tab-separated ASCII, no header; falls back to whitespace split if needed.
    Raises RuntimeError if row count is not ``expected_rows``.
    """
    rows: list[float] = []
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != n_channels:
                parts = line.split()
            rows.append(float(parts[bearing_col]))

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"File {filepath} has {len(rows)} rows, expected {expected_rows}"
        )

    return np.asarray(rows, dtype=np.float64)


def zero_center(signal: np.ndarray) -> np.ndarray:
    """Subtract the mean — DC offset removal."""
    return signal - signal.mean()


# Windowing + Hanning taper

def count_windows(
    n_samples: int,
    window_size: int,
    overlap: float,
) -> int:
    """How many full windows fit in ``n_samples`` at this overlap.

    Partial tail windows don't count. Raises ValueError if stride <= 0.
    """
    if n_samples < window_size:
        return 0
    stride = int(window_size * (1.0 - overlap))
    if stride <= 0:
        raise ValueError(
            f"stride must be positive (window_size={window_size}, "
            f"overlap={overlap})"
        )
    return (n_samples - window_size) // stride + 1


def segment(
    signal: np.ndarray,
    window_size: int,
    overlap: float,
) -> np.ndarray:
    """Cut ``signal`` into overlapping windows, shape ``(n_windows, window_size)``."""
    stride = int(window_size * (1.0 - overlap))
    n_win = count_windows(len(signal), window_size, overlap)
    if n_win == 0:
        return np.empty((0, window_size), dtype=signal.dtype)

    # Sliding view of every possible start, then take every stride'th one.
    view = np.lib.stride_tricks.sliding_window_view(signal, window_size)
    selected = view[::stride][:n_win]
    return np.ascontiguousarray(selected)


def apply_hanning_to_segments(segments: np.ndarray) -> np.ndarray:
    """Apply a Hanning taper to each window row."""
    if segments.shape[0] == 0:
        return segments
    window = np.hanning(segments.shape[1])
    return segments * window


# FFT magnitude, truncate to 3 kHz

def compute_fft_magnitude(
    windowed_segments: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """RFFT magnitude per window, Hanning amplitude-corrected.

    Returns shape ``(n_windows, window_size // 2 + 1)``.
    """
    if windowed_segments.shape[0] == 0:
        return np.empty(
            (0, window_size // 2 + 1),
            dtype=np.float64,
        )
    spectrum = rfft(windowed_segments, axis=-1)
    hann_sum = float(np.sum(np.hanning(window_size)))
    return np.abs(spectrum) * (2.0 / hann_sum)


def fft_frequencies(window_size: int, fs: float) -> np.ndarray:
    """Frequency axis for an rfft of ``window_size`` samples at ``fs`` Hz."""
    return rfftfreq(window_size, d=1.0 / fs)


def n_bins_for(fs: float, window_size: int, freq_max_hz: float) -> int:
    """Number of bins to keep below ``freq_max_hz`` — ``ceil(freq_max / Δf)``."""
    delta_f = fs / window_size
    return int(math.ceil(freq_max_hz / delta_f))


def truncate_bins(mags: np.ndarray, n_bins: int) -> np.ndarray:
    """Truncate to the first ``n_bins`` frequency columns."""
    return mags[..., :n_bins]


def to_db(mags: np.ndarray, epsilon: float) -> np.ndarray:
    """Linear magnitudes to dB: ``20 * log10(mag + epsilon)``."""
    return 20.0 * np.log10(mags + epsilon)


# Assemble one file's windows into a matrix

def file_to_db_windows(
    filepath: Path,
    config: PipelineConfig,
) -> np.ndarray:
    """Load one file through windowing, FFT, and dB scale — not yet z-scored."""
    sig = load_bearing_signal(filepath, config.bearing_col)
    sig = zero_center(sig)
    segs = segment(sig, config.window_size, config.overlap)
    segs = apply_hanning_to_segments(segs)
    mags = compute_fft_magnitude(segs, config.window_size)
    n_bins = n_bins_for(config.fs, config.window_size, config.freq_max_hz)
    mags = truncate_bins(mags, n_bins)
    return to_db(mags, config.epsilon)


# Z-score normalisation

def compute_zscore_params(db_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin mean and std over training windows (shape n_bins each).

    Pass dB-scaled train data, shape ``(n_train_windows, n_bins)``.
    Raises ValueError if input is not 2-D.
    """
    if db_train.ndim != 2:
        raise ValueError(
            f"db_train must be 2-D; got shape {db_train.shape}"
        )
    mean = db_train.mean(axis=0)
    std = db_train.std(axis=0, ddof=0)
    return mean, std


def apply_zscore(
    db: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Z-score each bin: ``(db - mean) / std``. Raises ValueError on zero std."""
    if np.any(std == 0):
        raise ValueError(
            "Zero standard deviation encountered in z-score normalisation; "
            "at least one frequency bin has no variation across the training "
            "set. Pipeline cannot proceed without this being investigated."
        )
    return (db - mean) / std


def invert_zscore(
    z: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Undo z-score — back to dB magnitudes."""
    return z * std + mean


# Train/val split (by file, not by window)

def split_files(
    healthy_file_indices: np.ndarray,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split healthy file indices into train and val, both sorted.

    File-stratified: all windows from one file stay together. Uses
    ``np.random.default_rng(seed)`` — never touches the global RNG.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(healthy_file_indices)
    n_val = round(len(healthy_file_indices) * val_fraction)
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    return train_idx, val_idx


# run_pipeline() — ties it all together

@dataclass
class PipelineResult:
    """Everything one ``run_pipeline`` call produces."""

    config: PipelineConfig
    output_dir: Path
    train_tensor: np.ndarray            # (N_train_windows, n_bins)
    val_tensor: np.ndarray              # (N_val_windows, n_bins)
    eval_tensor: np.ndarray             # (N_eval_windows, n_bins)
    eval_file_indices: np.ndarray       # (N_eval_windows,) int32
    train_file_indices: np.ndarray      # (N_train_files,) int32
    val_file_indices: np.ndarray        # (N_val_files,) int32
    norm_mean: np.ndarray               # (n_bins,)
    norm_std: np.ndarray                # (n_bins,)
    filenames: list[str]                # sorted, post-exclusion (length 982)


def _persist_run(result: PipelineResult, run_timestamp: datetime) -> None:
    """Save tensors, norm params, and config.json to ``result.output_dir``."""
    od = result.output_dir
    od.mkdir(parents=True, exist_ok=True)

    np.save(od / "train_tensor.npy", result.train_tensor)
    np.save(od / "val_tensor.npy", result.val_tensor)
    np.save(od / "eval_tensor.npy", result.eval_tensor)
    np.save(od / "eval_file_indices.npy",
            result.eval_file_indices.astype(np.int32))
    np.save(od / "train_file_indices.npy",
            result.train_file_indices.astype(np.int32))
    np.save(od / "val_file_indices.npy",
            result.val_file_indices.astype(np.int32))
    np.savez(
        od / "norm_params.npz",
        mean=result.norm_mean,
        std=result.norm_std,
    )

    # Write config.json
    record = {
        "config": result.config.to_dict(include_paths=True),
        "config_hash": result.config.config_hash(),
        "run_timestamp_utc": run_timestamp.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "run_timestamp_local": run_timestamp.isoformat(timespec="seconds"),
        "shapes": {
            "train_tensor": list(result.train_tensor.shape),
            "val_tensor": list(result.val_tensor.shape),
            "eval_tensor": list(result.eval_tensor.shape),
            "eval_file_indices": list(result.eval_file_indices.shape),
            "norm_mean": list(result.norm_mean.shape),
            "norm_std": list(result.norm_std.shape),
        },
        "split": {
            "n_train_files": int(result.train_file_indices.size),
            "n_val_files": int(result.val_file_indices.size),
            "n_train_windows": int(result.train_tensor.shape[0]),
            "n_val_windows": int(result.val_tensor.shape[0]),
            "n_eval_windows": int(result.eval_tensor.shape[0]),
        },
        "filenames_post_exclusion": result.filenames,
    }
    with open(od / "config.json", "w") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)


def run_pipeline(
    config: PipelineConfig,
    *,
    timestamp: datetime | None = None,
    persist: bool = True,
) -> PipelineResult:
    """Run the full pipeline on ``config.test_dir``.

    Optional ``timestamp`` for the output folder name (handy in tests).
    Set ``persist=False`` to skip writing to disk — used when comparing
    two in-memory runs for reproducibility.
    """
    if timestamp is None:
        timestamp = datetime.now()

    # File discovery and range check
    filenames = list_test2_files(
        config.test_dir, config.excluded_files, config.expected_file_count
    )

    if config.healthy_end >= len(filenames):
        raise ValueError(
            f"healthy_end={config.healthy_end} exceeds file count "
            f"{len(filenames)}"
        )
    if config.eval_end >= len(filenames):
        raise ValueError(
            f"eval_end={config.eval_end} exceeds file count {len(filenames)}"
        )

    n_bins = n_bins_for(config.fs, config.window_size, config.freq_max_hz)
    expected_windows_per_file = count_windows(
        EXPECTED_ROWS_PER_FILE, config.window_size, config.overlap
    )

    # Preprocess healthy files (steps 1–6), cache for split + z-score
    healthy_indices = np.arange(config.healthy_start, config.healthy_end + 1)
    healthy_db: dict[int, np.ndarray] = {}
    for file_idx in healthy_indices:
        fpath = Path(config.test_dir) / filenames[int(file_idx)]
        windows = file_to_db_windows(fpath, config)
        if windows.shape != (expected_windows_per_file, n_bins):
            raise RuntimeError(
                f"Unexpected window tensor shape {windows.shape} for "
                f"file {fpath.name} (expected "
                f"({expected_windows_per_file}, {n_bins}))"
            )
        healthy_db[int(file_idx)] = windows

    # Train/val split by file
    train_file_idx, val_file_idx = split_files(
        healthy_indices, config.val_fraction, config.seed
    )

    train_db = np.vstack([healthy_db[int(i)] for i in train_file_idx])
    val_db = np.vstack([healthy_db[int(i)] for i in val_file_idx])

    # Z-score from training windows only
    mean, std = compute_zscore_params(train_db)
    train_z = apply_zscore(train_db, mean, std)
    val_z = apply_zscore(val_db, mean, std)

    # Eval tensor — full range, normalised with train stats
    eval_indices = np.arange(config.eval_start, config.eval_end + 1)
    eval_z_list: list[np.ndarray] = []
    eval_file_idx_list: list[np.ndarray] = []
    for file_idx in eval_indices:
        i = int(file_idx)
        if i in healthy_db:
            db = healthy_db[i]
        else:
            fpath = Path(config.test_dir) / filenames[i]
            db = file_to_db_windows(fpath, config)
        z = apply_zscore(db, mean, std)
        eval_z_list.append(z)
        eval_file_idx_list.append(np.full(z.shape[0], i, dtype=np.int32))

    eval_z = np.vstack(eval_z_list)
    eval_file_indices_array = np.concatenate(eval_file_idx_list)

    output_dir = Path(config.output_root) / config.run_dir_name(timestamp)

    result = PipelineResult(
        config=config,
        output_dir=output_dir,
        train_tensor=train_z,
        val_tensor=val_z,
        eval_tensor=eval_z,
        eval_file_indices=eval_file_indices_array,
        train_file_indices=train_file_idx.astype(np.int32),
        val_file_indices=val_file_idx.astype(np.int32),
        norm_mean=mean,
        norm_std=std,
        filenames=filenames,
    )

    if persist:
        _persist_run(result, timestamp)

    return result
