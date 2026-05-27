"""
Publication-ready detection figure (150 DPI PNG).

Per-file error over files 0–981, threshold line, transition at file 532,
±30 evaluation window, and detection marker when present. Healthy and
degradation regions tinted; sole matplotlib module in this package.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Plot colours (roughly matches EDA Ch. 4 stage tints)

_HEALTHY_FACE = "#e8f3ff"        # light blue — healthy region
_DEGRADATION_FACE = "#fff3cd"    # light amber — degradation region
_TARGET_BAND_FACE = "#d4edda"    # light green — ±30 target window
_TARGET_BAND_EDGE = "#7ec27e"    # green edge for target band
_TRAJECTORY_COLOR = "#222222"    # near-black per-file line
_THRESHOLD_COLOR = "#c0392b"     # red threshold line
_TRANSITION_COLOR = "#1f6f9c"    # blue file-532 marker
_DETECTION_COLOR = "#a020a8"     # purple detection point


def detection_plot(
    *,
    per_file_indices: np.ndarray,
    per_file_errors: np.ndarray,
    threshold: float,
    threshold_label: str,
    transition_file: int,
    target_half_window: int,
    healthy_end_file: int,
    detection_file_index: int | None,
    sustained_n: int,
    config_hash: str,
    out_path: Path,
) -> None:
    """Write 150 DPI detection PNG to out_path.

    per_file_indices and per_file_errors are parallel 1-D arrays (982 files).
    transition_file 532, healthy_end_file 531, target_half_window 30.
    detection_file_index is first qualifying run start or None. Title includes
    config_hash and sustained_n."""
    idx = np.asarray(per_file_indices).ravel()
    err = np.asarray(per_file_errors).ravel()

    fig, ax = plt.subplots(figsize=(12, 5))

    x_min, x_max = float(idx.min()), float(idx.max())
    y_min = float(err.min())
    y_max = float(err.max())
    y_pad = (y_max - y_min) * 0.10 if y_max > y_min else 0.1
    y_top = max(y_max, threshold) + y_pad
    y_bot = max(0.0, min(y_min, threshold) - y_pad)

    # Shade healthy region (files 0..healthy_end)
    ax.axvspan(
        x_min, healthy_end_file + 0.5,
        facecolor=_HEALTHY_FACE, alpha=1.0, zorder=0,
    )
    # Shade degradation region
    ax.axvspan(
        healthy_end_file + 0.5, x_max,
        facecolor=_DEGRADATION_FACE, alpha=1.0, zorder=0,
    )

    # ±30 evaluation window
    target_min = transition_file - target_half_window
    target_max = transition_file + target_half_window
    ax.axvspan(
        target_min, target_max,
        facecolor=_TARGET_BAND_FACE, alpha=0.55,
        edgecolor=_TARGET_BAND_EDGE, linewidth=0.8, zorder=1,
        label=f"Evaluation window (file 532 ± {target_half_window})",
    )

    # Per-file error line
    ax.plot(
        idx, err,
        color=_TRAJECTORY_COLOR, linewidth=0.9, marker=".",
        markersize=2.5, zorder=3, label="Per-file reconstruction error",
    )

    # Threshold line
    ax.axhline(
        threshold, color=_THRESHOLD_COLOR, linestyle="--", linewidth=1.6,
        zorder=4, label=f"{threshold_label}: {threshold:.4f}",
    )

    # Transition marker (file 532)
    ax.axvline(
        transition_file, color=_TRANSITION_COLOR, linestyle=":", linewidth=1.6,
        zorder=4,
        label=f"Transition target (file {transition_file})",
    )

    # Detection point + label
    if detection_file_index is not None:
        deviation = int(detection_file_index) - int(transition_file)
        sign = "+" if deviation >= 0 else ""
        ax.axvline(
            detection_file_index, color=_DETECTION_COLOR, linestyle="-",
            linewidth=1.8, zorder=5,
            label=(
                f"Detection (file {detection_file_index}, "
                f"deviation {sign}{deviation})"
            ),
        )
        # Small arrow above the detection line
        ax.annotate(
            f"Detection: file {detection_file_index}\n"
            f"deviation {sign}{deviation} files",
            xy=(detection_file_index, threshold),
            xytext=(detection_file_index + 30, y_top * 0.85),
            arrowprops=dict(
                arrowstyle="->", color=_DETECTION_COLOR, linewidth=1.0
            ),
            color=_DETECTION_COLOR, fontsize=9,
        )
    else:
        # No detection — say so in the legend
        ax.plot(
            [], [], color=_DETECTION_COLOR, linestyle="-", linewidth=1.8,
            label="No sustained exceedance detected",
        )

    ax.set_xlim(x_min - 5, x_max + 5)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel("File index", fontsize=10)
    ax.set_ylabel("Reconstruction error (per-file mean)", fontsize=10)
    ax.set_title(
        f"Operational detection — IMS Test 2 Bearing 1   "
        f"(config {config_hash}, sustained N={sustained_n})",
        fontsize=11,
    )

    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5, zorder=2)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, format="png")
    plt.close(fig)
