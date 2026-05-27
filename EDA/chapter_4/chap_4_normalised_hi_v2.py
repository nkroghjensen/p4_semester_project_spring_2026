"""
Chapter 4 — Degradation Lifecycle (v2): Broken Y-Axis Version
==============================================================
Identical analysis to chap_4_normalised_hi.py, but the figure uses a broken
y-axis to solve the extreme-spike compression problem:

  - Lower panel : 0–100σ  → shows the analytically important degradation
                            trajectory, stage boundaries, and exponential fit
                            in full readable detail
  - Upper panel : 100–620σ → shows the extreme terminal spike (Stage 4 tail)
                             without compressing the main story

The original plot is preserved at output/degradation_lifecycle_test2.png.
This version saves to output/degradation_lifecycle_test2_v2.png.

Exponential fit parameters are displayed in scientific notation so all
three coefficients are legible (avoids the a ≈ 0.0000 rounding problem).

Inputs:
  chapter_2/output/features_test2.csv

Outputs:
  output/degradation_lifecycle_test2_v2.png   — broken-axis plot at 150 dpi
"""

import os
import math

import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Paths ───────────────────────────────────────────────────────────────────
CHAPTER_DIR  = os.path.dirname(os.path.abspath(__file__))
EDA_DIR      = os.path.dirname(CHAPTER_DIR)
FEATURES_CSV = os.path.join(EDA_DIR, "chapter_2", "output", "features_test2.csv")
OUTPUT_DIR   = os.path.join(CHAPTER_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Chapter 2 baseline statistics (Bearing 1, files 0–531) ──────────────────
BASELINE_MEAN  = 0.077235
BASELINE_STD   = 0.001094
TRANSITION_IDX = 532

# ── Stage definitions ────────────────────────────────────────────────────────
STAGES = [
    {"name": "Stage 1\nRun-in",           "start": 0,   "end": 30,  "color": "#d4edda", "label_color": "#155724"},
    {"name": "Stage 2\nStable healthy",   "start": 31,  "end": 531, "color": "#cce5ff", "label_color": "#004085"},
    {"name": "Stage 3\nDegradation\nonset","start": 532, "end": 750, "color": "#fff3cd", "label_color": "#856404"},
    {"name": "Stage 4\nRapid failure",    "start": 751, "end": 981, "color": "#f8d7da", "label_color": "#721c24"},
]

# ── Broken-axis break points ─────────────────────────────────────────────────
LOWER_YMAX   = 100    # σ  — top of the detailed lower panel
UPPER_YMIN   = 100    # σ  — bottom of the compressed upper panel
UPPER_YMAX   = 630    # σ  — top of upper panel (just above 592σ max)
LOWER_HEIGHT = 3      # relative height of lower panel
UPPER_HEIGHT = 1      # relative height of upper panel


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_features_csv(csv_path):
    import csv
    records = []
    with open(csv_path, "r") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            records.append({
                "file_index": int(row["file_index"]),
                "rms_Brg1":   float(row["rms_Brg1"]),
            })
    return records


def exp_model(t, a, b, c):
    return a * np.exp(b * t) + c


def r_squared(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def rolling_median(values, window=15):
    result = []
    half = window // 2
    n = len(values)
    for i in range(n):
        chunk = sorted(values[max(0, i - half):min(n, i + half + 1)])
        result.append(chunk[len(chunk) // 2])
    return result


def fit_exponential(indices, hi):
    deg_mask = indices >= TRANSITION_IDX
    t_deg    = indices[deg_mask] - TRANSITION_IDX
    hi_deg   = hi[deg_mask]
    try:
        popt, _ = curve_fit(
            exp_model, t_deg, hi_deg,
            p0=[0.5, 0.005, hi_deg[0]],
            maxfev=10000,
            bounds=([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf]),
        )
        a, b, c = popt
        hi_fit = exp_model(t_deg, *popt)
        r2 = r_squared(hi_deg, hi_fit)
        # Dense curve for plotting
        t_dense  = np.linspace(0, t_deg.max() * 1.05, 600)
        hi_dense = exp_model(t_dense, *popt)
        return a, b, c, r2, t_dense + TRANSITION_IDX, hi_dense, True
    except RuntimeError as e:
        print(f"  Exponential fit failed: {e}")
        return 0, 0, 0, 0, np.array([]), np.array([]), False


# ── Shared drawing helpers ────────────────────────────────────────────────────

def draw_stage_shading(ax, n_files):
    for s in STAGES:
        ax.axvspan(s["start"], min(s["end"], n_files - 1),
                   color=s["color"], alpha=0.55, zorder=1)


def draw_data_lines(ax, indices, hi, smooth_hi):
    ax.plot(indices, hi, color="#aaaaaa", linewidth=0.5, alpha=0.45, zorder=2)
    ax.plot(indices, smooth_hi, color="#1f77b4", linewidth=1.8, zorder=3)


def draw_fit_line(ax, t_fit, hi_fit):
    ax.plot(t_fit, hi_fit, color="#d62728", linewidth=1.6, linestyle="--", zorder=4)


def draw_ref_lines(ax):
    ax.axhline(0,  color="#333333", linewidth=0.8, linestyle=":", zorder=3)
    ax.axhline(3,  color="#ff7f0e", linewidth=0.9, linestyle="--", zorder=3)
    ax.axhline(10, color="#d62728", linewidth=0.9, linestyle="--", zorder=3)


def draw_transition_vline(ax):
    ax.axvline(TRANSITION_IDX, color="red", linewidth=1.5, linestyle="--", zorder=5)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    records   = load_features_csv(FEATURES_CSV)
    n         = len(records)
    indices   = np.array([r["file_index"] for r in records], dtype=float)
    rms_raw   = np.array([r["rms_Brg1"]   for r in records], dtype=float)

    hi        = (rms_raw - BASELINE_MEAN) / BASELINE_STD
    smooth_hi = np.array(rolling_median(hi.tolist(), window=15))

    a, b, c, r2, t_fit, hi_fit, fit_ok = fit_exponential(indices, hi)

    print(f"Fit: a={a:.4e}, b={b:.6f}, c={c:.4f}, R²={r2:.4f}")

    # ── Figure layout: two-row broken axis ───────────────────────────────────
    fig = plt.figure(figsize=(15, 8))
    gs  = GridSpec(
        2, 1, figure=fig,
        height_ratios=[UPPER_HEIGHT, LOWER_HEIGHT],
        hspace=0.08,
    )
    ax_upper = fig.add_subplot(gs[0])
    ax_lower = fig.add_subplot(gs[1])

    # ── Draw into both panels ─────────────────────────────────────────────────
    for ax in (ax_upper, ax_lower):
        draw_stage_shading(ax, n)
        draw_data_lines(ax, indices, hi, smooth_hi)
        if fit_ok:
            draw_fit_line(ax, t_fit, hi_fit)
        draw_ref_lines(ax)
        draw_transition_vline(ax)
        ax.set_xlim(0, n - 1)
        ax.grid(True, alpha=0.25, linewidth=0.4)

    # ── Y-axis limits for each panel ──────────────────────────────────────────
    ax_lower.set_ylim(-8, LOWER_YMAX)
    ax_upper.set_ylim(UPPER_YMIN, UPPER_YMAX)

    # ── Broken-axis cosmetics ─────────────────────────────────────────────────
    # Hide the inner spines that face each other
    ax_upper.spines["bottom"].set_visible(False)
    ax_lower.spines["top"].set_visible(False)
    ax_upper.tick_params(bottom=False, labelbottom=False)

    # Diagonal break markers
    d = 0.012
    kwargs = dict(transform=ax_upper.transAxes, color="k", clip_on=False, linewidth=1.2)
    ax_upper.plot((-d, +d), (-d, +d), **kwargs)
    ax_upper.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs.update(transform=ax_lower.transAxes)
    ax_lower.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax_lower.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    # ── Transition annotation on lower panel only ─────────────────────────────
    ax_lower.text(
        TRANSITION_IDX + 5, 4,
        f"Transition\nidx={TRANSITION_IDX}\n2004-02-16",
        fontsize=7.5, color="red", zorder=6,
    )

    # ── Stage labels on lower panel (top edge, using axis-fraction y) ────────
    # Placed via transData + a fixed fraction of the lower panel height so they
    # sit just inside the top of the lower panel without overlapping data.
    for s in STAGES:
        mid = (s["start"] + min(s["end"], n - 1)) / 2
        ax_lower.text(
            mid, 1.01,
            s["name"].replace("\n", " "),
            ha="center", va="bottom",
            fontsize=8, color=s["label_color"],
            fontweight="bold", zorder=4,
            transform=ax_lower.get_xaxis_transform(),
            clip_on=False,
        )

    # ── Annotation: spike value in upper panel ────────────────────────────────
    spike_idx = int(indices[np.argmax(hi)])
    spike_val = hi.max()
    ax_upper.annotate(
        f"Max: {spike_val:.0f}σ\n(file {spike_idx})",
        xy=(spike_idx, min(spike_val, UPPER_YMAX - 10)),
        xytext=(spike_idx - 90, UPPER_YMAX * 0.82),
        fontsize=8, color="#721c24",
        arrowprops=dict(arrowstyle="->", color="#721c24", lw=1.0),
        zorder=7,
    )

    # ── Shared y-axis label ────────────────────────────────────────────────────
    fig.text(
        0.04, 0.5,
        "Health Indicator (σ above baseline)",
        va="center", ha="center", rotation="vertical", fontsize=10,
    )

    # ── X-axis label on lower panel only ──────────────────────────────────────
    ax_lower.set_xlabel("File index (one snapshot every ~10 minutes)", fontsize=10)

    # ── Title ─────────────────────────────────────────────────────────────────
    ax_upper.set_title(
        "Test 2 — Bearing 1: Full Degradation Lifecycle\n"
        "Normalised Health Indicator (z-score RMS) with Exponential Fit  "
        "[broken y-axis: detail 0–100σ / spike 100–630σ]",
        fontsize=11, fontweight="bold",
    )

    # ── Legend on lower panel ─────────────────────────────────────────────────
    line_handles = [
        plt.Line2D([0], [0], color="#aaaaaa", linewidth=1.0, alpha=0.7,
                   label="HI raw (z-score RMS)"),
        plt.Line2D([0], [0], color="#1f77b4", linewidth=1.8,
                   label="HI smoothed (rolling median, w=15)"),
    ]
    if fit_ok:
        line_handles.append(
            plt.Line2D(
                [0], [0], color="#d62728", linewidth=1.6, linestyle="--",
                label=f"Exp. fit: a·exp(b·t)+c   R²={r2:.3f}\n"
                      f"  a={a:.3e},  b={b:.4f},  c={c:.3f}",
            )
        )
    line_handles += [
        plt.Line2D([0], [0], color="#333333", linewidth=0.8, linestyle=":",
                   label="Baseline mean (0σ)"),
        plt.Line2D([0], [0], color="#ff7f0e", linewidth=0.9, linestyle="--",
                   label="3σ threshold"),
        plt.Line2D([0], [0], color="#d62728", linewidth=0.9, linestyle="--",
                   label="10σ level"),
    ]
    stage_patches = [
        mpatches.Patch(color=s["color"], alpha=0.7,
                       label=f"{s['name'].replace(chr(10),' ')} (files {s['start']}–{s['end']})")
        for s in STAGES
    ]
    ax_lower.legend(
        handles=line_handles + stage_patches,
        loc="upper left", fontsize=7.5, framealpha=0.88, ncol=2,
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    plt.subplots_adjust(left=0.07)
    out_path = os.path.join(OUTPUT_DIR, "degradation_lifecycle_test2_v2.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
