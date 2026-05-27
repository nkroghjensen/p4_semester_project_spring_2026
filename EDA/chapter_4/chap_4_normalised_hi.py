"""
Chapter 4 — What Is the Shape of the Full Degradation Lifecycle?
=================================================================
Loads pre-computed features from Chapter 2, constructs a z-score-normalised
health indicator for Bearing 1 RMS, fits an exponential to the degradation
phase, quantifies monotonicity, and produces the full lifecycle plot.

Design decision answered:
  Is degradation smooth enough for RUL regression, or does the curve shape
  favour anomaly detection?

Inputs:
  chapter_2/output/features_test2.csv

Outputs:
  output/degradation_lifecycle_test2.png   — full lifecycle plot at 150 dpi
  output/features_test2_with_HI.csv        — features CSV extended with HI column
  output/lifecycle_summary.txt             — numerical findings for logbook
"""

import os
import csv
import math
from datetime import datetime

import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ──────────────────────────────────────────────────────────────────────
CHAPTER_DIR  = os.path.dirname(os.path.abspath(__file__))
EDA_DIR      = os.path.dirname(CHAPTER_DIR)
FEATURES_CSV = os.path.join(EDA_DIR, "chapter_2", "output", "features_test2.csv")
OUTPUT_DIR   = os.path.join(CHAPTER_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Chapter 2 baseline statistics (Bearing 1, files 0–531) ────────────────────
BASELINE_MEAN = 0.077235   # g
BASELINE_STD  = 0.001094   # g
TRANSITION_IDX = 532

# ── Stage boundaries ──────────────────────────────────────────────────────────
STAGES = [
    {"name": "Stage 1\nRun-in",        "start": 0,   "end": 30,  "color": "#d4edda", "label_color": "#155724"},
    {"name": "Stage 2\nStable healthy","start": 31,  "end": 531, "color": "#cce5ff", "label_color": "#004085"},
    {"name": "Stage 3\nDegradation\nonset", "start": 532, "end": 750, "color": "#fff3cd", "label_color": "#856404"},
    {"name": "Stage 4\nRapid failure", "start": 751, "end": 981, "color": "#f8d7da", "label_color": "#721c24"},
]

FAILURE_THRESHOLD = 50.0   # σ above baseline — for exponential extrapolation


# ── Load features ──────────────────────────────────────────────────────────────

def load_features(csv_path):
    records = []
    with open(csv_path, "r") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            records.append({
                "file_index": int(row["file_index"]),
                "filename":   row["filename"],
                "timestamp":  row["timestamp"],
                "rms_Brg1":   float(row["rms_Brg1"]),
                **{k: float(v) for k, v in row.items()
                   if k not in ("file_index", "filename", "timestamp")},
            })
    return records


# ── Exponential model ─────────────────────────────────────────────────────────

def exp_model(t, a, b, c):
    """f(t) = a * exp(b * t) + c"""
    return a * np.exp(b * t) + c


def r_squared(y_actual, y_predicted):
    ss_res = np.sum((y_actual - y_predicted) ** 2)
    ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ── Monotonicity ─────────────────────────────────────────────────────────────

def monotonicity_pct(values):
    """
    Returns percentage of consecutive pairs where values increase.
    """
    n_increase = sum(1 for i in range(len(values) - 1) if values[i+1] > values[i])
    return 100.0 * n_increase / (len(values) - 1)


# ── Rolling median for smoothing ──────────────────────────────────────────────

def rolling_median(values, window=15):
    result = []
    half = window // 2
    n = len(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = sorted(values[lo:hi])
        result.append(chunk[len(chunk) // 2])
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    records = load_features(FEATURES_CSV)
    n = len(records)
    print(f"Loaded {n} records from features CSV.")

    indices = np.array([r["file_index"] for r in records], dtype=float)
    rms_raw = np.array([r["rms_Brg1"]   for r in records], dtype=float)

    # ── Normalised health indicator ───────────────────────────────────────────
    hi = (rms_raw - BASELINE_MEAN) / BASELINE_STD
    smooth_hi = np.array(rolling_median(hi.tolist(), window=15))

    # ── Exponential fit on degradation phase (files 532 onward) ──────────────
    deg_mask = indices >= TRANSITION_IDX
    t_deg    = indices[deg_mask] - TRANSITION_IDX    # re-zero at transition
    hi_deg   = hi[deg_mask]

    print(f"\nFitting exponential to degradation phase ({deg_mask.sum()} points)...")
    try:
        p0 = [0.5, 0.005, hi_deg[0]]
        popt, _ = curve_fit(
            exp_model, t_deg, hi_deg,
            p0=p0,
            maxfev=10000,
            bounds=([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf]),
        )
        a, b, c = popt
        hi_fit = exp_model(t_deg, *popt)
        r2 = r_squared(hi_deg, hi_fit)
        fit_ok = True
        print(f"  a={a:.4f}, b={b:.6f}, c={c:.4f}, R²={r2:.4f}")

        # Predict when fitted curve crosses FAILURE_THRESHOLD
        # a*exp(b*t) + c = threshold → t = ln((threshold-c)/a) / b
        if a > 0 and b > 0 and (FAILURE_THRESHOLD - c) / a > 0:
            t_pred = math.log((FAILURE_THRESHOLD - c) / a) / b
            failure_file_idx = int(round(t_pred + TRANSITION_IDX))
            print(f"  Predicted failure crossing (H={FAILURE_THRESHOLD}σ): file {failure_file_idx}")
        else:
            failure_file_idx = None
            print("  Could not extrapolate failure crossing (curve does not reach threshold).")

    except RuntimeError as e:
        fit_ok = False
        a = b = c = r2 = 0.0
        hi_fit = np.zeros_like(t_deg)
        failure_file_idx = None
        print(f"  Exponential fit failed: {e}")

    # ── Monotonicity ──────────────────────────────────────────────────────────
    hi_deg_list  = hi[deg_mask].tolist()
    mono_raw     = monotonicity_pct(hi_deg_list)
    mono_smooth  = monotonicity_pct(smooth_hi[deg_mask].tolist())
    print(f"\nMonotonicity (raw HI, degradation phase):     {mono_raw:.1f}% increasing")
    print(f"Monotonicity (smoothed HI, degradation phase): {mono_smooth:.1f}% increasing")

    # Stage stats
    print("\nStage statistics (mean HI, std HI):")
    for s in STAGES:
        mask = (indices >= s["start"]) & (indices <= s["end"])
        vals = hi[mask]
        print(f"  {s['name'].replace(chr(10),' '):<30}: "
              f"n={mask.sum():4d}  mean={vals.mean():+6.2f}σ  std={vals.std():.3f}σ  "
              f"max={vals.max():.2f}σ")

    # ── Plot ───────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, 7))

    # Stage shading
    for s in STAGES:
        ax.axvspan(s["start"], min(s["end"], n - 1),
                   color=s["color"], alpha=0.55, zorder=1)
        mid = (s["start"] + min(s["end"], n - 1)) / 2
        ax.text(mid, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 2,
                s["name"], ha="center", va="top",
                fontsize=8, color=s["label_color"],
                fontweight="bold", zorder=4,
                transform=ax.get_xaxis_transform())

    # Raw HI (faint)
    ax.plot(indices, hi, color="#aaaaaa", linewidth=0.5, alpha=0.5, zorder=2,
            label="HI raw (z-score RMS)")

    # Smoothed HI
    ax.plot(indices, smooth_hi, color="#1f77b4", linewidth=1.8, zorder=3,
            label="HI smoothed (rolling median, w=15)")

    # Exponential fit
    if fit_ok:
        t_extrap = np.linspace(0, max(t_deg) * 1.05, 400)
        hi_extrap = exp_model(t_extrap, a, b, c)
        ax.plot(t_extrap + TRANSITION_IDX, hi_extrap,
                color="#d62728", linewidth=1.6, linestyle="--", zorder=4,
                label=f"Exp. fit: a·exp(b·t)+c  R²={r2:.3f}")

    # Reference lines
    ax.axhline(0,  color="#333333", linewidth=0.8, linestyle=":",  zorder=3, label="Baseline mean (0σ)")
    ax.axhline(3,  color="#ff7f0e", linewidth=0.9, linestyle="--", zorder=3, label="3σ threshold")
    ax.axhline(10, color="#d62728", linewidth=0.9, linestyle="--", zorder=3, label="10σ level")

    # Transition line
    ax.axvline(TRANSITION_IDX, color="red", linewidth=1.5, linestyle="--", zorder=5)
    ax.text(TRANSITION_IDX + 5, 0.5,
            f"Transition\nidx={TRANSITION_IDX}\n2004-02-16",
            fontsize=7.5, color="red", zorder=6)

    ax.set_title(
        "Test 2 — Bearing 1: Full Degradation Lifecycle\n"
        "Normalised Health Indicator (z-score RMS) with Exponential Fit",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("File index (one snapshot every ~10 minutes)", fontsize=10)
    ax.set_ylabel("Health Indicator (σ above baseline)", fontsize=10)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.set_xlim(0, n - 1)

    # Stage legend patches
    stage_patches = [
        mpatches.Patch(color=s["color"], alpha=0.7,
                       label=f"{s['name'].replace(chr(10),' ')} (files {s['start']}–{s['end']})")
        for s in STAGES
    ]
    line_handles, line_labels = ax.get_legend_handles_labels()
    ax.legend(
        handles=line_handles + stage_patches,
        labels=line_labels + [p.get_label() for p in stage_patches],
        loc="upper left", fontsize=7.5, framealpha=0.88, ncol=2,
    )

    # Annotate stage labels at top of plot after axes are set
    y_top = ax.get_ylim()[1]
    for s in STAGES:
        mid = (s["start"] + min(s["end"], n - 1)) / 2
        ax.text(mid, y_top * 0.97, s["name"],
                ha="center", va="top",
                fontsize=8, color=s["label_color"],
                fontweight="bold", zorder=4)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "degradation_lifecycle_test2.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {plot_path}")

    # ── Save extended CSV ─────────────────────────────────────────────────────
    hi_by_idx = dict(zip(indices.astype(int).tolist(), hi.tolist()))
    orig_fieldnames = list(records[0].keys())
    new_fieldnames  = orig_fieldnames + ["health_indicator_zscore"]

    csv_out = os.path.join(OUTPUT_DIR, "features_test2_with_HI.csv")
    with open(csv_out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=new_fieldnames)
        writer.writeheader()
        for r in records:
            row = dict(r)
            row["health_indicator_zscore"] = round(
                hi_by_idx[r["file_index"]], 8)
            writer.writerow(row)
    print(f"Saved extended CSV: {csv_out}")

    # ── Summary text ──────────────────────────────────────────────────────────
    summary_lines = [
        "Chapter 4 — Degradation Lifecycle Summary (Test 2, Bearing 1)",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        f"Total files analysed : {n}",
        f"Transition point     : file {TRANSITION_IDX}  (2004-02-16 03:12:39)",
        f"Baseline mean RMS    : {BASELINE_MEAN:.6f} g",
        f"Baseline std RMS     : {BASELINE_STD:.6f} g",
        "",
        "── Stage statistics ───────────────────────────────────────────",
    ]
    for s in STAGES:
        mask = (indices >= s["start"]) & (indices <= s["end"])
        vals = hi[mask]
        summary_lines.append(
            f"  {s['name'].replace(chr(10),' '):<28}: "
            f"n={mask.sum():4d}  mean={vals.mean():+6.2f}σ  "
            f"std={vals.std():.3f}σ  max={vals.max():.2f}σ"
        )
    summary_lines += [
        "",
        "── Exponential fit (degradation phase only) ───────────────────",
        f"  Fit successful   : {fit_ok}",
    ]
    if fit_ok:
        summary_lines += [
            f"  Parameters       : a={a:.4f}, b={b:.6f}, c={c:.4f}",
            f"  R²               : {r2:.4f}",
            f"  Predicted failure crossing (H={FAILURE_THRESHOLD}σ): "
            f"file {failure_file_idx if failure_file_idx else 'N/A'}",
        ]
    summary_lines += [
        "",
        "── Monotonicity (degradation phase, files 532–981) ────────────",
        f"  Raw HI     : {mono_raw:.1f}% of consecutive pairs increasing",
        f"  Smoothed HI: {mono_smooth:.1f}% of consecutive pairs increasing",
        "",
        "Interpretation guide:",
        "  >70% increasing → curve is sufficiently monotonic for RUL regression",
        "  <70% increasing → noisy/plateau-heavy → anomaly detection preferred",
    ]

    summary_text = "\n".join(summary_lines)
    summary_path = os.path.join(OUTPUT_DIR, "lifecycle_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write(summary_text + "\n")
    print(f"Saved summary: {summary_path}")
    print(f"\n{summary_text}")

    return {
        "n": n,
        "mono_raw": mono_raw,
        "mono_smooth": mono_smooth,
        "r2": r2,
        "fit_ok": fit_ok,
        "a": a, "b": b, "c": c,
        "failure_file_idx": failure_file_idx,
    }


if __name__ == "__main__":
    main()
