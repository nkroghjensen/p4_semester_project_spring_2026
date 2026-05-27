"""
Chapter 5 — What Window Size and Input Representation Should the Model Use?
============================================================================
Three tasks:
  1. Compare window sizes 512, 1024, 2048 (50% overlap, Hanning) on a healthy
     snapshot — plot FFT of first window for each, annotated with resolution,
     windows/file, bins up to 3000 Hz. Mark BPFO and BPFI.
  2. Compute total training windows from 532 healthy files for each window size.
  3. For 1024-sample windows: average all non-overlapping window spectra in one
     healthy file and one degraded file — plot both on the same axes.

Outputs:
  output/window_size_comparison.png
  output/representative_spectra_1024.png
  output/windowing_summary.txt
"""

import os
import math
from datetime import datetime

import numpy as np
from scipy.fft import rfft, rfftfreq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Paths ──────────────────────────────────────────────────────────────────────
CHAPTER_DIR = os.path.dirname(os.path.abspath(__file__))
BASE        = os.path.dirname(os.path.dirname(CHAPTER_DIR))
TEST2_PATH  = os.path.join(BASE, "2nd_test")
OUTPUT_DIR  = os.path.join(CHAPTER_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXCLUDED    = {"2004.02.19.06.12.39", "2004.02.19.06.22.39"}
FS          = 20_000       # Hz
N_SAMPLES   = 20_480
BEARING_COL = 0            # Bearing 1
N_HEALTHY   = 532          # healthy baseline file count
OVERLAP     = 0.5

IDX_HEALTHY  = 200
IDX_DEGRADED = 900

WINDOW_SIZES = [512, 1024, 2048]
FREQ_MAX_PLOT = 3000.0     # Hz — x-axis limit for all plots

# ZA-2115 defect frequencies at 2000 RPM
BPFO = 236.40
BPFI = 296.93
SHAFT = 33.33


# ── File helpers ───────────────────────────────────────────────────────────────

def get_sorted_files():
    return sorted(f for f in os.listdir(TEST2_PATH) if f not in EXCLUDED)


def load_bearing1(idx, all_files):
    fpath = os.path.join(TEST2_PATH, all_files[idx])
    rows  = []
    with open(fpath) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(float(line.split("\t")[BEARING_COL]))
    sig = np.array(rows, dtype=np.float64)
    return sig - sig.mean()   # zero-center


# ── Windowing ─────────────────────────────────────────────────────────────────

def make_windows(signal, win_size, overlap=0.5):
    """Return list of (windowed_segment, raw_segment) tuples."""
    step = int(win_size * (1 - overlap))
    windows = []
    i = 0
    while i + win_size <= len(signal):
        seg = signal[i: i + win_size]
        w   = np.hanning(win_size)
        windows.append(seg * w)
        i += step
    return windows


def fft_magnitude(windowed_seg, win_size):
    """Normalised FFT magnitude (accounts for Hanning window amplitude loss)."""
    spectrum = rfft(windowed_seg)
    # 2 / sum(window) corrects for Hanning amplitude loss
    hann = np.hanning(win_size)
    mag  = np.abs(spectrum) * 2.0 / np.sum(hann)
    freqs = rfftfreq(win_size, d=1.0 / FS)
    return freqs, mag


def count_windows(n_samples, win_size, overlap=0.5):
    step = int(win_size * (1 - overlap))
    count = 0
    i = 0
    while i + win_size <= n_samples:
        count += 1
        i += step
    return count


# ── Part 1 — window size comparison ───────────────────────────────────────────

def plot_window_comparison(sig_healthy, all_files, output_dir):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"hspace": 0.10})

    fig.suptitle(
        "Chapter 5 — Window Size Comparison: FFT of First Window (Healthy file, idx 200)\n"
        "Hanning window, 50% overlap | 0–3000 Hz",
        fontsize=12, fontweight="bold", y=0.99,
    )

    colors = ["#1f77b4", "#2ca02c", "#9467bd"]

    for ax, win_size, color in zip(axes, WINDOW_SIZES, colors):
        df      = FS / win_size
        n_wins  = count_windows(N_SAMPLES, win_size, OVERLAP)
        bins_3k = int(math.ceil(FREQ_MAX_PLOT / df))

        windows = make_windows(sig_healthy, win_size, OVERLAP)
        freqs, mag = fft_magnitude(windows[0], win_size)

        mask = freqs <= FREQ_MAX_PLOT
        mag_db = 20 * np.log10(mag + 1e-12)
        mag_db -= mag_db[mask].max()       # normalise to 0 dB within plot range

        ax.plot(freqs[mask], mag_db[mask], color=color, linewidth=0.7, alpha=0.85)

        # BPFO, BPFI, Shaft lines
        ax.axvline(SHAFT, color="#4daf4a", linestyle="--", linewidth=1.0,
                   alpha=0.8, label=f"Shaft ({SHAFT} Hz)")
        ax.axvline(BPFO,  color="#e41a1c", linestyle="--", linewidth=1.4,
                   alpha=1.0, label=f"BPFO ({BPFO} Hz)")
        ax.axvline(BPFI,  color="#ff7f00", linestyle="--", linewidth=1.0,
                   alpha=0.9, label=f"BPFI ({BPFI} Hz)")

        # Annotate the BPFO–BPFI gap
        ax.annotate(
            "",
            xy=(BPFI, -5), xytext=(BPFO, -5),
            arrowprops=dict(arrowstyle="<->", color="gray", lw=1.0),
        )
        ax.text((BPFO + BPFI) / 2, -3, f"{BPFI - BPFO:.0f} Hz gap",
                ha="center", va="bottom", fontsize=7.5, color="gray")

        info = (
            f"N = {win_size} samples  |  "
            f"Δf = {df:.2f} Hz/bin  |  "
            f"Windows/file = {n_wins}  |  "
            f"Bins 0–3kHz = {bins_3k}"
        )
        ax.set_title(info, fontsize=9, loc="left", pad=3, color=color, fontweight="bold")
        ax.set_ylabel("Magnitude (dB, norm.)", fontsize=8.5)
        ax.set_ylim(-75, 5)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.set_xlim(0, FREQ_MAX_PLOT)
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(100))
        ax.grid(True, which="minor", alpha=0.1, linewidth=0.3)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    axes[-1].set_xlabel("Frequency (Hz)", fontsize=10)
    axes[-1].xaxis.set_major_locator(ticker.MultipleLocator(200))

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(output_dir, "window_size_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


# ── Part 2 — training set sizes ────────────────────────────────────────────────

def compute_training_sizes():
    rows = []
    for win_size in WINDOW_SIZES:
        df      = FS / win_size
        n_wins  = count_windows(N_SAMPLES, win_size, OVERLAP)
        total   = n_wins * N_HEALTHY
        bins_3k = int(math.ceil(FREQ_MAX_PLOT / df))
        rows.append({
            "win_size":    win_size,
            "delta_f":     round(df, 3),
            "wins_per_file": n_wins,
            "total_training": total,
            "bins_0_3khz": bins_3k,
        })
    return rows


# ── Part 3 — representative spectra (1024-sample, averaged) ───────────────────

def averaged_spectrum(signal, win_size=1024):
    """Average FFT magnitude across all non-overlapping windows of a signal."""
    step = win_size  # no overlap — non-overlapping
    all_mags = []
    i = 0
    while i + win_size <= len(signal):
        seg = signal[i: i + win_size]
        hann = np.hanning(win_size)
        windowed = seg * hann
        freqs, mag = fft_magnitude(windowed, win_size)
        all_mags.append(mag)
        i += step
    mean_mag = np.mean(np.stack(all_mags, axis=0), axis=0)
    return freqs, mean_mag


def plot_representative_spectra(sig_healthy, sig_degraded, output_dir):
    win_size = 1024
    freqs_h, mag_h = averaged_spectrum(sig_healthy,  win_size)
    freqs_d, mag_d = averaged_spectrum(sig_degraded, win_size)

    mask = freqs_h <= FREQ_MAX_PLOT

    # Convert to dB — normalise both to the healthy spectrum's peak so the
    # degradation lift is visible rather than both being anchored to 0 dB
    peak_h = mag_h[mask].max()
    mag_h_db = 20 * np.log10(mag_h / peak_h + 1e-12)
    mag_d_db = 20 * np.log10(mag_d / peak_h + 1e-12)

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(freqs_h[mask], mag_h_db[mask], color="#1f77b4",
            linewidth=1.0, alpha=0.85, label="Healthy (idx 200, 2004-02-13)")
    ax.plot(freqs_d[mask], mag_d_db[mask], color="#d62728",
            linewidth=1.0, alpha=0.85, label="Degraded (idx 900, 2004-02-18)")

    # Defect frequency lines
    for freq, label, style in [
        (SHAFT, f"Shaft\n{SHAFT:.1f}Hz", dict(color="#4daf4a", lw=1.0, ls="--")),
        (BPFO,  f"BPFO\n{BPFO:.1f}Hz",  dict(color="#e41a1c", lw=1.4, ls="--")),
        (BPFI,  f"BPFI\n{BPFI:.1f}Hz",  dict(color="#ff7f00", lw=1.0, ls="--")),
        (BPFO*2, f"BPFO×2\n{BPFO*2:.0f}Hz", dict(color="#e41a1c", lw=0.8, ls=":")),
        (BPFO*3, f"BPFO×3\n{BPFO*3:.0f}Hz", dict(color="#e41a1c", lw=0.8, ls=":")),
    ]:
        if freq <= FREQ_MAX_PLOT:
            ax.axvline(freq, **style, alpha=0.8, zorder=3)
            ax.text(freq + 6, mag_h_db[mask].min() + 3, label,
                    fontsize=6.5, color=style["color"], rotation=90, va="bottom")

    # Annotate broadband floor difference
    floor_mask = (freqs_h >= 500) & (freqs_h <= 2000)
    floor_h = float(np.median(mag_h_db[floor_mask]))
    floor_d = float(np.median(mag_d_db[floor_mask]))
    ax.annotate(
        f"Broadband floor\n+{floor_d - floor_h:.1f} dB in degraded",
        xy=(1200, floor_d), xytext=(1400, floor_d + 8),
        fontsize=8, color="#d62728",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1),
    )

    ax.set_title(
        "Chapter 5 — Representative Averaged Spectra: Healthy vs. Degraded\n"
        "1024-sample windows, Hanning, averaged across all non-overlapping windows per file",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Magnitude (dB, normalised to healthy peak)", fontsize=9.5)
    ax.set_xlim(0, FREQ_MAX_PLOT)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(200))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(50))
    ax.grid(True, which="minor", alpha=0.1, linewidth=0.3)
    ax.legend(fontsize=9, framealpha=0.88, loc="upper right")

    plt.tight_layout()
    path = os.path.join(output_dir, "representative_spectra_1024.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    return floor_h, floor_d


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    all_files = get_sorted_files()
    print(f"Total usable files: {len(all_files)}")

    sig_healthy  = load_bearing1(IDX_HEALTHY,  all_files)
    sig_degraded = load_bearing1(IDX_DEGRADED, all_files)
    print(f"Loaded healthy  file: {all_files[IDX_HEALTHY]}  ({len(sig_healthy)} samples)")
    print(f"Loaded degraded file: {all_files[IDX_DEGRADED]}  ({len(sig_degraded)} samples)")

    # Part 1
    print("\n── Part 1: window size comparison plot ─────────────────────────")
    plot_window_comparison(sig_healthy, all_files, OUTPUT_DIR)

    # Part 2
    print("\n── Part 2: training set sizes ──────────────────────────────────")
    training_rows = compute_training_sizes()
    for r in training_rows:
        print(f"  N={r['win_size']:5d}  Δf={r['delta_f']:6.2f} Hz/bin  "
              f"wins/file={r['wins_per_file']:4d}  "
              f"total training={r['total_training']:7,d}  "
              f"bins 0–3kHz={r['bins_0_3khz']}")

    # Part 3
    print("\n── Part 3: representative spectra (1024-sample) ────────────────")
    floor_h, floor_d = plot_representative_spectra(
        sig_healthy, sig_degraded, OUTPUT_DIR)
    print(f"  Healthy broadband floor (500–2000 Hz median): {floor_h:.2f} dB")
    print(f"  Degraded broadband floor:                     {floor_d:.2f} dB")
    print(f"  Floor lift:                                   {floor_d - floor_h:+.2f} dB")

    # Summary text
    lines = [
        "Chapter 5 — Windowing Summary",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "File details:",
        f"  Healthy  (idx {IDX_HEALTHY}): {all_files[IDX_HEALTHY]}",
        f"  Degraded (idx {IDX_DEGRADED}): {all_files[IDX_DEGRADED]}",
        "",
        "Training set sizes (50% overlap, 532 healthy files):",
        f"  {'N':>6}  {'Δf (Hz/bin)':>12}  {'Wins/file':>10}  {'Total windows':>15}  {'Bins 0-3kHz':>12}",
        "-" * 62,
    ]
    for r in training_rows:
        lines.append(
            f"  {r['win_size']:>6}  {r['delta_f']:>12.2f}  "
            f"{r['wins_per_file']:>10}  {r['total_training']:>15,}  "
            f"{r['bins_0_3khz']:>12}"
        )
    lines += [
        "",
        "Representative spectra (1024-sample, non-overlapping average):",
        f"  Healthy broadband floor  (500–2000 Hz): {floor_h:.2f} dB",
        f"  Degraded broadband floor (500–2000 Hz): {floor_d:.2f} dB",
        f"  Floor lift:                             {floor_d - floor_h:+.2f} dB",
        "",
        "── Recommended configuration ────────────────────────────────────",
        "  Window size    : 1024 samples",
        f"  Frequency res. : {FS/1024:.2f} Hz/bin",
        "  Overlap        : 50%",
        f"  Windows/file   : {count_windows(N_SAMPLES, 1024, 0.5)}",
        f"  Total training : {count_windows(N_SAMPLES, 1024, 0.5) * N_HEALTHY:,} windows",
        f"  Input vector   : {int(math.ceil(FREQ_MAX_PLOT / (FS/1024)))} bins (0–3000 Hz)",
        "  Representation : FFT magnitude vector (dB-normalised)",
    ]

    summary_path = os.path.join(OUTPUT_DIR, "windowing_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved summary: {summary_path}")
    print("\n" + "\n".join(lines))

    return training_rows, floor_h, floor_d


if __name__ == "__main__":
    main()
