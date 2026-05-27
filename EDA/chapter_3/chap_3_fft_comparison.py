"""
Chapter 3 — What Happens in the Frequency Domain at Degradation Onset?
=======================================================================
Test 2, Bearing 1 (outer race failure). Three files compared:
  - Healthy      : file index ~100 (deep in healthy baseline)
  - Transition   : file index ~532 (degradation onset from Chapter 2)
  - Degraded     : file index ~900 (late-stage, before stopped-machine files)

Pipeline per file:
  1. Load 20,480 samples from column 0 (Bearing 1)
  2. Zero-center (subtract column mean)
  3. Apply Hanning window
  4. Compute FFT magnitude spectrum (scipy rfft)
  5. Convert to dB, normalised to 0 dB at peak

Output:
  output/fft_comparison_test2.png   — three stacked subplots at 150 dpi
  output/fft_summary.txt            — peak values at defect frequencies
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
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST2_PATH = os.path.join(BASE, "2nd_test")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXCLUDED = {"2004.02.19.06.12.39", "2004.02.19.06.22.39"}
N_CHANNELS = 4
FS = 20000          # Hz
N_SAMPLES = 20480
BEARING_COL = 0     # Bearing 1 is column 0 (0-indexed)

# File indices to compare
IDX_HEALTHY    = 100
IDX_TRANSITION = 532
IDX_DEGRADED   = 900

# ── ZA-2115 defect frequencies at 2000 RPM ────────────────────────────────────
DEFECT_FREQS = {
    "FTF":        14.78,
    "Shaft (1×)": 33.33,
    "BSF":       139.92,
    "BPFO":      236.40,
    "BPFI":      296.93,
}
BPFO = 236.40
BPFO_HARMONICS = [BPFO * n for n in range(1, 5)]   # 1×–4× BPFO, up to ~945 Hz

# Colours and line styles for reference lines
FREQ_STYLES = {
    "FTF":        dict(color="#aaaaaa", linestyle=":",  linewidth=0.9, alpha=0.8),
    "Shaft (1×)": dict(color="#4daf4a", linestyle="--", linewidth=1.0, alpha=0.9),
    "BSF":        dict(color="#984ea3", linestyle="--", linewidth=1.0, alpha=0.9),
    "BPFO":       dict(color="#e41a1c", linestyle="--", linewidth=1.4, alpha=1.0),
    "BPFI":       dict(color="#ff7f00", linestyle="--", linewidth=1.0, alpha=0.9),
}
HARMONIC_STYLE = dict(color="#e41a1c", linestyle=":",  linewidth=0.9, alpha=0.7)


# ── File loading ───────────────────────────────────────────────────────────────

def get_sorted_files():
    return sorted(f for f in os.listdir(TEST2_PATH) if f not in EXCLUDED)


def parse_timestamp(filename):
    try:
        return datetime.strptime(filename, "%Y.%m.%d.%H.%M.%S")
    except ValueError:
        return None


def load_bearing1(filepath):
    """Load column 0 from a file, return as numpy array."""
    rows = []
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != N_CHANNELS:
                parts = line.split()
            rows.append(float(parts[BEARING_COL]))
    return np.array(rows, dtype=np.float64)


# ── FFT pipeline ───────────────────────────────────────────────────────────────

def compute_fft_db(signal):
    """
    Zero-center → Hanning window → rfft → magnitude in dB (normalised to 0 dB peak).
    Returns (freqs, magnitude_db).
    """
    # Zero-center
    sig = signal - signal.mean()

    # Hanning window
    window = np.hanning(len(sig))
    sig_windowed = sig * window

    # FFT
    spectrum = rfft(sig_windowed)
    freqs = rfftfreq(len(sig), d=1.0 / FS)

    # Magnitude (account for window energy loss: multiply by 2/sum(window))
    mag = np.abs(spectrum) * 2.0 / np.sum(window)

    # Convert to dB, normalised to peak = 0 dB
    mag_db = 20.0 * np.log10(mag + 1e-12)
    mag_db -= mag_db.max()

    return freqs, mag_db


def peak_near(freqs, mag_db, target_hz, bandwidth=5.0):
    """Return the max dB value within ±bandwidth Hz of target_hz."""
    mask = np.abs(freqs - target_hz) <= bandwidth
    if not mask.any():
        return float("nan")
    return float(mag_db[mask].max())


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    all_files = get_sorted_files()
    total = len(all_files)
    print(f"Total usable files in Test 2: {total}")

    # Resolve actual filenames for the three indices
    selected = {
        "Healthy":    IDX_HEALTHY,
        "Transition": IDX_TRANSITION,
        "Degraded":   IDX_DEGRADED,
    }

    for label, idx in selected.items():
        if idx >= total:
            raise IndexError(f"File index {idx} out of range (max {total - 1})")

    # Load signals and compute FFT
    data = {}
    for label, idx in selected.items():
        fname = all_files[idx]
        fpath = os.path.join(TEST2_PATH, fname)
        ts    = parse_timestamp(fname)
        sig   = load_bearing1(fpath)
        freqs, mag_db = compute_fft_db(sig)
        data[label] = {
            "idx":     idx,
            "fname":   fname,
            "ts":      ts,
            "freqs":   freqs,
            "mag_db":  mag_db,
        }
        print(f"  [{label:11s}] idx={idx:4d}  file={fname}  samples={len(sig)}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    health_colors = {
        "Healthy":    "#1f77b4",
        "Transition": "#ff7f0e",
        "Degraded":   "#d62728",
    }
    health_states = {
        "Healthy":    "Healthy (baseline)",
        "Transition": "Transition onset",
        "Degraded":   "Late-stage degradation",
    }

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 11),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.06},
    )

    fig.suptitle(
        "Test 2 — Bearing 1 FFT Comparison: Healthy vs. Transition vs. Degraded\n"
        "ZA-2115 at 2000 RPM | Hanning window | 0–2000 Hz",
        fontsize=12, fontweight="bold", y=0.99,
    )

    x_max = 2000.0

    for ax, (label, d) in zip(axes, data.items()):
        freqs   = d["freqs"]
        mag_db  = d["mag_db"]
        color   = health_colors[label]
        ts_str  = d["ts"].strftime("%Y-%m-%d %H:%M") if d["ts"] else d["fname"]

        # Restrict to 0–2000 Hz for plotting
        mask = freqs <= x_max
        ax.plot(freqs[mask], mag_db[mask],
                color=color, linewidth=0.6, alpha=0.85)

        # ── Reference frequency lines ──────────────────────────────────────
        legend_handles = []
        legend_labels  = []

        for name, freq in DEFECT_FREQS.items():
            if freq <= x_max:
                style = FREQ_STYLES[name]
                line = ax.axvline(freq, **style, zorder=3)
                legend_handles.append(line)
                legend_labels.append(f"{name} ({freq:.1f} Hz)")

        # BPFO harmonics (2×, 3×, 4× — 1× already drawn above)
        for i, hfreq in enumerate(BPFO_HARMONICS[1:], start=2):
            if hfreq <= x_max:
                ax.axvline(hfreq, **HARMONIC_STYLE, zorder=3)
                ax.text(hfreq + 4, -68, f"BPFO×{i}",
                        fontsize=6.5, color="#e41a1c", alpha=0.8,
                        rotation=90, va="bottom")

        # ── Subplot label ──────────────────────────────────────────────────
        title_str = (
            f"[{label}]  File index {d['idx']} — {ts_str} — {health_states[label]}"
        )
        ax.set_title(title_str, fontsize=9.5, loc="left", pad=4,
                     color=color, fontweight="bold")

        ax.set_ylabel("Magnitude (dB, normalised)", fontsize=8.5)
        ax.set_ylim(-80, 2)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.set_xlim(0, x_max)

        # Minor ticks every 100 Hz
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(100))
        ax.grid(True, which="minor", alpha=0.1, linewidth=0.3)

        # Legend only on top subplot (avoid repetition)
        if label == "Healthy":
            ax.legend(legend_handles, legend_labels,
                      loc="upper right", fontsize=7.5, ncol=2,
                      framealpha=0.88, title="Defect frequencies", title_fontsize=7.5)

    axes[-1].set_xlabel("Frequency (Hz)", fontsize=10)

    # Shared x-tick labels every 200 Hz
    axes[-1].xaxis.set_major_locator(ticker.MultipleLocator(200))
    axes[-1].xaxis.set_minor_locator(ticker.MultipleLocator(50))

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plot_path = os.path.join(OUTPUT_DIR, "fft_comparison_test2.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {plot_path}")

    # ── Summary table: peak dB at each defect frequency ───────────────────────
    summary_lines = []
    summary_lines.append("Chapter 3 — FFT Peak Values at Defect Frequencies (Test 2, Bearing 1)")
    summary_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append("=" * 70)
    summary_lines.append(
        f"{'Frequency':<22} {'Target Hz':>9}  "
        f"{'Healthy (idx 100)':>18}  "
        f"{'Transition (idx 532)':>20}  "
        f"{'Degraded (idx 900)':>19}"
    )
    summary_lines.append("-" * 94)

    all_freqs_to_check = list(DEFECT_FREQS.items()) + [
        (f"BPFO×{n}", BPFO * n) for n in range(2, 5)
    ]

    for name, freq in all_freqs_to_check:
        peaks = {
            lbl: peak_near(d["freqs"], d["mag_db"], freq)
            for lbl, d in data.items()
        }
        summary_lines.append(
            f"{name:<22} {freq:>9.2f}  "
            f"{peaks['Healthy']:>18.2f} dB  "
            f"{peaks['Transition']:>20.2f} dB  "
            f"{peaks['Degraded']:>19.2f} dB"
        )

    summary_lines.append("")
    summary_lines.append("Note: values are relative dB (0 dB = peak of each spectrum).")
    summary_lines.append("Higher (less negative) values indicate stronger energy at that frequency.")

    summary_text = "\n".join(summary_lines)
    summary_path = os.path.join(OUTPUT_DIR, "fft_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write(summary_text + "\n")

    print(f"Saved summary: {summary_path}")
    print(f"\n{summary_text}")


if __name__ == "__main__":
    main()
