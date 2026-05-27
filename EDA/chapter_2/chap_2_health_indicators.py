"""
Chapter 2 — What Does Healthy Look Like?
==========================================
Focus: Test 2, Bearing 1 (outer race failure).

For each of the 982 usable files (after excluding the 2 stopped-machine files
from Chapter 1), compute per-channel statistical features:
  - RMS
  - Kurtosis
  - Peak-to-peak amplitude
  - Crest factor

Pre-processing: per-file zero-centering (subtract each channel's mean for that
file before computing features). Applied to all tests for pipeline consistency.

Output:
  output/features_test2.csv     — all features, all channels, all 982 files
  output/health_indicators_test2.png  — RMS and kurtosis plot at 150 dpi
  output/baseline_stats.txt     — mean/std of Bearing 1 in the healthy window
"""

import os
import csv
import math
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST2_PATH = os.path.join(BASE, "2nd_test")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Files excluded by Chapter 1
EXCLUDED = {"2004.02.19.06.12.39", "2004.02.19.06.22.39"}

N_CHANNELS = 4
CHANNEL_LABELS = ["Brg1", "Brg2", "Brg3", "Brg4"]
EXPECTED_ROWS = 20480


# ── Feature functions (pure Python — no numpy) ────────────────────────────────

def mean(values):
    return sum(values) / len(values)


def rms(values):
    """RMS of a zero-centered signal."""
    return math.sqrt(sum(x * x for x in values) / len(values))


def kurtosis(values):
    """
    Fisher-style kurtosis (non-excess): sum(x^4)/N / (sum(x^2)/N)^2
    For Gaussian noise this equals 3.0.
    Assumes values are already zero-centered.
    """
    n = len(values)
    m2 = sum(x * x for x in values) / n
    m4 = sum(x * x * x * x for x in values) / n
    if m2 == 0:
        return 0.0
    return m4 / (m2 * m2)


def peak_to_peak(values):
    return max(values) - min(values)


def crest_factor(values):
    r = rms(values)
    if r == 0:
        return 0.0
    return max(abs(x) for x in values) / r


def extract_features(filepath, n_channels):
    """
    Load file, zero-center each channel, compute features.
    Returns dict: {ch_label: {rms, kurtosis, p2p, crest}}
    """
    rows = []
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != n_channels:
                parts = line.split()
            rows.append([float(x) for x in parts])

    results = {}
    for ch in range(n_channels):
        col = [rows[r][ch] for r in range(len(rows))]
        # zero-center
        mu = mean(col)
        col_centered = [x - mu for x in col]
        results[CHANNEL_LABELS[ch]] = {
            "rms":       round(rms(col_centered), 8),
            "kurtosis":  round(kurtosis(col_centered), 8),
            "p2p":       round(peak_to_peak(col_centered), 8),
            "crest":     round(crest_factor(col_centered), 8),
        }
    return results


def parse_timestamp(filename):
    try:
        return datetime.strptime(filename, "%Y.%m.%d.%H.%M.%S")
    except ValueError:
        return None


# ── Rolling median for smoothed trend line ────────────────────────────────────

def rolling_median(values, window=10):
    """Simple rolling median for visual smoothing."""
    result = []
    half = window // 2
    n = len(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = sorted(values[lo:hi])
        result.append(chunk[len(chunk) // 2])
    return result


# ── Transition point detection ────────────────────────────────────────────────

def find_transition(values, window=20, sigma_threshold=4.0):
    """
    Find the first index where the rolling mean exceeds baseline_mean +
    sigma_threshold * baseline_std, sustained over 'window' consecutive files.

    Baseline is estimated from the first 20% of the series.
    Returns index or None.
    """
    n = len(values)
    baseline_n = max(50, n // 5)
    baseline = values[:baseline_n]
    b_mean = sum(baseline) / len(baseline)
    b_var = sum((x - b_mean) ** 2 for x in baseline) / len(baseline)
    b_std = b_var ** 0.5
    threshold = b_mean + sigma_threshold * b_std

    for i in range(baseline_n, n - window):
        window_vals = values[i:i + window]
        if all(v > threshold for v in window_vals):
            return i, b_mean, b_std, threshold

    # fallback: find first crossing even without sustained window
    for i in range(baseline_n, n):
        if values[i] > threshold:
            return i, b_mean, b_std, threshold

    return None, b_mean, b_std, threshold


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    filenames = sorted(f for f in os.listdir(TEST2_PATH) if f not in EXCLUDED)
    print(f"Processing {len(filenames)} files from Test 2 (after exclusions)...")

    records = []
    for i, fname in enumerate(filenames):
        fpath = os.path.join(TEST2_PATH, fname)
        ts = parse_timestamp(fname)
        feats = extract_features(fpath, N_CHANNELS)

        rec = {"file_index": i, "filename": fname, "timestamp": str(ts)}
        for ch_label in CHANNEL_LABELS:
            for feat_name, val in feats[ch_label].items():
                rec[f"{feat_name}_{ch_label}"] = val
        records.append(rec)

        if (i + 1) % 100 == 0 or (i + 1) == len(filenames):
            print(f"  [{i+1}/{len(filenames)}] done")

    # ── Save CSV ───────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "features_test2.csv")
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"\nSaved features: {csv_path}")

    # ── Extract series for plotting ────────────────────────────────────────────
    file_indices = [r["file_index"] for r in records]
    timestamps   = [r["timestamp"] for r in records]

    brg1_rms  = [r["rms_Brg1"]      for r in records]
    brg1_kurt = [r["kurtosis_Brg1"] for r in records]

    other_rms  = {
        lbl: [r[f"rms_{lbl}"]      for r in records]
        for lbl in ["Brg2", "Brg3", "Brg4"]
    }
    other_kurt = {
        lbl: [r[f"kurtosis_{lbl}"] for r in records]
        for lbl in ["Brg2", "Brg3", "Brg4"]
    }

    # ── Find transition point ─────────────────────────────────────────────────
    # Use kurtosis first (earlier indicator), fall back to RMS
    kurt_result = find_transition(brg1_kurt, window=15, sigma_threshold=3.0)
    rms_result  = find_transition(brg1_rms,  window=15, sigma_threshold=4.0)

    kurt_transition, k_b_mean, k_b_std, k_thresh = kurt_result
    rms_transition,  r_b_mean, r_b_std, r_thresh  = rms_result

    # The transition point is the earlier of the two (kurtosis should fire first)
    if kurt_transition is not None and rms_transition is not None:
        transition_idx = min(kurt_transition, rms_transition)
    elif kurt_transition is not None:
        transition_idx = kurt_transition
    elif rms_transition is not None:
        transition_idx = rms_transition
    else:
        transition_idx = len(records) - 1

    transition_ts = timestamps[transition_idx]
    print(f"\nIdentified transition point:")
    print(f"  File index : {transition_idx}")
    print(f"  Timestamp  : {transition_ts}")
    print(f"  RMS at transition  : {brg1_rms[transition_idx]:.6f} g")
    print(f"  Kurtosis at trans. : {brg1_kurt[transition_idx]:.4f}")

    # ── Baseline statistics for Bearing 1 ─────────────────────────────────────
    baseline_rms  = brg1_rms[:transition_idx]
    baseline_kurt = brg1_kurt[:transition_idx]
    baseline_p2p  = [r["p2p_Brg1"]   for r in records[:transition_idx]]
    baseline_crest= [r["crest_Brg1"] for r in records[:transition_idx]]

    def stats(vals):
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - mu)**2 for x in vals) / len(vals))
        return mu, sd

    rms_mean,   rms_sd   = stats(baseline_rms)
    kurt_mean,  kurt_sd  = stats(baseline_kurt)
    p2p_mean,   p2p_sd   = stats(baseline_p2p)
    crest_mean, crest_sd = stats(baseline_crest)

    print(f"\nHealthy baseline (files 0–{transition_idx - 1}, n={transition_idx}):")
    print(f"  RMS:         mean={rms_mean:.6f} g,  std={rms_sd:.6f}")
    print(f"  Kurtosis:    mean={kurt_mean:.4f},  std={kurt_sd:.4f}")
    print(f"  Peak-to-peak: mean={p2p_mean:.4f} g, std={p2p_sd:.4f}")
    print(f"  Crest factor: mean={crest_mean:.4f},  std={crest_sd:.4f}")

    # ── Save baseline stats ────────────────────────────────────────────────────
    stats_path = os.path.join(OUTPUT_DIR, "baseline_stats.txt")
    with open(stats_path, "w") as fh:
        fh.write("Chapter 2 — Bearing 1 Healthy Baseline Statistics (Test 2)\n")
        fh.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write("=" * 60 + "\n")
        fh.write(f"Healthy window: files 0 to {transition_idx - 1} (n={transition_idx})\n")
        fh.write(f"Transition point: file {transition_idx} — {transition_ts}\n\n")
        fh.write(f"{'Feature':<20} {'Mean':>12} {'Std Dev':>12}\n")
        fh.write("-" * 46 + "\n")
        fh.write(f"{'RMS (g)':<20} {rms_mean:>12.6f} {rms_sd:>12.6f}\n")
        fh.write(f"{'Kurtosis':<20} {kurt_mean:>12.4f} {kurt_sd:>12.4f}\n")
        fh.write(f"{'Peak-to-peak (g)':<20} {p2p_mean:>12.4f} {p2p_sd:>12.4f}\n")
        fh.write(f"{'Crest factor':<20} {crest_mean:>12.4f} {crest_sd:>12.4f}\n")
    print(f"Saved baseline stats: {stats_path}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    smooth_brg1_rms  = rolling_median(brg1_rms,  window=15)
    smooth_brg1_kurt = rolling_median(brg1_kurt, window=15)

    fig, (ax_rms, ax_kurt) = plt.subplots(
        2, 1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"hspace": 0.08},
    )

    fig.suptitle(
        "Test 2 — Bearing Health Indicators Over Time\n"
        "Bearing 1 (Outer Race Failure) vs. Bearings 2, 3, 4",
        fontsize=13, fontweight="bold", y=0.98,
    )

    grey_alpha = 0.35
    grey_lw = 0.8

    # ── RMS subplot ───────────────────────────────────────────────────────────
    for lbl, vals in other_rms.items():
        ax_rms.plot(file_indices, vals, color="#bbbbbb",
                    linewidth=grey_lw, alpha=grey_alpha, zorder=1)

    ax_rms.plot(file_indices, brg1_rms, color="#aec6e8",
                linewidth=0.7, alpha=0.6, zorder=2, label="Brg1 (raw)")
    ax_rms.plot(file_indices, smooth_brg1_rms, color="#1f77b4",
                linewidth=1.8, zorder=3, label="Brg1 (smoothed)")

    ax_rms.axvline(transition_idx, color="red", linestyle="--",
                   linewidth=1.5, zorder=5)
    ax_rms.axhline(r_b_mean + 4 * r_b_std, color="#999999",
                   linestyle=":", linewidth=1.0, label=f"Baseline +4σ")
    ax_rms.annotate(
        f"idx={transition_idx}\n{transition_ts[:10]}",
        xy=(transition_idx, brg1_rms[transition_idx]),
        xytext=(transition_idx + 15, brg1_rms[transition_idx] * 1.15),
        fontsize=8, color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
    )
    ax_rms.set_ylabel("RMS (g)", fontsize=10)
    ax_rms.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax_rms.grid(True, alpha=0.3, linewidth=0.5)
    ax_rms.set_xlim(0, len(file_indices) - 1)

    # grey legend entry for other bearings
    from matplotlib.lines import Line2D
    grey_proxy = Line2D([0], [0], color="#bbbbbb", linewidth=1.2, label="Brg 2/3/4")
    handles, labels = ax_rms.get_legend_handles_labels()
    ax_rms.legend(handles + [grey_proxy], labels + ["Brg 2/3/4"],
                  loc="upper left", fontsize=8, framealpha=0.85)

    # ── Kurtosis subplot ──────────────────────────────────────────────────────
    for lbl, vals in other_kurt.items():
        ax_kurt.plot(file_indices, vals, color="#bbbbbb",
                     linewidth=grey_lw, alpha=grey_alpha, zorder=1)

    ax_kurt.plot(file_indices, brg1_kurt, color="#f5b87a",
                 linewidth=0.7, alpha=0.6, zorder=2, label="Brg1 (raw)")
    ax_kurt.plot(file_indices, smooth_brg1_kurt, color="#d4660a",
                 linewidth=1.8, zorder=3, label="Brg1 (smoothed)")

    ax_kurt.axvline(transition_idx, color="red", linestyle="--",
                    linewidth=1.5, zorder=5)
    ax_kurt.axhline(3.0, color="#666666", linestyle=":",
                    linewidth=1.0, label="Gaussian baseline (κ=3)")
    ax_kurt.axhline(k_b_mean + 3 * k_b_std, color="#999999",
                    linestyle=":", linewidth=1.0, label=f"Baseline +3σ")

    ax_kurt.set_ylabel("Kurtosis", fontsize=10)
    ax_kurt.set_xlabel("File index (one snapshot every ~10 minutes)", fontsize=10)
    ax_kurt.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax_kurt.grid(True, alpha=0.3, linewidth=0.5)

    grey_proxy2 = Line2D([0], [0], color="#bbbbbb", linewidth=1.2, label="Brg 2/3/4")
    handles2, labels2 = ax_kurt.get_legend_handles_labels()
    ax_kurt.legend(handles2 + [grey_proxy2], labels2 + ["Brg 2/3/4"],
                   loc="upper left", fontsize=8, framealpha=0.85)

    # ── x-axis tick labels as timestamps (sample every ~100 files) ───────────
    tick_step = 100
    tick_positions = list(range(0, len(file_indices), tick_step))
    tick_labels = [timestamps[i][:10] for i in tick_positions]
    ax_kurt.set_xticks(tick_positions)
    ax_kurt.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    plot_path = os.path.join(OUTPUT_DIR, "health_indicators_test2.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_path}")

    # Return key values for logbook
    return {
        "transition_idx":  transition_idx,
        "transition_ts":   transition_ts,
        "n_baseline":      transition_idx,
        "rms_mean":        rms_mean,
        "rms_sd":          rms_sd,
        "kurt_mean":       kurt_mean,
        "kurt_sd":         kurt_sd,
        "p2p_mean":        p2p_mean,
        "p2p_sd":          p2p_sd,
        "crest_mean":      crest_mean,
        "crest_sd":        crest_sd,
        "rms_at_trans":    brg1_rms[transition_idx],
        "kurt_at_trans":   brg1_kurt[transition_idx],
    }


if __name__ == "__main__":
    result = main()
    print("\n── Key values for logbook ──────────────────────────────────────────")
    for k, v in result.items():
        print(f"  {k:<22}: {v}")
