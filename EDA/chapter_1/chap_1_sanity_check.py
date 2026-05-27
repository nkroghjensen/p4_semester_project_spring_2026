"""
Chapter 1 — Can We Trust the Data?
===================================
Sanity-checks all three IMS test sets before any analysis begins.

Checks performed:
  1. File count vs. README expectations
  2. Row count per file (must be exactly 20,480)
  3. Near-zero files (machine stopped — all channels abs mean < 0.01 g AND stdev < 0.01 g)
  4. DC offset check — mean per channel across first 50 files of each test (flag if |mean| > 0.1 g)

Outputs (all written to output/):
  file_check_test1.csv, file_check_test2.csv, file_check_test3.csv
  dc_offset_check.csv
  summary_report.txt
"""

import os
import csv
import statistics
from datetime import datetime

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEST_CONFIGS = {
    "test1": {
        "path": os.path.join(BASE, "1st_test"),
        "n_channels": 8,
        "readme_count": 2156,
        "channel_labels": [
            "Brg1-X", "Brg1-Y", "Brg2-X", "Brg2-Y",
            "Brg3-X", "Brg3-Y", "Brg4-X", "Brg4-Y",
        ],
    },
    "test2": {
        "path": os.path.join(BASE, "2nd_test"),
        "n_channels": 4,
        "readme_count": 984,
        "channel_labels": ["Brg1", "Brg2", "Brg3", "Brg4"],
    },
    "test3": {
        "path": os.path.join(BASE, "3rd_test", "4th_test", "txt"),
        "n_channels": 4,
        "readme_count": 4448,
        "channel_labels": ["Brg1", "Brg2", "Brg3", "Brg4"],
    },
}

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPECTED_ROWS = 20480
STOPPED_THRESHOLD = 0.01   # g — both mean and stdev below this → machine stopped
DC_FLAG_THRESHOLD = 0.10   # g — |mean| above this across first 50 files → DC offset flag
DC_CHECK_FILES = 50


def parse_timestamp(filename):
    """Parse filename like 2003.10.22.12.06.24 into a datetime object."""
    try:
        return datetime.strptime(filename, "%Y.%m.%d.%H.%M.%S")
    except ValueError:
        return None


def load_file(filepath, n_channels):
    """
    Load a tab-separated ASCII file.
    Returns (rows, columns_per_row_list) — rows is a list of lists of floats.
    Raises ValueError if any row cannot be parsed.
    """
    rows = []
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != n_channels:
                # try whitespace split as fallback
                parts = line.split()
            rows.append([float(x) for x in parts])
    return rows


def check_file(filepath, n_channels):
    """
    Returns a dict with:
        row_count, is_truncated, is_stopped, ch_means, ch_stdevs, max_abs_per_ch
    """
    rows = load_file(filepath, n_channels)
    row_count = len(rows)
    is_truncated = row_count != EXPECTED_ROWS

    # per-channel statistics
    ch_means = []
    ch_stdevs = []
    max_abs_per_ch = []

    for ch in range(n_channels):
        col = [rows[r][ch] for r in range(row_count)]
        mean = sum(col) / len(col)
        variance = sum((x - mean) ** 2 for x in col) / len(col)
        stdev = variance ** 0.5
        ch_means.append(mean)
        ch_stdevs.append(stdev)
        max_abs_per_ch.append(max(abs(x) for x in col))

    # "stopped" if every channel has |mean| < threshold AND stdev < threshold
    is_stopped = all(
        abs(ch_means[c]) < STOPPED_THRESHOLD and ch_stdevs[c] < STOPPED_THRESHOLD
        for c in range(n_channels)
    )

    return {
        "row_count": row_count,
        "is_truncated": is_truncated,
        "is_stopped": is_stopped,
        "ch_means": ch_means,
        "ch_stdevs": ch_stdevs,
        "max_abs_per_ch": max_abs_per_ch,
    }


def process_test(test_name, config):
    """Process one test set. Returns (per_file_records, dc_check_records, flags)."""
    test_path = config["path"]
    n_channels = config["n_channels"]
    labels = config["channel_labels"]
    readme_count = config["readme_count"]

    filenames = sorted(os.listdir(test_path))
    actual_count = len(filenames)

    print(f"\n{'='*60}")
    print(f"  {test_name.upper()}  |  path: {test_path}")
    print(f"  README expects {readme_count} files  |  actual: {actual_count}")
    print(f"{'='*60}")

    per_file_records = []
    truncated_files = []
    stopped_files = []

    # DC offset accumulators (first DC_CHECK_FILES files only)
    dc_accumulators = [[] for _ in range(n_channels)]

    for i, fname in enumerate(filenames):
        fpath = os.path.join(test_path, fname)
        ts = parse_timestamp(fname)

        try:
            result = check_file(fpath, n_channels)
        except Exception as e:
            print(f"  ERROR reading {fname}: {e}")
            per_file_records.append({
                "filename": fname,
                "timestamp": str(ts),
                "row_count": -1,
                "is_truncated": True,
                "is_stopped": False,
                **{f"mean_{labels[c]}": "ERROR" for c in range(n_channels)},
                **{f"stdev_{labels[c]}": "ERROR" for c in range(n_channels)},
                **{f"max_abs_{labels[c]}": "ERROR" for c in range(n_channels)},
            })
            continue

        rec = {
            "filename": fname,
            "timestamp": str(ts),
            "row_count": result["row_count"],
            "is_truncated": result["is_truncated"],
            "is_stopped": result["is_stopped"],
        }
        for c in range(n_channels):
            rec[f"mean_{labels[c]}"] = round(result["ch_means"][c], 6)
            rec[f"stdev_{labels[c]}"] = round(result["ch_stdevs"][c], 6)
            rec[f"max_abs_{labels[c]}"] = round(result["max_abs_per_ch"][c], 6)

        per_file_records.append(rec)

        if result["is_truncated"]:
            truncated_files.append(fname)

        if result["is_stopped"]:
            stopped_files.append(fname)

        # accumulate DC check data
        if i < DC_CHECK_FILES:
            for c in range(n_channels):
                dc_accumulators[c].append(result["ch_means"][c])

        # progress indicator
        if (i + 1) % 500 == 0 or (i + 1) == actual_count:
            print(f"  [{i+1}/{actual_count}] files processed...")

    # DC offset summary over first DC_CHECK_FILES files
    dc_check_records = []
    for c in range(n_channels):
        vals = dc_accumulators[c]
        grand_mean = sum(vals) / len(vals)
        flagged = abs(grand_mean) > DC_FLAG_THRESHOLD
        dc_check_records.append({
            "test": test_name,
            "channel": labels[c],
            "mean_over_first_50_files": round(grand_mean, 6),
            "flagged": flagged,
        })
        if flagged:
            print(f"  !! DC OFFSET FLAG: {labels[c]} mean={grand_mean:.4f} g")

    print(f"  Truncated files: {len(truncated_files)}")
    print(f"  Stopped files:   {len(stopped_files)}")

    return per_file_records, dc_check_records, {
        "test": test_name,
        "readme_count": readme_count,
        "actual_count": actual_count,
        "truncated_files": truncated_files,
        "stopped_files": stopped_files,
    }


def write_csv(records, filepath):
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(filepath, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_summary(all_flags, dc_records, output_path):
    lines = []
    lines.append("=" * 70)
    lines.append("CHAPTER 1 — DATA SANITY CHECK SUMMARY")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)

    lines.append("\n── FILE COUNT CHECK ─────────────────────────────────────────────────")
    for flags in all_flags:
        match = "✓ MATCH" if flags["actual_count"] == flags["readme_count"] else "✗ MISMATCH"
        lines.append(
            f"  {flags['test']:6s}  README={flags['readme_count']:5d}  "
            f"Actual={flags['actual_count']:5d}  {match}"
        )

    lines.append("\n── TRUNCATED FILES (row count ≠ 20,480) ────────────────────────────")
    any_truncated = False
    for flags in all_flags:
        for f in flags["truncated_files"]:
            lines.append(f"  {flags['test']:6s}  {f}")
            any_truncated = True
    if not any_truncated:
        lines.append("  None found.")

    lines.append("\n── NEAR-ZERO / MACHINE-STOPPED FILES ───────────────────────────────")
    any_stopped = False
    for flags in all_flags:
        for f in flags["stopped_files"]:
            lines.append(f"  {flags['test']:6s}  {f}")
            any_stopped = True
    if not any_stopped:
        lines.append("  None found.")

    lines.append("\n── DC OFFSET CHECK (|mean| > 0.1 g over first 50 files) ────────────")
    any_dc = False
    for rec in dc_records:
        flag_str = "!! FLAGGED" if rec["flagged"] else "ok"
        lines.append(
            f"  {rec['test']:6s}  {rec['channel']:10s}  "
            f"mean={rec['mean_over_first_50_files']:+.6f} g  {flag_str}"
        )
        if rec["flagged"]:
            any_dc = True
    if not any_dc:
        lines.append("\n  No DC offset flags raised.")

    lines.append("\n── EXCLUSION LIST ───────────────────────────────────────────────────")
    lines.append("  Files recommended for exclusion from all downstream analysis:")
    exclusion_count = 0
    for flags in all_flags:
        for f in flags["truncated_files"]:
            lines.append(f"  EXCLUDE  {flags['test']:6s}  {f}  [REASON: truncated — row count ≠ 20,480]")
            exclusion_count += 1
        for f in flags["stopped_files"]:
            lines.append(f"  EXCLUDE  {flags['test']:6s}  {f}  [REASON: machine stopped — near-zero signal]")
            exclusion_count += 1
    if exclusion_count == 0:
        lines.append("  None.")
    lines.append(f"\n  Total files flagged for exclusion: {exclusion_count}")

    lines.append("\n" + "=" * 70)

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # also print to console
    print("\n")
    for l in lines:
        print(l)


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_flags = []
    all_dc_records = []

    for test_name, config in TEST_CONFIGS.items():
        per_file_records, dc_records, flags = process_test(test_name, config)

        csv_path = os.path.join(OUTPUT_DIR, f"file_check_{test_name}.csv")
        write_csv(per_file_records, csv_path)
        print(f"  Saved: {csv_path}")

        all_flags.append(flags)
        all_dc_records.extend(dc_records)

    dc_csv_path = os.path.join(OUTPUT_DIR, "dc_offset_check.csv")
    write_csv(all_dc_records, dc_csv_path)

    summary_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    write_summary(all_flags, all_dc_records, summary_path)
    print(f"\nSaved: {dc_csv_path}")
    print(f"Saved: {summary_path}")
