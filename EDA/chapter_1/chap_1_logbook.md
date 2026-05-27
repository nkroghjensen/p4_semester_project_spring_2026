# Chapter 1 Logbook — Can We Trust the Data?

## Design Decision This Chapter Answers

> **Which files should be included or excluded from all subsequent analysis?**

Everything downstream — feature extraction, health indicator construction, model training — depends on loading the data correctly. Before any analysis can begin, we need to know whether all files are structurally intact, whether any files represent a stopped machine rather than a running one, and whether any channels carry a suspicious constant offset that might pollute statistics.

---

## What We Are Checking and Why

### 1. File count verification
The README states: Test 1 = 2,156 files, Test 2 = 984 files, Test 3 = 4,448 files.
From our pre-work inspection we already know Test 3 actually has **6,324 files** — the experiment ran longer than documented. We verify all counts against the real directory.

### 2. Row count per file
Every file should have exactly **20,480 rows** (1.024 seconds at 20,000 Hz). A file with fewer rows is truncated — either the data acquisition was interrupted mid-snapshot or there was a write error. Such files cannot be used reliably.

### 3. Near-zero amplitude files (machine stopped)
From direct inspection we already know:
- The **last file of Test 2** (`2004.02.19.06.22.39`) reads ≈ ±0.002 g across all channels — the machine had stopped.
- The **last file of Test 3** reads similarly near-zero.

We define "machine stopped" as: **all channels have absolute mean below 0.01 g AND standard deviation below 0.01 g**. These files represent no meaningful vibration and must be excluded from any health-state analysis.

### 4. DC offset check
A DC offset means the channel's mean value is significantly non-zero. For accelerometers, the true mean should be near zero (gravity is not picked up by ICP accelerometers in the horizontal plane). A persistent non-zero mean across the first 50 files of a test can indicate:
- A sensor calibration offset
- Electrical drift
- Gravity component (if sensor was mounted at an angle)

We compute the mean per channel across the first 50 files for each test and flag any channel whose mean exceeds **0.1 g** in absolute value.

---

## Script

**File**: `chapter_1/chap_1_sanity_check.py`

**Outputs**:
- `chapter_1/output/file_check_test1.csv` — per-file: row count, max abs value per channel, mean per channel
- `chapter_1/output/file_check_test2.csv`
- `chapter_1/output/file_check_test3.csv`
- `chapter_1/output/summary_report.txt` — human-readable summary: counts, flags, exclusion list
- `chapter_1/output/dc_offset_check.csv` — mean per channel across first 50 files of each test

---

## Results

*Script run: 2026-04-05. Full output in `output/summary_report.txt`.*

### File count summary

| Test | Expected (README) | Actual on disk | Match |
|------|-------------------|----------------|-------|
| Test 1 | 2,156 | 2,156 | ✓ |
| Test 2 | 984 | 984 | ✓ |
| Test 3 | 4,448 | **6,324** | ✗ — experiment ran longer than documented |

### Truncated files (row count ≠ 20,480)

**None found.** Every single file across all three tests has exactly 20,480 rows. The data acquisition never produced a partial file.

### Near-zero / machine-stopped files

| File | Test | Note |
|------|------|------|
| `2004.02.19.06.12.39` | Test 2 | All channels ≈ ±0.002 g — machine stopped (second-to-last file) |
| `2004.02.19.06.22.39` | Test 2 | All channels ≈ ±0.002 g — machine stopped (last file) |
| `2004.04.18.02.42.55` | Test 3 | All channels ≈ ±0.002 g — machine stopped (last file) |

**Notable**: Test 1 has **no stopped files** even in its final recordings. Bearing 3 was still producing ±5 g spikes right up to the last snapshot — the experiment was not cleanly stopped the way Tests 2 and 3 were.

### DC offset — mean per channel across first 50 files

No channel exceeded the ±0.1 g flag threshold. However, Test 1 shows a consistent, modest negative offset across all 8 channels:

| Test | All channels | Mean range | Flag |
|------|-------------|------------|------|
| Test 1 | Brg1–Brg4 (X and Y) | −0.090 to −0.095 g | No (below 0.10 threshold) — but notable |
| Test 2 | Brg1–Brg4 | −0.002 to −0.003 g | No |
| Test 3 | Brg1–Brg4 | −0.002 to −0.003 g | No |

The Test 1 offset (~−0.09 g, uniform across all channels) is interesting. It is just below the flag threshold, but it is too consistent and uniform across all 8 independent channels to be sensor-specific. This is almost certainly a **systematic offset from the data acquisition card** (NI DAQ 6062E zero-point calibration) rather than a physics phenomenon. It does not indicate a problem with the bearing signals, but it means:
- Any amplitude statistics computed from raw Test 1 values will carry this offset
- Mean subtraction (zero-centering) per channel per file before feature extraction is the correct approach

Tests 2 and 3 show no meaningful offset (~−0.002 g), suggesting the DAQ was recalibrated or a different gain setting was used between the experiments.

### Final exclusion list

| File | Test | Reason |
|------|------|--------|
| `2004.02.19.06.12.39` | Test 2 | Machine stopped — near-zero signal across all channels |
| `2004.02.19.06.22.39` | Test 2 | Machine stopped — near-zero signal across all channels |
| `2004.04.18.02.42.55` | Test 3 | Machine stopped — near-zero signal across all channels |

**Total: 3 files excluded out of 9,464 total.** (0.03% of the dataset.)

---

## Conclusions and Impact on Downstream Work

### The data is structurally clean
No truncated files exist anywhere. The data acquisition ran reliably throughout all three experiments. This is good news — no file-level patching or interpolation is needed.

### Three files are excluded
The two final files of Test 2 and the final file of Test 3 record a stopped machine and carry no vibration information. They are excluded from all subsequent chapters. In practice, when loading a test set for feature extraction, the last file(s) with near-zero amplitude should be dropped from the analysis window.

### Test 3 is larger than documented
6,324 files, not 4,448. The experiment ran 14 days longer than stated. This is not a problem — it means more data. All 6,323 usable files will be included.

### Test 1 has a systematic −0.09 g DC offset
This is below the flag threshold and uniform across all channels, pointing to the DAQ card rather than individual sensors. **Action for Chapter 2 and beyond**: zero-center each channel per file (subtract the per-channel mean of that file) before computing any statistical features. This removes the offset cleanly without discarding any signal content.

### No sensor-level anomalies at startup
No individual channel showed an offset or behaviour inconsistent with the others at the start of any test. The literature-documented "anomalous self-healing" behaviour of Bearing 1 in Test 1 (Gousseau et al., 2016) does not manifest as a structural file-level issue — it will appear as a signal-level pattern that Chapter 2 health indicator construction will reveal.

---

*Last updated: 2026-04-05*
