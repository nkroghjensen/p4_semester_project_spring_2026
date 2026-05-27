# Note
See also: project_context.md for the academic framing and dataset selection rationale.

# About the IMS Bearing Data — Pre-Work Documentation

> **Who is this for?** This document is written for someone who has never worked with vibration time series data before. It explains everything — the physical setup, what the data actually is, how it is structured on disk, what the numbers mean, and what quirks to watch out for before touching any code.

---

## 1. The Big Picture — What Is This Data?

This dataset comes from a **run-to-failure bearing experiment** conducted by the **Intelligent Maintenance Systems (IMS) Center** at the University of Cincinnati, with hardware support from **Rexnord Corp**.

The core idea is simple:

> Take four real industrial bearings, spin them at high speed under a heavy load, keep recording vibration data 24/7, and **wait for them to break**. Then look at the recorded data and figure out: could we have seen the failure coming?

This is called **prognostics** — the science of predicting failures before they happen. The IMS data is one of the most widely used benchmark datasets in the world for this kind of research.

---

## 2. The Physical Setup — What Was Actually Built

Here is what the test rig looked like:

```
    AC Motor
        |
   Rub Belts
        |
      SHAFT  ----  rotating at 2000 RPM constantly
        |
  ┌─────┴─────┐
  │           │
 Brg1   Brg2   Brg3   Brg4   ← four bearings on the same shaft
  │           │
  └─────┬─────┘
        |
   Spring mechanism
   (pushing down 6000 lbs of force)
```

Key physical facts:
- **Speed**: 2000 RPM (33.33 rotations per second) — constant throughout every experiment
- **Load**: 6000 lbs radial force applied via a spring. This is a very heavy load — it accelerates wear.
- **Lubrication**: All bearings are force-lubricated (oil is pumped in under pressure)
- **Bearing model**: **Rexnord ZA-2115**, a double-row ball bearing used in industrial machinery
- **All failures occurred after exceeding the designed lifetime** (>100 million revolutions). These are properly worn-out bearings, not artificially induced failures.

### What is a bearing?

A bearing is a mechanical part that lets a rotating shaft spin smoothly inside a fixed housing. It consists of:
- An **inner race** (ring attached to the spinning shaft)
- An **outer race** (ring sitting still in the housing)
- **Rolling elements** (balls, in this case) that roll between the two races
- A **cage** that keeps the balls evenly spaced

When a bearing starts to degrade, tiny pits and cracks form on the races or balls. Each time a ball rolls over a defect, it creates a tiny **impulse** — a quick shock vibration. These impulses repeat at characteristic frequencies that depend on the bearing geometry and rotation speed (more on this in Section 7).

---

## 3. The Sensors — What Was Measured

The vibration was measured using **PCB 353B33 High Sensitivity Quartz ICP accelerometers** — these are industrial-grade sensors that measure **acceleration** (how fast the velocity is changing). Acceleration is the right thing to measure for bearing health because defect impulses show up very clearly in acceleration signals.

**Units**: The values in the data files are in **g** (gravitational acceleration). So `1.0` means 1 × 9.81 m/s².

**Sensor placement differed between tests:**

| Test | Sensors per bearing | Axes |
|------|---------------------|------|
| Test 1 | 2 (one per axis) | X and Y (horizontal and vertical) |
| Test 2 | 1 | Single axis |
| Test 3 | 1 | Single axis |

This is why Test 1 has **8 channels** (4 bearings × 2 axes) while Tests 2 and 3 only have **4 channels** (4 bearings × 1 axis).

---

## 4. The Three Test Runs — Overview

Three completely separate run-to-failure experiments were conducted. Think of each test as a fresh set of four bearings installed and run until at least one fails.

| | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| **Start** | Oct 22, 2003 | Feb 12, 2004 | Mar 4, 2004 |
| **End** | Nov 25, 2003 | Feb 19, 2004 | Apr 18, 2004 |
| **Calendar duration** | ~34 days | ~7 days | ~45 days |
| **Number of files** | 2,156 | 984 | 6,324 (see note) |
| **Channels** | 8 | 4 | 4 |
| **Which bearing failed** | Bearing 3 (inner race) + Bearing 4 (roller element) | Bearing 1 (outer race) | Bearing 3 (outer race) |
| **Data size on disk** | ~2.4 GB | ~523 MB | ~3.3 GB |

> **Note on file count**: The README says 4,448 files for Test 3, but the actual folder contains **6,324 files**. The test apparently ran longer than originally documented — ending April 18 instead of April 4. Always trust the actual files over the README.

> **Note on folder structure**: Test 3 is nested inside `3rd_test/4th_test/txt/`. This is likely an artifact of how the data was originally organized by the researchers. The actual data lives in that `txt` subfolder.

---

## 5. The Files — How the Data Is Stored

### File naming

Every file is named with a timestamp:

```
2003.10.22.12.06.24
 YYYY.MM.DD.HH.MM.SS
```

This timestamp tells you **exactly when the 1-second snapshot was captured**.

### File format

Each file is a plain **ASCII text file** (no headers, no labels, just numbers). Inside:

- Each **row** is one measurement point in time
- Each **column** is one sensor channel
- Values are separated by **tabs**

Example from the very first file of Test 1 (`2003.10.22.12.06.24`):
```
-0.022   -0.039   -0.183   -0.054   -0.105   -0.134   -0.129   -0.142
-0.105   -0.017   -0.164   -0.183   -0.049    0.029   -0.115   -0.122
-0.183   -0.098   -0.195   -0.125   -0.005   -0.007   -0.171   -0.071
...
```

8 columns = 8 channels (all four bearings, X and Y axes each).

### File dimensions

- **Rows per file**: always exactly **20,480** rows
- **Sampling rate**: **20,000 Hz** (20,000 measurements per second)
- **Duration per file**: 20,480 ÷ 20,000 = **1.024 seconds** of vibration

So each file is literally a 1-second snapshot of what all four bearings were doing at that moment.

### Recording interval

Files are captured every **10 minutes** (roughly). The first 43 files of Test 1 were taken every **5 minutes** instead. After that, all tests use 10-minute intervals.

This means: between any two consecutive files, the machine ran for ~10 minutes but you only have ~1 second of data. The other 9 minutes and 59 seconds were not recorded. You are seeing **periodic snapshots**, not a continuous stream.

---

## 6. Channel-to-Bearing Mapping

This is critical to get right. The wrong column = the wrong bearing.

### Test 1 (8 channels)

| Column | Channel | Bearing | Axis |
|--------|---------|---------|------|
| 1 | Ch 1 | Bearing 1 | X |
| 2 | Ch 2 | Bearing 1 | Y |
| 3 | Ch 3 | Bearing 2 | X |
| 4 | Ch 4 | Bearing 2 | Y |
| 5 | Ch 5 | Bearing 3 | X |
| 6 | Ch 6 | Bearing 3 | Y |
| 7 | Ch 7 | Bearing 4 | X |
| 8 | Ch 8 | Bearing 4 | Y |

**Bearings that failed**: Bearing 3 (inner race) and Bearing 4 (roller element).

### Tests 2 and 3 (4 channels)

| Column | Channel | Bearing |
|--------|---------|---------|
| 1 | Ch 1 | Bearing 1 |
| 2 | Ch 2 | Bearing 2 |
| 3 | Ch 3 | Bearing 3 |
| 4 | Ch 4 | Bearing 4 |

**Test 2 failure**: Bearing 1 (outer race)
**Test 3 failure**: Bearing 3 (outer race)

---

## 7. The Physics — Why Do Failing Bearings Look Different?

### Normal vibration

A healthy bearing running at 2000 RPM produces relatively low-amplitude, somewhat random-looking vibration. The values hover in a small range (typically ±0.5 to ±1.0 g in this dataset when healthy).

### Defect vibration

When a bearing develops a crack or pit on a race or ball:
1. Each time a rolling ball hits the defect, it creates a sharp **impact** (impulse)
2. These impacts repeat at a characteristic frequency that depends on bearing geometry
3. The vibration amplitude grows over time as the defect spreads

### Bearing defect frequencies for the ZA-2115 at 2000 RPM

Using the bearing's published geometry (16 balls, 15.17° contact angle, 2.815" pitch diameter, 0.331" ball diameter):

| Frequency name | Abbreviation | Value |
|---------------|-------------|-------|
| Shaft (rotation) frequency | 1× | **33.33 Hz** |
| Ball Pass Frequency, Outer race | BPFO | **~236 Hz** |
| Ball Pass Frequency, Inner race | BPFI | **~297 Hz** |
| Ball Spin Frequency | BSF | **~140 Hz** |
| Fundamental Train Frequency (cage) | FTF | **~15 Hz** |

- **BPFO**: How many times per second the rolling balls pass over a defect on the **outer race**. Outer race defects produce a regular pulse at this rate.
- **BPFI**: Same for the **inner race**. Inner race defects also appear modulated at the shaft frequency (because the defect rotates in and out of the load zone).
- **BSF**: Frequency at which a defect on a **ball** creates an impact.
- **FTF**: Frequency of the cage (the part that holds the balls in place) rotating.

The **sampling rate of 20,000 Hz** allows detecting up to 10,000 Hz — more than enough to capture the fundamental defect frequencies and many of their harmonics.

### What degradation looks like in the numbers

Looking at actual values from the data:

| File | Bearing 3 (Ch5) max amplitude | Status |
|------|------------------------------|--------|
| First file of Test 1 (Oct 22) | ±0.78 g | Healthy |
| Last file of Test 1 (Nov 25) | ±5.00 g | Failed (inner race defect) |

The amplitude grew by **more than 6×** from start to end. Bearing 4 also showed elevated values (~1.0 g max) while Bearings 1 and 2 stayed low (~0.8 g), which aligns perfectly with the failure report.

---

## 8. The Recording Gaps — An Important Quirk

The data is **not continuous in calendar time**. There are gaps:

### Test 1 gaps (weekends and breaks)

| Days present | Implied gap |
|-------------|-------------|
| Oct 22–23 | No gap |
| Oct 24–28 | **5 days missing** (weekend + extra days off) |
| Oct 29–Nov 1 | No gap |
| Nov 2 | **1 day missing** |
| Nov 3 | Present |
| Nov 4–6 | **3 days missing** (weekend) |
| Nov 7 onwards | Mostly continuous |

These gaps happened because the experiment was **paused over weekends and public holidays** — the file timestamps jump forward in calendar time when recording resumed. The README acknowledges this: *"Larger intervals of time stamps (showed in file names) indicate resumption of the experiment in the next working day."*

**This matters for analysis**: If you plot vibration vs. time naively using calendar time, these gaps will appear as flat periods. When working with this data you should be aware that "snapshot number" (file index) is often a more meaningful x-axis than "calendar time" unless you explicitly handle the gaps.

### Test 2 — no gaps

Test 2 ran February 12–19, 2004 with all 8 days continuously represented. Files are spaced every exactly 10 minutes. No weekends interrupted this short test.

### Test 3 — no gaps

Test 3 ran March 4 through April 18, 2004, with all 45 days accounted for. This is the longest and most complete test.

---

## 9. File Counts vs. README — Discrepancies

| Test | README says | Actual on disk |
|------|------------|----------------|
| Test 1 | 2,156 files | **2,156** ✓ |
| Test 2 | 984 files | **984** ✓ |
| Test 3 | 4,448 files | **6,324** ✗ |

Test 3 has significantly more files than documented. The end date in the README is April 4, 2004, but files exist all the way through **April 18, 2004**. The test ran 14 days longer than the README states. Trust the files.

---

## 10. Data Quality Notes

### The "zeroed-out" end files in Tests 2 and 3

Looking at the very last files in Tests 2 and 3:

- **Test 2 last file**: all channels read essentially `±0.002 g` — flat noise. The bearing had fully seized or the data acquisition stopped cleanly.
- **Test 3 last file**: same pattern — near-zero values across all channels.

Compare this to Test 1's last file, where Bearing 3 (Ch5) is still showing ±5 g spikes. This suggests the experiments may have been stopped at different points relative to catastrophic failure.

### Value saturation in Test 1

The maximum value seen in the last file of Test 1 is exactly **±5.000 g**. This is likely the **clipping limit of the data acquisition card** (NI DAQ Card 6062E). When values hit exactly ±5.000, the signal was saturated — the actual vibration may have been even larger. This is important: near the end of Test 1, the true vibration amplitude of Bearing 3 is unknown because it clipped the sensor range.

### The 2-minute vs. 5-minute early files in Test 1

The very first file of Test 1 starts at `12:06:24`, and the second is at `12:09:13` — that is only ~3 minutes. The README says the first 43 files were taken every 5 minutes, but in practice the exact intervals vary slightly (3–5 minutes). After file 43 everything settles into 10-minute intervals.

---

## 11. Summary — Quick Reference Card

```
IMS Bearing Dataset — Cheat Sheet
═══════════════════════════════════════════════════════

EQUIPMENT
  Bearings:    4 × Rexnord ZA-2115 (double-row ball bearings)
  Speed:       2000 RPM (constant)
  Load:        6000 lbs radial
  Sensors:     PCB 353B33 ICP accelerometers
  Units:       g (gravitational acceleration)

PER FILE
  Format:      Tab-separated ASCII, no header
  Rows:        20,480
  Duration:    1.024 seconds of vibration
  Interval:    ~10 minutes between snapshots

EACH EXPERIMENT
  ┌────────┬────────────────┬──────────────┬───────┬───────────────────────┐
  │ Test   │ Date range     │ Duration     │ Files │ Failure               │
  ├────────┼────────────────┼──────────────┼───────┼───────────────────────┤
  │ Test 1 │ Oct–Nov 2003   │ ~34 days     │ 2,156 │ Brg3 inner race       │
  │        │                │              │       │ Brg4 roller element   │
  ├────────┼────────────────┼──────────────┼───────┼───────────────────────┤
  │ Test 2 │ Feb 12–19 2004 │ 7 days       │   984 │ Brg1 outer race       │
  ├────────┼────────────────┼──────────────┼───────┼───────────────────────┤
  │ Test 3 │ Mar–Apr 2004   │ ~45 days     │ 6,324 │ Brg3 outer race       │
  │        │ (3rd_test/4th_ │ (README says │       │ (README says 4,448)   │
  │        │ test/txt/)     │ Apr 4 end)   │       │                       │
  └────────┴────────────────┴──────────────┴───────┴───────────────────────┘

CHANNEL MAP
  Test 1:  Col1=Brg1-X, Col2=Brg1-Y, Col3=Brg2-X, Col4=Brg2-Y,
           Col5=Brg3-X, Col6=Brg3-Y, Col7=Brg4-X, Col8=Brg4-Y
  Tests 2&3: Col1=Brg1, Col2=Brg2, Col3=Brg3, Col4=Brg4

DEFECT FREQUENCIES (ZA-2115 @ 2000 RPM)
  Shaft:  33.3 Hz   BPFO: ~236 Hz
  FTF:    14.8 Hz   BPFI: ~297 Hz   BSF: ~140 Hz

WATCH OUT FOR
  ✗ Gaps in Test 1 (weekends/holidays — no data recorded)
  ✗ Test 3 is in a nested subfolder: 3rd_test/4th_test/txt/
  ✗ Test 3 has 6,324 files, NOT 4,448 as stated in the README
  ✗ Signal saturation at ±5.000 g in late Test 1 (Ch5/Bearing 3)
  ✗ Last files of Tests 2 & 3 are near-zero (sensor/machine stopped)
```

---

## 12. Suggested Mental Model Before Coding

Think of this dataset like a **medical heart-rate monitor for four machines running simultaneously**:

- Instead of recording continuously, it takes a **1-second ECG clip every 10 minutes**
- There are four "patients" (bearings) all monitored simultaneously
- The experiment runs for weeks until one (or more) patients "has a heart attack" (bearing failure)
- Your job is to analyze those clips and find early warning signs of the failure — looking backwards from the moment of failure to see when the anomaly first appeared

Each file = one 1-second snapshot at a specific point in time.
Each column = one bearing (or one axis of one bearing).
Each row = one acceleration measurement, 1/20,000th of a second after the previous one.

The **time axis within a file** (rows) is microscopic: 1.024 seconds total.
The **time axis across files** (file names) is macroscopic: days to weeks.

Both axes matter and they are used for completely different types of analysis.

---

*Generated April 2026. Based on direct inspection of raw data files and the IMS Readme Document.*
*Reference: Hai Qiu, Jay Lee, Jing Lin. "Wavelet Filter-based Weak Signature Detection Method and its Application on Roller Bearing Prognostics." Journal of Sound and Vibration 289 (2006) 1066–1090.*
