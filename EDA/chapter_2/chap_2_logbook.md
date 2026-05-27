# Chapter 2 Logbook — What Does Healthy Look Like?

## Design Decision This Chapter Answers

> **What file range constitutes the healthy training set for the autoencoder, and what numerical properties define the normal operating envelope?**

This is arguably the most important design decision in the entire project. The autoencoder will be trained exclusively on "healthy" vibration data, and it will learn to reconstruct that data well. When it later sees degraded data, reconstruction error rises — that is the anomaly signal. But this only works if the training set is genuinely clean. If degrading snapshots are accidentally included in the training window, the model learns that degradation is "normal" and its anomaly detector becomes blind to exactly the early stages we care most about.

Finding the boundary between healthy and degrading operation is therefore not a cosmetic step — it determines the quality of everything downstream.

---

## Conceptual Background — What RMS and Kurtosis Tell You

Two features are computed in this chapter. They measure different things and are sensitive at different stages of bearing degradation.

### RMS (Root Mean Square)

RMS measures the overall energy level of the vibration signal. For a set of samples \( x_1, x_2, ..., x_N \):

$$\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} x_i^2}$$

In a healthy bearing, RMS is low and stable — background mechanical vibration at a roughly constant level. As damage spreads across the bearing surface (pitting, spalling, material fatigue), more energy is continuously injected into the vibration signal and RMS climbs. Importantly, RMS responds to **widespread damage** — it stays flat during the earliest micro-defect stage and rises steeply only once the fault has grown enough to affect every rotation. RMS is the late-stage indicator.

### Kurtosis

Kurtosis measures the impulsiveness of the signal — how "spiky" it is relative to its average energy:

$$\text{Kurtosis} = \frac{\frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})^4}{\left(\frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})^2\right)^2}$$

For a perfectly Gaussian (normal) signal — which is approximately what a healthy, smooth-running bearing produces — kurtosis equals exactly **3.0**. This is the theoretical baseline. When the very first microscopic spall forms on a race and a rolling ball hits it, the impact creates a sharp, brief impulse spike. This spike has an outsized effect on the fourth moment (numerator) relative to its effect on variance (denominator), causing kurtosis to jump — sometimes to 5, 8, or higher — even when the spall is too small to affect RMS meaningfully. Kurtosis is therefore the **early-stage indicator**.

The full degradation story the two features tell together:
1. **Early stage**: kurtosis rises while RMS stays flat → first micro-defect impulses appearing
2. **Middle stage**: kurtosis peaks then starts to fall as damage spreads and impulses merge into broadband noise; RMS begins to climb
3. **Late stage**: kurtosis paradoxically approaches 3 again while RMS is at its highest → widespread, distributed damage

This is why both are needed. A model trained only on the truly stable period (before kurtosis first moves) will be most sensitive to early faults.

### Additional features computed (for completeness)

- **Peak-to-peak**: max(signal) − min(signal). Sensitive to isolated extreme spikes.
- **Crest factor**: peak / RMS. Another impulsiveness measure. High in early damage, falls as damage spreads (similar arc to kurtosis).

---

## What We Are Doing

**Focus**: Test 2 only — Bearing 1 (column 1), which develops an outer race defect.

**Files used**: All 982 files after excluding the 2 stopped-machine files from Chapter 1 (`2004.02.19.06.12.39` and `2004.02.19.06.22.39`).

**Pre-processing**: Per-file zero-centering — subtract the per-channel mean of each file from all samples in that channel before computing any feature. This removes any constant DAQ offset and ensures features reflect signal dynamics, not baseline level. Test 2's offset is negligible (~−0.002 g) but the step is applied for pipeline consistency with Test 1.

**Feature extraction**: For each of the 982 files and all 4 channels, compute: RMS, kurtosis, peak-to-peak, crest factor. Save to CSV.

**Visualization**: Two vertically stacked subplots sharing the x-axis (file index 0–981):
- Top: RMS over time — Bearing 1 in colour, Bearings 2/3/4 in light grey
- Bottom: Kurtosis over time — same colour scheme

A vertical dashed red line marks the identified transition point (first sustained upward drift in either RMS or kurtosis for Bearing 1).

**Output**:
- `output/features_test2.csv` — all features, all channels, all files
- `output/health_indicators_test2.png` — the plot at 150 dpi

---

## Script

**File**: `chapter_2/chap_2_health_indicators.py`

---

## Results

*Script run: 2026-04-05. Full outputs in `output/`.*

### Identified transition point

The algorithm scanned for the first index where a sustained window of 15 consecutive files all exceeded the baseline mean + 3σ (kurtosis) or baseline mean + 4σ (RMS). Kurtosis fired first:

| Property | Value |
|----------|-------|
| File index | **532** |
| Timestamp | **2004-02-16 03:12:39** |
| Calendar position | Day 4 of 7 (experiment started Feb 12) |
| RMS at transition | 0.0822 g |
| Kurtosis at transition | 3.50 |

The experiment ran from Feb 12 to Feb 19 (982 usable files). The transition occurs at roughly **54% through the experiment** — Bearing 1 spent about 4 days healthy and 3 days degrading before the machine stopped.

### Healthy baseline statistics for Bearing 1 (files 0–531, n=532)

| Feature | Mean | Std Dev | Notes |
|---------|------|---------|-------|
| RMS (g) | 0.077235 | 0.001094 | Extremely stable — CV ≈ 1.4% |
| Kurtosis | 3.4180 | 0.0943 | Just above Gaussian (3.0) — consistent with light mechanical background |
| Peak-to-peak (g) | 0.7663 | 0.0620 | |
| Crest factor | 5.2301 | 0.4992 | |

The RMS baseline is **exceptionally tight** — a coefficient of variation of just 1.4%. This is good news for an autoencoder: the healthy state is highly consistent, and the model will have a very sharp normal-operating envelope to learn from.

The kurtosis baseline sitting at 3.42 (slightly above the Gaussian 3.0) is normal for mechanical systems — there is always a small amount of background impulsiveness from machine structure. It is stable enough to treat as healthy.

### Observations from the plot

The `output/health_indicators_test2.png` plot reveals the full degradation story clearly:

**RMS subplot (top)**:
- Bearing 1 is flat and indistinguishable from the other three bearings from file 0 to approximately file 532.
- After file 532, RMS climbs steadily and separates unmistakably from Bearings 2, 3, and 4, which remain flat throughout.
- The rise is not sudden — it is a smooth, progressive increase consistent with spreading damage on the outer race.
- The final RMS values (near file 980) are substantially higher than the baseline, confirming full outer race damage.

**Kurtosis subplot (bottom)**:
- Bearing 1's kurtosis is flat around 3.4 for the first ~530 files.
- At the transition point it begins a modest rise, peaking around file 550–600, then continues elevated.
- The kurtosis signal is noisier than RMS (as expected — it reacts to individual impulse spikes), which is why the raw line shows scatter while the smoothed median line captures the trend.
- Bearings 2, 3, and 4 remain at baseline kurtosis throughout — this confirms Bearing 1's deviation is bearing-specific, not a systemic machine change.

**Important nuance**: In this dataset the kurtosis rise at transition is modest (3.42 → 3.50 at the marked point), not the dramatic jump sometimes described in textbook examples. This reflects that the outer race defect in Test 2 begins as a gradual progression rather than a sudden spall event. The RMS eventually becomes the more decisive indicator for this particular failure mode — but it fires later.

---

## Conclusions and Impact on Downstream Work

### Healthy training window: files 0–531

The autoencoder training set for Test 2 should use **files 0 through 531** (532 files). This covers 4.4 days of confirmed healthy operation with no upward trend in either RMS or kurtosis.

Using this window the autoencoder will learn:
- A stable RMS envelope centred at 0.077 g ± 0.001 g
- A kurtosis profile near 3.42 ± 0.09
- The full waveform patterns corresponding to normal outer-race-healthy bearing operation

If the autoencoder is later presented with files 532 onward, reconstruction error should progressively rise — slowly at first (early degradation), then sharply as the damage spreads.

### The healthy window is surprisingly tight

RMS standard deviation of 0.001 g across 532 files is remarkably consistent. This is a property of the controlled constant-speed, constant-load experimental setup — there are no variable loads or duty cycles to introduce non-stationarity. This makes Test 2 an ideal training environment: the autoencoder does not need to learn a wide distribution, just a narrow, well-defined one.

### Bearings 2, 3, 4 as a "negative control"

The grey lines in the plot show that the other three bearings stay completely flat throughout the entire experiment. This is important confirmation that the transition in Bearing 1 is real bearing degradation, not a systemic machine event (like a load change or temperature shift). It also means that if a future model were run on Test 2 as a whole and flagged Bearings 2, 3, and 4 as anomalous, that would be a false alarm to investigate.

### What this means for the autoencoder architecture

The input to the autoencoder in later chapters will be derived from this same feature pipeline (or raw windowed waveforms). Either way, the healthy training set is now precisely defined: 532 files, Feb 12–16, 2004. This boundary is firm.

---

## Note — Why Kurtosis Is Quiet Here (and Why That Matters for Chapter 3)

Looking at the plot after the fact, something important stands out: the kurtosis panel is considerably noisier than the RMS panel, and the transition at file 532 is far less visually dramatic in kurtosis than in RMS. The logbook attributes this to "gradual progression," but it is worth being more precise about the physics — because it will directly affect how to interpret the frequency domain in Chapter 3.

**Outer race defects behave differently from inner race defects in the time domain.**

When the defect is on the outer race, it sits in a fixed position in the load zone. Every single ball passes over it on every revolution. The contact is constant and repetitive. As a result, the energy increase is smooth and progressive — each revolution adds a little more, the signal grows steadily, and RMS climbs as a clean monotonic trend. There is no sharp, impulsive "snap" on each ball pass — just a widening of the overall vibration envelope. This is why RMS is the decisive indicator for this failure mode.

Inner race defects behave oppositely. The defect rotates with the shaft, spending part of each revolution in the high-load zone and part in the low-load zone. Each time it enters the load zone and a ball hits it, the impact is sharp and concentrated — a genuine impulse. Kurtosis is sensitive to exactly this: a sudden spike against a quiet background. That is the geometry that causes early kurtosis jumps.

**The practical implication for Chapter 3 (frequency domain):**

For an outer race defect, the fault signature in the frequency spectrum will appear at the BPFO (Ball Pass Frequency, Outer race) and its harmonics — approximately 236 Hz for the ZA-2115 at 2000 RPM. Because the energy increase is smooth rather than impulsive, this spectral peak will grow in amplitude over time but may not be dramatically elevated in early degradation files. The Chapter 3 FFT analysis should therefore compare a late-stage degraded file against the healthy baseline to see whether the BPFO peak is present, rather than expecting it to be obvious in the earliest degradation files.

Keep this in mind: **RMS rose cleanly, kurtosis was quiet — this is the outer race signature. Chapter 3 will look for its frequency fingerprint.**

---

*Last updated: 2026-04-05*
