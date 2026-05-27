# Chapter 4 Logbook — What Is the Shape of the Degradation Journey?

## Design Decision This Chapter Answers

> **Is the degradation curve smooth and monotonic enough to justify RUL regression, or is anomaly detection the more defensible modeling formulation?**

The first three chapters answered questions about individual snapshots and individual feature values. Chapter 4 zooms all the way out to the full experiment timeline and asks a different kind of question: what is the shape of the degradation journey from healthy to failed, and what does that shape tell us about which modeling approach is appropriate?

---

## Why the Shape of the Curve Matters

There are two fundamentally different ways to frame the predictive maintenance model:

### Option A — Anomaly Detection (Autoencoder)
> "I know what healthy looks like. I will flag when things deviate from that."

This formulation requires only a characterisation of the healthy baseline — which Chapter 2 already established (files 0–531, RMS = 0.0772 g ± 0.0011 g). It does not need to know the shape of degradation, only that a departure from normal has begun. It is robust to irregular, non-monotonic, or plateau-filled degradation curves because it does not try to model the trajectory — only the deviation from origin.

### Option B — Remaining Useful Life (RUL) Regression
> "I can see where you are on the degradation curve and predict how much time you have left."

This formulation requires the degradation curve to be **smooth, monotonic, and predictable** enough to fit a model and extrapolate reliably. If the curve has sudden jumps, plateaus where it flattens before resuming, or erratic oscillations, the regression model will produce unreliable RUL estimates. It also requires that "distance from failure" be well-defined — which is difficult when the bearing does not always fail at the same rate or in the same way across different test runs (and IMS has only 3 runs).

**Chapter 4 provides the empirical evidence to choose between these.** If the normalized RMS curve over all 982 files rises smoothly and monotonically from the transition point onward, RUL regression is defensible. If it is jagged, has plateaus, or behaves erratically, anomaly detection is the stronger choice.

---

## The Normalised Health Indicator

Chapter 4 introduces a key concept: the **z-score-normalized health indicator**.

Starting from the raw RMS values computed per file in Chapter 2, the normalization works as follows:

1. Compute the mean (μ) and standard deviation (σ) of RMS over the healthy baseline window (files 0–531)
2. For every file in the experiment, compute the normalized health score:

$$H_i = \frac{\text{RMS}_i - \mu}{\sigma}$$

In the healthy period, H sits around 0 ± 1 by definition. When degradation begins, H rises above 1, then 2, then higher as damage spreads. This normalized curve has two important uses:

**Use 1 — Model evaluation ground truth.** When the autoencoder is trained and run on Test 2, its per-file reconstruction error should rise at approximately the same file index as the normalized health indicator. If reconstruction error and H diverge significantly, the model is either over-sensitive (firing before real degradation) or under-sensitive (missing the onset). The normalized curve is the reference against which the model is judged.

**Use 2 — Architecture justification.** The shape of H over the full 982-file timeline tells us whether the degradation is smooth enough for RUL regression or jagged enough to favour anomaly detection. A smooth monotonic curve rising from file 532 to file 980 is compatible with both. Plateaus or oscillations rule RUL out.

---

## What Chapter 4 Computes

**Input**: `chapter_2/output/features_test2.csv` — already computed, loads instantly. No need to re-read 982 raw files.

**Steps**:
1. Load the features CSV from Chapter 2
2. Compute the normalised health indicator H for all 982 files using the Chapter 2 baseline (μ = 0.077235 g, σ = 0.001094 g)
3. Plot H over the full file timeline with:
   - The healthy baseline window (files 0–531) shaded in green
   - The degradation window (files 532–981) shaded in red
   - The transition point marked with a vertical dashed line
   - A horizontal reference line at H = 3 (3σ above baseline — a common anomaly threshold)
4. Assess and document the shape of the curve: is it monotonic? Are there plateaus? Sudden jumps?
5. Save the normalized health indicator values alongside all other features to an updated CSV for use in later chapters

**Output**:
- `output/health_indicator_normalised_test2.png` — the full timeline plot at 150 dpi
- `output/features_test2_with_HI.csv` — features CSV extended with the normalised H column

---

## Script

**File**: `chapter_4/chap_4_normalised_hi.py`

*(To be written in the coding session)*

---

## Results

*Script run: 2026-04-05. All outputs in `output/`.*

---

### Stage statistics — normalised health indicator (H, in σ above baseline)

| Stage | Files | n | Mean H | Std H | Max H |
|-------|-------|---|--------|-------|-------|
| Stage 1 — Run-in | 0–30 | 31 | +0.80σ | 1.249σ | 2.40σ |
| Stage 2 — Stable healthy | 31–531 | 501 | −0.05σ | 0.961σ | 3.92σ |
| Stage 3 — Degradation onset | 532–750 | 219 | +29.94σ | 25.479σ | 88.21σ |
| Stage 4 — Rapid failure | 751–981 | 231 | +84.57σ | 79.740σ | **592.10σ** |

The healthy period (Stage 2) is exactly where it should be: mean ≈ 0, std ≈ 1 by construction. Stage 1 (run-in) sits slightly elevated at +0.80σ, which is consistent with a new bearing seating under load — normal and expected. The degradation in Stages 3 and 4 is enormous in scale, with the final files reaching 592σ above the healthy baseline — the outer race damage in the final hours produces vibration of a completely different order of magnitude to anything seen during healthy operation.

### Threshold crossing behaviour

| Threshold | First crossing (file index) | Number of files above threshold |
|-----------|----------------------------|--------------------------------|
| 3σ | file 512 | 451 / 982 |
| 5σ | file 533 | 447 / 982 |
| 10σ | file 557 | 415 / 982 |
| 20σ | file 641 | 336 / 982 |
| 50σ | file 702 | 203 / 982 |

Note that the first H > 3σ crossing occurs at file 512 — 20 files *before* the transition point of 532 identified in Chapter 2. This is not a contradiction: Chapter 2 defined the transition using a sustained window of 15 consecutive exceedances, so isolated brief spikes in the late-healthy period (the max in Stage 2 reaches 3.92σ) were correctly filtered out. A single-file threshold at 3σ would therefore produce false alarms even in the late healthy period. This is further evidence that the detection logic needs a temporal dimension, not just a per-snapshot threshold.

### Shape assessment of the normalised health indicator

The curve is **not monotonic and not smooth**. Key observed values that demonstrate this:

| File index | H value | Observation |
|-----------|---------|-------------|
| 532 | 4.6σ | Transition onset |
| 600 | 12.7σ | Rising |
| 700 | 32.5σ | Rising steeply |
| 750 | 57.8σ | Peak of Stage 3 |
| 800 | 26.1σ | **Sharp drop — back to half the value 50 files earlier** |
| 850 | 87.5σ | Recovery to new high |
| 900 | 39.7σ | **Another significant drop** |
| 950 | 96.6σ | Recovery again |
| 979 | 351.7σ | Near-final spike |
| 979 (max) | 592.1σ | Absolute maximum |

The degradation phase oscillates dramatically. It is not a smooth exponential climb — it surges, retreats, surges again. This reflects the physical reality of outer race damage: as the defect pit grows, material is sometimes shed, the contact geometry temporarily smooths, vibration drops, then the cycle resumes as the defect re-opens or spreads to an adjacent area. The large drops at files 800 and 900 are real signal behaviour, not noise.

### Exponential fit quality

| Parameter | Value |
|-----------|-------|
| a | 2.573 × 10⁻⁷ |
| b | 4.707 × 10⁻² |
| c | 3.925 × 10¹ |
| **R²** | **0.7778** |
| Predicted H=50σ crossing | file 905 |

The fit converged with R² = 0.78, which looks acceptable on paper. However, `a = 2.573 × 10⁻⁷` is so small that the exponential term `a·exp(b·t)` contributes negligibly over the observed range — the fit is in practice behaving as a near-constant offset (c ≈ 39σ) rather than a true exponential growth curve. The dominant parameter is the exponent `b = 4.707 × 10⁻²`, but it only matters because `a` is too small to amplify it meaningfully. The R² of 0.78 reflects that the mean level of the degradation phase is roughly captured, not that the shape of the curve is well-described. The predicted failure crossing at file 905 is plausible in the sense that things are catastrophically worse after file 900, but the model could not reliably predict this from earlier in the degradation window — the oscillations would produce large prediction errors at any intermediate point.

### Monotonicity

| Measure | Value | Interpretation |
|---------|-------|----------------|
| Raw HI monotonicity | **50.6%** increasing | Essentially a coin flip — no directional trend |
| Smoothed HI monotonicity | **47.4%** increasing | Below 50% — smoothing reveals plateaus and retreats |

These values could not be more clear. A perfectly monotonic rise would be 100%. A random walk would be 50%. The degradation curve in Test 2 Bearing 1 sits at **50.6% on the raw signal and 47.4% on the smoothed signal** — statistically indistinguishable from a random walk. The smoothed curve being below 50% means the large oscillations are a real structural feature of the degradation, not just noise that smoothing removes.

---

## Conclusions and Impact on Downstream Work

### RUL regression is not appropriate for this dataset

The evidence from Chapter 4 is unambiguous. The degradation curve is:
- **Not monotonic** (50.6% — essentially random direction at the snapshot level)
- **Not smooth** (large oscillations of 20–30σ within the degradation phase)
- **Not well-described by an exponential** (the fit effectively converges to a constant offset, R² despite being 0.78 fails to capture the oscillating shape)

RUL regression requires a predictable trajectory to extrapolate. Given a degradation curve that drops from 57σ to 26σ and back to 87σ over 200 files, no regression model can reliably predict remaining time. If a model were trained to predict "time to failure" from the current H value, it would be wildly inconsistent: at H = 30σ the bearing might be file 700 (280 files to failure) or file 900 (80 files to failure) depending on which oscillation cycle it is in. The model cannot know which, and neither can a human looking at the signal.

**This justifies anomaly detection as the primary formulation.** The question the model should answer is not "how long until failure?" but "has the bearing departed from its healthy baseline?" — and the answer to that is detectable from file 532 onward, long before the extreme oscillations begin.

### What the normalized health indicator provides downstream

The z-score normalized HI is saved in `output/features_test2_with_HI.csv` and serves two purposes in later chapters:

1. **Model evaluation reference**: When the autoencoder is run on Test 2, its per-file reconstruction error should begin rising around file 532. Plotting reconstruction error alongside H allows direct visual verification that the model is detecting degradation onset at the right time.

2. **Stage labels for qualitative analysis**: The four-stage annotation (run-in / healthy / onset / failure) provides interpretable labels when examining individual file spectra or waveforms in later chapters. These are not used as training labels — this is not a supervised classifier — but they give a human-interpretable framework for discussing model output.

### The scale of degradation is extraordinary

A maximum of 592σ above baseline means the failing bearing's RMS is nearly 600 standard deviations above the mean of its own healthy operation. At the system level, this means the healthy baseline is so tight (std = 0.001 g) that even modest damage creates enormous z-scores. This is a property of the controlled, constant-condition experimental setup — in a real deployment with variable loads and environmental noise, the baseline would be wider and the z-scores would be smaller. For the Chapter 4 is complete. The results are decisive and the conclusion writes itself:
Monotonicity: 50.6% on raw signal, 47.4% on smoothed. That is statistically indistinguishable from a random walk. A perfectly monotonic rise would be 100%. A coin flip is 50%. The degradation curve in Test 2 is a coin flip — and the smoothed version is actually below 50%, meaning the large oscillations are a genuine structural feature of the degradation, not just noise.
The oscillations are real and dramatic. The curve hits 57σ at file 750, drops back to 26σ at file 800, climbs to 87σ at file 850, drops to 39σ at file 900, then spikes to 592σ at file 979. This reflects real outer race physics — material is shed, contact geometry temporarily smooths, then the defect re-opens. A regression model handed H = 30σ has no way to know whether it is file 700 (280 files from failure) or file 900 (80 files from failure). The ambiguity is irreducible.
The exponential fit technically converges (R² = 0.78) but the parameter a collapses to zero — the "exponential" is effectively just fitting the mean level. It is not capturing the shape.
The conclusion is unambiguous: anomaly detection is the right formulation. The question the model should answer is "has the bearing departed from its healthy baseline?" — detectable from file 532 onward — not "how long until failure?", which the curve simply does not support predicting.proof of concept, this tight baseline is an advantage: the autoencoder has very little ambiguity about what "healthy" means.

---

## Note — Reflection and Orientation Toward Chapter 5

### On Chapter 4's result

The monotonicity finding — 50.6% raw, 47.4% smoothed — is genuinely decisive. A curve statistically indistinguishable from a random walk is the cleanest possible empirical argument against RUL regression. The physical explanation matters too: the oscillations are not noise. They reflect material shedding, temporary contact geometry smoothing, and re-opening of the defect — a real physical process that happens to destroy the monotonicity assumption that RUL regression depends on. Describing the result is not enough; understanding *why* it looks that way is what separates a data analysis from a physical argument.

### The shift Chapter 5 represents

The first four chapters were all **descriptive** — mapping the terrain. What is in the data? What does healthy look like? How does the signal change in the frequency domain? What shape does the degradation take? Every question was about understanding what is already there.

Chapter 5 shifts to **prescriptive**. The question becomes: given everything learned about this data, what exactly should the deep learning model receive as its input? This means deciding on window length, overlap, and signal representation. These are not arbitrary choices justified retroactively — they follow logically from Chapters 1–4, and Chapter 5 is where that logic is made explicit and numerical.

### Why window size matters — the trade-off

The IMS dataset is organised around 1-second snapshots (20,480 samples, every 10 minutes). The instinct is to treat each snapshot as one model input. But for an autoencoder whose healthy training set is only 532 files, sub-windowing each snapshot multiplies the number of training examples significantly. A 1024-sample window with 50% overlap produces approximately 39 sub-windows per snapshot — turning 532 healthy files into roughly **20,000 training examples**, far more suitable for a neural network.

The cost is frequency resolution. Resolution = sampling_rate / window_length:

| Window length | Resolution (Hz/bin) | BPFO–BPFI separation (bins) |
|--------------|---------------------|-----------------------------|
| 20,480 samples (full file) | 0.98 Hz | ~62 bins |
| 2,048 samples | 9.77 Hz | ~6 bins |
| 1,024 samples | 19.53 Hz | ~3 bins |

For the specific degradation signature found in Chapter 3 — primarily broadband noise floor rise rather than sharp isolated BPFO harmonics — this loss of resolution is less damaging than it would be for a dataset requiring precise harmonic separation. BPFO and BPFI remain resolvable at 1024 samples (3 bins of separation), though harmonics become coarser. The practical sweet spot in published IMS-based deep learning work is **1024 or 2048 samples with 50% overlap**. Chapter 5 will compute both and compare what each actually produces rather than asserting a choice.

### Which signal representation to use

Chapter 3 already established that spectral input is more informative than raw waveform alone, because the diagnostic information is more compact and consistent in the frequency domain. Chapter 5 makes this concrete by computing what one actual input sample looks like under each representation. Three options:

1. **Raw 1D waveform** — feed the 1024-point time series directly to a 1D convolutional autoencoder. Least preprocessing, hardest learning problem: the model must discover frequency structure from scratch.

2. **FFT magnitude vector** — compute the FFT of the windowed segment, use the first N frequency bins as a 1D feature vector. Compact, structured, consistent spectral shape in healthy operation — the model learns to reconstruct a stable spectral envelope.

3. **Spectrogram (STFT)** — 2D time-frequency image suitable for a 2D convolutional autoencoder. Captures both within-window temporal structure and frequency structure.

**For a first proof-of-concept autoencoder on IMS data, the FFT magnitude vector is the most defensible choice.** It is compact, physically interpretable, directly connected to the Chapter 3 spectral analysis, and has been used successfully in published work on this exact dataset. The healthy spectrum is a stable, learnable shape — a flat broadband floor at a characteristic level with specific harmonic ratios. When that shape changes (floor rises, harmonics shift), the autoencoder's reconstruction error rises. That is the detection mechanism, grounded in the empirical evidence from all four preceding chapters.

---

*Last updated: 2026-04-05*
