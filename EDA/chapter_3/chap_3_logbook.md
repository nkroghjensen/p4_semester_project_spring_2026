# Chapter 3 Logbook — What Happens in the Frequency Domain at Degradation Onset?

## Design Decision This Chapter Answers

> **Does degradation manifest at physically meaningful frequencies (BPFO and harmonics), and does this justify using frequency-domain input representations for the deep learning model rather than raw waveforms alone?**

Chapter 2 established *when* Bearing 1 begins to degrade (file 532, Feb 16 2004) and confirmed it through time-domain statistical features (RMS and kurtosis). Chapter 3 now moves one level deeper: *how* does the signal change? Specifically, does the energy growth seen in RMS happen uniformly across all frequencies (a broadband rise) or does it concentrate at specific, physically predictable frequencies tied to the bearing fault geometry?

The answer determines the most appropriate input representation for the deep learning model:
- **Broadband rise only** → raw waveforms or simple RMS features may be sufficient; frequency resolution adds little
- **Energy at specific fault frequencies (BPFO and harmonics)** → a model that can access spectral structure (spectrogram, FFT features) has a mechanistic advantage, because it can learn to attend to the exact frequency bins where physics says the fault signature should appear

---

## Conceptual Background — Why BPFO Appears Where It Does

The Rexnord ZA-2115 bearing geometry at 2000 RPM produces characteristic defect frequencies. The one relevant to Test 2 is **BPFO — Ball Pass Frequency, Outer Race**.

When a defect (a pit or spall) forms on the outer race, every rolling ball hits it as it passes. The rate at which balls pass a fixed point on the outer race is exactly BPFO. For the ZA-2115:

$$\text{BPFO} = \frac{n}{2} \cdot f_s \cdot \left(1 - \frac{d}{D}\cos\alpha\right) \approx 236 \text{ Hz}$$

where n = 16 balls, fₛ = 33.33 Hz (shaft), d = 0.331" (ball diameter), D = 2.815" (pitch diameter), α = 15.17° (contact angle).

Each ball-defect impact creates a brief impulse. When those impulses repeat at 236 times per second, they create periodic energy in the vibration signal — and periodic signals show up as spectral peaks in the FFT at the repetition frequency and its harmonics.

**Harmonics** arise because the impact impulse is not a perfect sinusoid — it is a sharp transient. Mathematically, a periodic series of sharp transients decomposes into a fundamental plus many harmonics. We therefore expect peaks not just at 236 Hz but also at 472, 708, 944 Hz, etc.

**Other reference frequencies on the plots:**
| Frequency | Value | Source |
|-----------|-------|--------|
| FTF (cage) | ~14.8 Hz | Fundamental Train Frequency |
| Shaft | 33.3 Hz | 1× rotation |
| BSF (ball spin) | ~140 Hz | Ball Spin Frequency |
| BPFO | ~236 Hz | Ball Pass Frequency, Outer race |
| BPFI | ~297 Hz | Ball Pass Frequency, Inner race |
| BPFO ×2 | 472 Hz | 2nd harmonic |
| BPFO ×3 | 708 Hz | 3rd harmonic |
| BPFO ×4 | 944 Hz | 4th harmonic |

The shaft frequency at 33.3 Hz should be present in **all three spectra** — healthy, transitional, and degraded — because the shaft is always rotating. Its stable presence across all three files is a sanity check that the FFT is computed correctly.

---

## Processing Pipeline

**Three files selected from Test 2, Bearing 1 (column 0, 0-indexed):**
- File index **~100** — deep in healthy baseline (Feb 12, early experiment)
- File index **~532** — at the transition point (Feb 16 03:12:39)
- File index **~900** — late-stage degradation (well before stopped-machine files)

**Per file:**
1. Load all 20,480 samples from column 0 (Bearing 1)
2. Zero-center: subtract the column mean
3. Apply a **Hanning window** to the full 20,480 samples (reduces spectral leakage — without windowing, sharp frequency discontinuities at the file edges would smear energy across neighboring bins)
4. Compute FFT magnitude spectrum via `scipy.fft.rfft`
5. Convert to dB: 20 × log₁₀(magnitude / max_magnitude) — normalised so the peak of each spectrum is at 0 dB, allowing direct shape comparison across health states
6. Restrict x-axis to 0–2000 Hz (the fault frequencies of interest are all below 1000 Hz; 20 kHz sampling gives 10 kHz Nyquist — far more than needed)

**Frequency resolution:**
20,480 samples at 20,000 Hz → Δf = 20,000 / 20,480 ≈ **0.977 Hz per bin**

This is fine resolution — BPFO at 236 Hz is resolved to within 1 Hz.

**Plot**: Three vertically stacked subplots, shared x and y axes, vertical dashed lines at all defect frequencies, BPFO harmonics annotated.

**Output**: `chapter_3/output/fft_comparison_test2.png` at 150 dpi

---

## Script

**File**: `chapter_3/chap_3_fft_comparison.py`

---

## Results

*Script run: 2026-04-05. Outputs in `output/`.*

**Three files used:**

| Label | File index | Filename | Timestamp |
|-------|-----------|----------|-----------|
| Healthy | 100 | `2004.02.13.03.12.39` | Feb 13 2004, 03:12 |
| Transition | 532 | `2004.02.16.03.12.39` | Feb 16 2004, 03:12 |
| Degraded | 900 | `2004.02.18.16.32.39` | Feb 18 2004, 16:32 |

---

### Absolute spectral values at defect frequencies (mg = milli-g)

All values are absolute FFT magnitudes in milli-g, so they can be compared directly across files without the normalisation artefact.

| Frequency | Healthy (idx 100) | Transition (idx 532) | Degraded (idx 900) | Change |
|-----------|-------------------|----------------------|--------------------|--------|
| Shaft 33.3 Hz | 7.96 mg | 10.65 mg | **12.20 mg** | +53% healthy→degraded |
| Shaft 2× 66.7 Hz | 5.38 mg | 5.90 mg | **7.58 mg** | +41% |
| BSF 139.9 Hz | 2.05 mg | 1.98 mg | 2.13 mg | flat |
| **BPFO 236.4 Hz** | **7.86 mg** | **8.06 mg** | **6.02 mg** | −23% (see note) |
| BPFI 296.9 Hz | 2.01 mg | 1.43 mg | 1.56 mg | flat/variable |
| BPFO×2 472.8 Hz | 1.71 mg | 2.04 mg | **2.70 mg** | +58% |
| BPFO×3 709.2 Hz | 2.07 mg | 1.34 mg | 2.26 mg | variable |
| BPFO×4 945.6 Hz | 2.95 mg | 2.96 mg | **3.64 mg** | +23% |
| Broadband noise floor (500–2000 Hz avg) | 1.11 mg | 1.13 mg | **1.54 mg** | +38% |

---

### Spectral observations

**Healthy file (index 100) — Feb 13 2004:**
The spectrum shows a dominant shaft peak at 33.3 Hz (~8 mg) and a secondary peak at 66.7 Hz (its second harmonic). These are pure rotation signatures — the shaft is always turning, so these are expected and stable. BPFO at 236 Hz is already visible as a distinct peak (~7.9 mg), which is surprising at first glance but makes sense: even a healthy bearing produces a small BPFO-frequency response because of minor load variations as each ball passes through the load zone. The broadband noise floor is ~1.11 mg uniformly distributed between 500–2000 Hz.

**Transition file (index 532) — Feb 16 2004:**
Structurally very similar to the healthy spectrum. The shaft peak strengthens slightly (10.7 mg vs. 7.9 mg). BPFO is marginally higher (8.1 mg vs. 7.9 mg — within noise). The broadband floor is unchanged at 1.13 mg. There is no dramatic spectral event at the transition point — the frequency domain does not show a clear "before/after" split at file 532 the way the time domain did. This is consistent with the Chapter 2 finding that the outer race defect begins as a gradual broadband energy increase, not an impulsive event that would create sharp new spectral lines.

**Degraded file (index 900) — Feb 18 2004:**
Three things change clearly relative to the healthy file:
1. **Shaft harmonics strengthen**: shaft at 33.3 Hz rises to 12.2 mg (+53%), and 2× shaft at 66.7 Hz rises to 7.6 mg (+41%). This indicates that as the outer race fault grows, it is causing the bearing to transmit more of the fundamental rotational vibration energy — the structural coupling between defect and shaft rotation intensifies.
2. **Broadband noise floor rises**: from 1.11 mg to 1.54 mg (+38%), uniformly across 500–2000 Hz. This is the broadband energy increase that drives the RMS rise seen in Chapter 2. It is distributed, not concentrated.
3. **BPFO×2 and BPFO×4 harmonics strengthen**: 472 Hz goes from 1.71 to 2.70 mg (+58%), 945 Hz from 2.95 to 3.64 mg (+23%). This is a subtle but real signal that the BPFO periodicity is growing — energy is appearing at even harmonics of BPFO.

---

### BPFO visibility assessment

| File | BPFO (236 Hz) | BPFO×2 (472 Hz) | BPFO×3 (709 Hz) | BPFO×4 (945 Hz) | Interpretation |
|------|--------------|-----------------|-----------------|-----------------|----------------|
| Healthy (100) | **Present** 7.86 mg | Present 1.71 mg | Present 2.07 mg | Present 2.95 mg | Baseline load-zone modulation — normal |
| Transition (532) | **Present** 8.06 mg | Present 2.04 mg | Reduced 1.34 mg | Stable 2.96 mg | No significant change |
| Degraded (900) | Reduced 6.02 mg | **+58%** 2.70 mg | Stable 2.26 mg | **+23%** 3.64 mg | Energy shifts to harmonics |

The BPFO fundamental (236 Hz) is **present in all three files** — including the healthy file. This is a critical finding: BPFO at 236 Hz is not a defect-specific signature in this dataset. It is a structural resonance of the bearing-shaft system at normal operation. What changes in degradation is not the appearance of a new BPFO peak but rather the **strengthening of BPFO harmonics (especially 2× and 4×)** and the **broadband noise floor rise**.

---

### Shaft frequency sanity check

The shaft frequency at 33.3 Hz is clearly visible as the dominant peak in all three files. Its second harmonic at 66.7 Hz is also stable and present throughout. Both strengthen progressively from healthy to degraded — which makes physical sense as the fault affects load transmission to the shaft. **The FFT is computing correctly.** The shaft frequency behaviour confirms signal integrity.

---

## Conclusions and Impact on Downstream Work

### The degradation signature is primarily broadband, not a clean BPFO spike

The most important finding from Chapter 3 is that the outer race degradation in Test 2 does **not** manifest as a clean, unambiguous BPFO peak appearing from nothing in the degraded files. BPFO at 236 Hz is present from the start (healthy file). What changes in degradation is:

1. **Strengthening of shaft harmonics** — rotating energy bleeds into the vibration more strongly as structural coupling worsens
2. **Broadband noise floor rise** — distributed energy increase across 500–2000 Hz, consistent with widespread surface damage
3. **BPFO harmonic strengthening** — 2× and 4× BPFO grow more than the fundamental

This is the outer race failure physics at work. Unlike inner race defects (which produce clean modulated sidebands) or ball defects (which produce BSF-modulated impulses), outer race defects under constant load produce a **progressive, broadband signature with growing harmonic content** rather than a single dramatic spectral peak.

### What this means for model input representation

The Chapter 3 findings complicate the "frequency domain is obviously better" argument, but do not eliminate it. The correct framing is:

- **A simple BPFO threshold rule would not work** — the BPFO peak is present even when the bearing is healthy. Simple spectral peak detection at 236 Hz would produce false alarms continuously.
- **Raw time-domain RMS alone captured the degradation well** (Chapter 2 result) — so the time domain is not obviously insufficient.
- **However, the broadband noise floor rise and harmonic structure change are learnable patterns** — a model that operates on the full spectrum (0–2000 Hz) can learn that healthy spectra have a flat floor at ~1.1 mg and that the ratio between harmonic peaks and the noise floor stays within a certain range. When that relationship changes (floor rises, harmonics strengthen), the model detects it.
- **The argument for spectral input is therefore probabilistic, not categorical**: a model that sees spectral structure has more information available than one that sees only a single RMS value per snapshot. Whether it needs that information depends on how subtle the early degradation is. For this outer race defect, the early stages were subtle enough that a richer representation should help.

### Practical implication for deep learning model design

The autoencoder input will be more informative as a **spectrogram or FFT-feature vector** than as raw waveform samples, because:
1. The relevant degradation information (broadband floor rise, harmonic ratio change) is more compact and consistent in the frequency domain than in the time domain
2. A 20,480-point raw waveform at 20 kHz is mostly noise — the diagnostic structure is sparse; an FFT concentrates that structure into a few hundred frequency bins
3. Spectrograms additionally capture how the frequency content evolves within a single 1-second file, which could reveal modulation patterns not visible in averaged features

**The model design justified by Chapter 3**: input = FFT magnitude vector or mel-spectrogram, covering 0–2000 Hz at the frequency resolution afforded by the 20,480-point window (≈0.98 Hz/bin). The autoencoder learns the shape of the healthy spectrum. When that shape changes (floor rises, harmonics shift), reconstruction error increases.

---

## Note — Why the Messy Result Is More Valuable Than a Clean One

The Chapter 3 result is more valuable than a clean textbook BPFO spike would have been, and it is worth being explicit about why.

**The textbook expectation** is that a degraded bearing shows a new peak at BPFO that was absent in the healthy file — making fault detection look like a simple spectral threshold rule: watch 236 Hz, raise alarm when it exceeds a threshold. If that had been the result here, bearing fault detection would seem easy, and the motivation for deep learning would be weak.

**What was actually found** is messier and more honest: BPFO is present from the very start because it is a structural characteristic of this bearing-shaft system under constant load. The degradation manifests as a broadband noise floor rise and harmonic strengthening — a shape change in the spectrum, not the appearance of a new isolated peak. A naive threshold at 236 Hz would fire false alarms throughout the entire healthy period. This is exactly the kind of finding that motivates deep learning: what is needed is not a rule but a model that learns the overall shape of a healthy spectrum and flags deviations from that shape.

**The logbook conclusion — spectral input is justified not because BPFO appears from nothing, but because the shape of the healthy spectrum has a learnable signature that degrades in a consistent way — is therefore the correct and defensible argument for an autoencoder on FFT features.**

### A deeper implication: single-snapshot FFT is insufficient at early onset

There is a further subtlety in the Chapter 3 plot that has direct consequences for model architecture. Look at the healthy panel (blue) and the transition panel (orange) side by side. They look remarkably similar. The frequency domain at file 532 — the point that Chapter 2 identified as the onset of detectable degradation in the time domain — does not clearly distinguish itself from the healthy baseline in the single-snapshot FFT.

This gap between what the time domain shows and what the single-file FFT shows is not a failure of either analysis — it is a meaningful observation about the nature of early bearing degradation:

> **Early-stage degradation is distributed and subtle at the single-snapshot level. Detection requires tracking change over time across many snapshots, not just inspecting any individual file.**

At file 532, the broadband floor has barely moved (+0.02 mg, well within normal fluctuation), and the harmonic structure is unchanged. Yet Chapter 2's rolling statistics over the preceding 530 files show a clear departure from the tight healthy baseline of 0.0772 g ± 0.0011 g. The time-domain health indicator accumulated evidence from hundreds of snapshots to detect what is invisible in any one of them.

**This is the argument for sequence-aware architecture.** A model that sees only a single FFT snapshot at file 532 has no reliable basis for flagging it as anomalous — it looks healthy. A model that tracks the trajectory of spectral features across time, or an autoencoder whose reconstruction error is evaluated against a moving healthy reference, can detect the drift before any individual snapshot is dramatically different.

Keep this in mind when writing the methods chapter: the architecture justification is not just "spectral features are richer" — it is "spectral features tracked over time are richer still, because degradation at early onset is a process, not an event."

---

*Last updated: 2026-04-05*
