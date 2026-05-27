# Chapter 5 Logbook — What Window Size and Input Representation Should the Model Use?

## Design Decision This Chapter Answers

> **What are the concrete input dimensions of the autoencoder, and how many training examples does the healthy baseline yield under different windowing schemes?**

Chapters 1–4 were descriptive — mapping the terrain of the data. Chapter 5 is the first prescriptive chapter: it converts the understanding built in those four chapters into concrete engineering choices that will define the autoencoder's architecture.

The two decisions made here are:
1. **Window length** — how many samples per input segment (512, 1024, or 2048)?
2. **Signal representation** — what form does each window take when fed to the model?

These choices are not arbitrary. They follow directly from the preceding chapters and are justified by the empirical evidence already gathered.

---

## Background — Why These Decisions Matter

### The fundamental tension: frequency resolution vs. training set size

The IMS snapshots are each 20,480 samples long (1.024 seconds at 20,000 Hz). The healthy training baseline contains 532 such files. The tension is:

- **Larger windows** → better frequency resolution → easier to see spectral structure → but fewer windows per file → smaller total training set
- **Smaller windows** → worse frequency resolution → coarser spectra → but many more windows per file → larger training set

The frequency resolution of an FFT window is:

$$\Delta f = \frac{f_s}{N} = \frac{20{,}000}{N} \text{ Hz/bin}$$

| Window N | Δf (Hz/bin) | Windows per file (50% overlap) | Training windows (532 files) |
|----------|------------|-------------------------------|------------------------------|
| 512 | 39.06 | ~79 | ~42,000 |
| 1024 | 19.53 | ~39 | ~20,700 |
| 2048 | 9.77 | ~19 | ~10,100 |

The key physical constraint is whether BPFO (236 Hz) and BPFI (297 Hz) remain distinguishable at each resolution. They are 61 Hz apart. At 39 Hz/bin (N=512), that is only 1.6 bins of separation — the two peaks would merge into a single smeared region. At 19.5 Hz/bin (N=1024), separation is ~3 bins — resolvable but tight. At 9.77 Hz/bin (N=2048), separation is ~6 bins — clearly resolvable.

However, Chapter 3 showed that the degradation in Test 2 manifests primarily as a **broadband noise floor rise**, not as sharp isolated BPFO/BPFI peaks. This weakens the case for maximum frequency resolution and means that 1024-sample windows are likely sufficient — the model needs to learn the overall spectral shape, not resolve individual harmonics to the nearest Hz.

### Why FFT magnitude vector is the chosen representation

From the Chapter 4 note: the FFT magnitude vector is the most defensible first choice for this proof of concept because:
- It is compact — a 1024-sample window produces 513 frequency bins, and restricting to 0–3000 Hz uses only ~154 bins
- It is physically interpretable — the healthy shape is a consistent spectral envelope the autoencoder can learn
- It directly connects to the Chapter 3 spectral analysis
- The healthy spectrum is stable enough (Chapter 2 established RMS CV = 1.4%) that the spectral shape should be similarly stable across healthy files

---

## What This Chapter Computes

### Part 1 — Window size comparison plot
File index 200 (healthy), file index 900 (degraded). For window sizes 512, 1024, 2048 (all with 50% overlap, Hanning window): compute FFT of the first window from the healthy file and plot the three spectra stacked vertically (0–3000 Hz). Each subplot annotated with Δf, windows-per-file, and frequency bins up to 3000 Hz. BPFO and BPFI marked.

**Output**: `output/window_size_comparison.png`

### Part 2 — Training set size table
For each window size, compute total windows from the 532 healthy baseline files. This is the number of training examples the autoencoder will have available.

### Part 3 — Representative spectra comparison (1024-sample)
For the recommended 1024-sample window: average all non-overlapping window FFT spectra within the healthy file (index 200) and within the degraded file (index 900). Plot both on the same axes (blue = healthy, red = degraded). This is a concrete visualisation of what the autoencoder input looks like, and what it needs to detect.

**Output**: `output/representative_spectra_1024.png`

---

## Script

**File**: `chapter_5/chap_5_windowing.py`

---

## Results

*Script run: 2026-04-06. Outputs in `output/`.*

**Files used:**
- Healthy: index 200 — `2004.02.13.19.52.39`
- Degraded: index 900 — `2004.02.18.16.32.39`

---

### Part 1 — Window size comparison: BPFO/BPFI resolvability

The BPFO–BPFI gap is 61 Hz (236 Hz vs. 297 Hz). The question is whether each window size can distinguish them as separate peaks.

| Window N | Δf (Hz/bin) | BPFO–BPFI gap in bins | Verdict |
|----------|------------|----------------------|---------|
| 512 | 39.06 | **1.6 bins** | FAIL — peaks merge into one smeared hump |
| 1024 | 19.53 | **3.1 bins** | MARGINAL — peaks distinguishable but tight |
| 2048 | 9.77 | **6.2 bins** | GOOD — peaks cleanly separated |

The visual in `output/window_size_comparison.png` confirms this assessment. At N=512 the 39 Hz/bin resolution is so coarse that BPFO and BPFI sit in adjacent bins with no clear spectral valley between them — they appear as a single broadened peak. At N=1024 the separation is visible but narrow. At N=2048 the two peaks are clearly distinct.

**However**, the key insight from Chapter 3 remains relevant: the degradation in Test 2 is primarily a broadband floor rise, not sharp isolated BPFO/BPFI spikes. The model does not need to resolve individual fault harmonics to 1-bin precision — it needs to learn the overall shape of the healthy spectrum. This means the strict BPFO/BPFI resolution requirement is less binding than it would be for a dataset where fault detection depends on resolving individual harmonic lines.

---

### Part 2 — Training set sizes (50% overlap, 532 healthy files)

| Window N | Δf (Hz/bin) | Windows / file | **Total training windows** | Bins 0–3 kHz |
|----------|------------|---------------|---------------------------|--------------|
| 512 | 39.06 | 79 | **42,028** | 77 |
| **1024** | **19.53** | **39** | **20,748** | **154** |
| 2048 | 9.77 | 19 | **10,108** | 308 |

N=2048 yields only 10,108 training examples — borderline for a neural network. N=512 gives the most examples (42,028) but sacrifices spectral resolution so severely that BPFO and BPFI are indistinguishable. N=1024 sits in the middle: 20,748 training windows, adequate spectral resolution with ~3 bins of BPFO–BPFI separation, and 154 frequency bins as the input vector dimension.

---

### Part 3 — Representative averaged spectra (1024-sample)

Computing the FFT of every non-overlapping 1024-sample window within each file and averaging produces a single stable spectrum per file — the "typical" frequency content of that snapshot.

**Broadband floor comparison (500–2000 Hz median):**

| File | Broadband floor (dB, relative to healthy peak) |
|------|-----------------------------------------------|
| Healthy (idx 200) | −19.28 dB |
| Degraded (idx 900) | −17.95 dB |
| **Floor lift** | **+1.34 dB** |

The +1.34 dB floor lift in the degraded spectrum is the autoencoder's target signal — a consistent elevation of the entire broadband noise floor. It is visible but modest (about a 16% increase in linear amplitude). This confirms the Chapter 3 finding: the degradation signature is real and consistent in the frequency domain, but it requires a model that has learned the precise shape of the healthy spectrum, not just a coarse amplitude threshold.

The plot `output/representative_spectra_1024.png` shows the healthy (blue) and degraded (red) spectra overlaid. The red spectrum sits visibly above the blue across the full 500–3000 Hz range, with shaft harmonic peaks (33 Hz, 66 Hz) particularly elevated — consistent with the Chapter 3 absolute magnitude analysis showing +53% shaft energy increase at degradation.

**This is concretely what the autoencoder must learn to reconstruct**: the blue spectrum. When given the red degraded spectrum, it will attempt to reconstruct blue — and fail — producing elevated reconstruction error. That error is the anomaly signal.

---

## Final Decision

### Chosen window size: **1024 samples**

Justification: sits at the practical optimum — 20,748 training windows (sufficient for a neural network), 19.53 Hz/bin resolution (BPFO and BPFI distinguishable at ~3 bins separation), and 154 frequency bins as the input vector (compact without excessive dimensionality).

### Input vector dimensions: **154 bins** (0–3000 Hz)

First 154 bins of the rfft output from a 1024-sample Hanning-windowed segment at 20 kHz. Restricting to 3000 Hz discards the 3–10 kHz range which Chapter 3 showed to be noise-dominated with no diagnostic content — reducing input dimensionality by half compared to the full rfft output (513 bins) without information loss.

### Total training set size: **20,748 windows**

532 healthy files × 39 windows per file (50% overlap).

### Input pipeline (to be implemented in the model chapter)

```
1. Load file → extract Bearing 1 column → zero-center (subtract column mean)
2. Segment into 1024-sample windows with 50% overlap
3. Apply Hanning window to each segment
4. Compute rfft → take magnitude → first 154 bins (0–3000 Hz)
5. Normalise (dB or z-score) for stable training
6. Shape per training example: (154,) — 1D FFT feature vector
```

---

## Conclusions and Impact on Downstream Work

Every parameter needed to build the autoencoder data loader is now determined by empirical evidence from this EDA. The input pipeline above is not an assumption — each choice is traceable to a specific chapter finding:

- **Zero-centering** ← Chapter 1 (DAQ offset, pipeline consistency)
- **1024-sample window** ← Chapter 5 (BPFO resolvability vs. training set size trade-off)
- **Hanning window** ← Chapter 3 (reduces spectral leakage for FFT accuracy)
- **First 154 bins (0–3000 Hz)** ← Chapter 3 (diagnostic content concentrated below 3 kHz; higher frequencies are noise)
- **50% overlap** ← Chapter 5 (standard augmentation, 20,748 training examples)
- **FFT magnitude vector** ← Chapter 3 + 4 (spectral shape is learnable; broadband floor rise is the signal; raw waveform is redundant)

A simple 1D autoencoder architecture — two or three encoder layers down to a bottleneck of 16–32 dimensions, symmetric decoder — is appropriate for this 154-dimensional input. The 20,748-window training set is sufficient to learn the tight, consistent healthy spectral shape established in Chapter 2.

---

## Note — On the Representative Spectra Plot and What It Actually Shows

The representative spectra plot (`output/representative_spectra_1024.png`) is one of the most important figures produced in this entire EDA, and it deserves a closer reading than a simple floor-rise number conveys.

Look at the red degraded spectrum carefully. It does not sit uniformly above the blue healthy spectrum. It has a **different shape**. New peaks appear at frequencies where the healthy spectrum has valleys — particularly around 900 Hz and above 1000 Hz — and the overall envelope is more jagged and irregular rather than the smooth, consistent curve that characterises the healthy state. This is not just a broadband amplitude shift where every frequency bin is lifted by the same +1.34 dB. The degraded spectrum has structural differences: the spectral shape itself has changed.

This distinction matters enormously for the autoencoder argument. A simple amplitude threshold — "flag if average power exceeds X" — captures the floor rise but misses the shape change. An autoencoder, by contrast, learns to reconstruct the specific shape of the healthy spectrum. When presented with the degraded spectrum, it will not just fail because the amplitude is higher — it will fail because the pattern of peaks and valleys no longer matches what it has learned to expect. The reconstruction error will be elevated both because of the amplitude difference and because of the structural mismatch in shape.

**This means the autoencoder has a richer anomaly signal than any single-feature threshold, and the representative spectra plot is the direct visual evidence for that claim.** When writing the methods chapter, this figure should appear as empirical justification for choosing an autoencoder on FFT features over a simple statistical threshold on RMS or a single spectral band power. The argument is: the healthy state has a learnable shape; the degraded state departs from that shape in ways that are both amplitude-based and structural; only a model that encodes the full spectral shape can detect both dimensions of that departure.

---

*Last updated: 2026-04-06*
