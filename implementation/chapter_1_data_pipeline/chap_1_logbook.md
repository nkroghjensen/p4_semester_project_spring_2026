# Chapter 1 Logbook — Data Pipeline (Deliverable 1)

## What this chapter is for

> **How do raw IMS Test 2 vibration files become normalised 154-bin FFT magnitude tensors — reproducibly, with every parameter saved alongside the output?**

Everything downstream depends on this step: training, validation, evaluation, thresholds. If the pipeline is wrong here, every later conclusion is wrong too.

The seven-step flow (load → zero-center → segment → Hanning → rfft → bin-truncate → dB + z-score) came from EDA chapters 1–5 and the report. This logbook is about turning that into tested, persisted code: the choices I still had to make, how verify passed, and what the canonical run looks like.

---

## Choices I had to make

The report fixed the science; a few engineering details were still open. Here is what I picked and why.

### Decision 1 — Save tensors as numpy, not torch

Outputs are `.npy` files plus one `norm_params.npz` for mean/std. I did not add PyTorch to this chapter.

The pipeline only produces data. Saving as numpy keeps the step inspectable (`python -c "import numpy as np; print(np.load(...).shape)"`), portable, and dependency-light. Deliverable 2 loads with `numpy.load` and wraps with `torch.from_numpy` — one line at the model boundary.

### Decision 2 — Config: frozen dataclass + JSON

`PipelineConfig` in [code/config.py](code/config.py) is a frozen `@dataclass`. Frozen fields mean the config cannot mutate mid-run. Serialisation goes through `to_json()` — sorted keys, indented JSON — for both `config.json` on disk and hashing.

A dataclass is easy to work with in the IDE; JSON is readable and hashable. I skipped YAML — no need for anchors or extra deps here.

### Decision 3 — Tests: pytest

`pytest==9.0.3` is in [requirements.txt](../../requirements.txt). Tests live under [code/tests/](code/tests/). `conftest.py` puts the parent `code/` folder on `sys.path` so imports are `from config import ...` / `from pipeline import ...` (avoiding a `code` package name that clashes with the stdlib).

pytest fixtures (`tmp_path`) and parametrisation kept the test suite smaller than an equivalent `unittest` setup.

### Decision 4 — What goes into the config hash

Each run lands in `output/run_{YYYY-MM-DD}_{HHMMSS}_{short_hash}/`. The short hash is the first eight hex chars of `sha256(canonical_json(config))`.

Hashed fields are everything that changes tensor contents: `bearing_col`, `window_size`, `overlap`, `fs`, `freq_max_hz`, `epsilon`, `excluded_files`, `expected_file_count`, `healthy_start`, `healthy_end`, `eval_start`, `eval_end`, `val_fraction`, `seed`.

**Not** hashed: `test_dir` and `output_root` — same experiment on another machine path should keep the same hash. The field list is explicit in `PipelineConfig._HASH_FIELDS` so adding a field is a deliberate choice, not a silent hash break.

---

## FFT bin check — the “within 1 Hz” wording

Verify criterion 3 originally said bin 153’s frequency should be within 1 Hz of 3000 Hz. At default settings (`window_size = 1024`, `fs = 20000`):

- Δf = 19.53125 Hz
- bin 153 → **2988.28 Hz** (11.72 Hz from 3000)
- bin 154 → **3007.81 Hz** (7.81 Hz from 3000)

No integer bin count puts a bin within 1 Hz of 3000 Hz at this resolution; you would need a 20000-sample window (a full file) for that.

**What I actually verify:** the **ceil convention** from EDA chapter 5 — bin 153 strictly below 3000 Hz **and** bin 154 strictly above 3000 Hz. That confirms `n_bins_for(...) = ceil(3000 / Δf) = 154`. [code/verify.py](code/verify.py) implements this two-sided check (around line 124). The old “1 Hz” line was loose wording; the intent was always the ceil rule.

---

## “Three” excluded files vs two on Test 2

EDA chapter 1 lists three stopped-machine files. The third (`2004.04.18.02.42.55`) is **Test 3**, out of scope here.

Defaults exclude only the two Test 2 files: `2004.02.19.06.12.39` and `2004.02.19.06.22.39`. After exclusion: 984 − 2 = **982** files. The pipeline raises `RuntimeError` if the count is not 982, so a bad input folder fails loudly.

---

## How the code is organised

### File layout

```
implementation/chapter_1_data_pipeline/
├── code/
│   ├── __init__.py
│   ├── config.py           # PipelineConfig (frozen dataclass)
│   ├── pipeline.py         # pure functions + run_pipeline
│   ├── verify.py           # 7-criterion verification
│   └── tests/
│       ├── conftest.py
│       ├── test_exclusion.py       (7 tests)
│       ├── test_segmentation.py    (13 tests)
│       ├── test_fft.py             (10 tests)
│       └── test_normalisation.py   (8 tests)
├── output/
│   └── run_2026-05-13_135116_7aba513c/   # canonical verification run
└── chap_1_logbook.md       # this file
```

### Pure functions + one orchestrator

[code/pipeline.py](code/pipeline.py) splits work into small functions (`list_test2_files`, `load_bearing_signal`, `zero_center`, `segment`, FFT steps, z-score, `split_files`, etc.). Each is unit-tested. `run_pipeline` only sequences I/O and persistence — no hidden signal logic.

### Reproducibility

1. **Sorted file lists** — `sorted(os.listdir(...))`; IMS timestamp filenames sort chronologically.
2. **Local RNG only** — split uses `np.random.default_rng(config.seed)`; train/val index arrays are sorted after permute so tensor order follows file index, not permutation order.
3. **Numpy reductions** — no Python-list summation that could drift.

Running `run_pipeline(PipelineConfig())` twice in one session gave **bit-identical** outputs on all eight saved arrays (criterion 6 below).

### Train/val split — by file, not by window

From [code/pipeline.py:286](code/pipeline.py):

```python
rng = np.random.default_rng(seed)              # seed = 42
perm = rng.permutation(np.arange(532))         # healthy file indices
n_val = round(532 * 0.15)                      # = 80
val_file_idx   = np.sort(perm[:n_val])         # 80 sorted file indices
train_file_idx = np.sort(perm[n_val:])         # 452 sorted file indices
```

All 39 windows from one file stay in train or val — overlap cannot leak across the split.

### Normalisation — train stats only

Z-score mean/std come from the **training** healthy subset only, then apply to val and full eval (982 files). Computed once before the eval loop — structurally enforced.

### What a run writes

Under `output/run_{date}_{time}_{hash}/`:

| File | Shape | dtype | Purpose |
|---|---|---|---|
| `train_tensor.npy`      | (17628, 154) | float64 | Autoencoder training data |
| `val_tensor.npy`        | (3120, 154)  | float64 | Early-stopping validation |
| `eval_tensor.npy`       | (38298, 154) | float64 | Full-trajectory evaluation (982 files) |
| `eval_file_indices.npy` | (38298,)     | int32   | Source file index per evaluation window |
| `train_file_indices.npy`| (452,)       | int32   | Healthy file indices used for training |
| `val_file_indices.npy`  | (80,)        | int32   | Healthy file indices held out for validation |
| `norm_params.npz`       | mean (154,), std (154,) | float64 | Reusable for any future inference |
| `config.json`           | — | — | Full configuration record, run timestamp, shapes, split sizes, file list |

---

## Verification results

`code/verify.py` on the real `2nd_test/` directory — **all seven criteria passed**.

| # | Criterion | Result | Key measurement |
|---|---|---|---|
| 1 | End-to-end output shapes | **PASS** | train (17628,154), val (3120,154), eval (38298,154), `n_bins=154` |
| 2 | File counts | **PASS** | 982 files after exclusion, 532 healthy range, 39 windows/file |
| 3 | Bin restriction follows ceil(3000/Δf) convention | **PASS** | bin 153 = 2988.28 Hz, bin 154 = 3007.81 Hz, Δf = 19.53125 Hz |
| 4 | Per-bin z-score: mean ≈ 0, std ≈ 1 | **PASS** | max\|mean\| = 1.15e-13, max\|std-1\| = 5.99e-15 (tolerance 1e-6) |
| 5 | Sanity-check files idx 200 / idx 900 | **PASS** | all finite; healthy max\|z\|=5.83, mean\|z\|=0.76; degraded max\|z\|=6.59, mean\|z\|=0.98 |
| 6 | Reproducibility (two runs, same config) | **PASS** | all 8 persisted arrays bit-identical |
| 7 | Unit test suite | **PASS** | 38 / 38 tests pass (7 exclusion + 13 segmentation + 10 FFT + 8 normalisation) |

### Notes from the run

**Criterion 4** was far inside tolerance — max per-bin |mean| = 1.15 × 10⁻¹³ vs 10⁻⁶ required; max |std − 1| = 5.99 × 10⁻¹⁵. Z-score really does zero-centre to floating-point precision.

**Criterion 5:** healthy file mean |z| = 0.76; degraded file mean |z| = 0.98, max |z| = 6.59. Modest shift, consistent with chapter 5’s +1.34 dB floor lift — the model is meant to see degradation **across many bins/windows**, not as one huge outlier. No NaNs, no crazy z-scores.

**Criterion 6** used `np.array_equal` (strict bytes), not just `allclose` — stronger than I strictly needed, good sign nothing nondeterministic remains.

---

## Did I drift from the plan?

**No, not in behaviour.** The FFT tolerance note and the “three vs two” exclusion wording are documentation clarifications only. The verification run used the default parameter set from the report/EDA.

---

## What comes next

Deliverable 2 reads from a pipeline run directory:

- `train_tensor.npy`, `val_tensor.npy` — training + early stopping
- `norm_params.npz` — inference normalisation
- `eval_tensor.npy`, `eval_file_indices.npy` — full lifecycle eval

You do not need to re-run the pipeline between deliverables if you keep one canonical output. Regenerate with `verify.py` in ~16 s on my dev machine if needed.

---

*Last updated: 2026-05-13*  
*Generated by: `code/verify.py` (configuration hash `7aba513c`)*

---

## Addendum (2026-05-13) — UTC timestamp in `config.json`

After first sign-off I noticed a cosmetic bug in `_persist_run`:

```python
"run_timestamp_utc": run_timestamp.utcnow().isoformat(timespec="seconds"),
```

`datetime.utcnow` is a classmethod — calling it on an instance ignores that instance and returns “now”. So `run_timestamp_utc` in JSON was always the write time, not the run’s timestamp.

**Impact:** cosmetic only. Tensors, hashes, and norm params do not depend on that string. Verify did not catch it because the default run uses `timestamp=None` → `datetime.now()`, so local and buggy UTC strings looked consistent on disk.

**Fix** in [code/pipeline.py](code/pipeline.py):

- Import `timezone`.
- Use `run_timestamp.astimezone(timezone.utc).isoformat(...)` instead.

**Re-run:** `verify.py` again → `run_2026-05-13_135116_7aba513c`. All seven criteria passed. All eight arrays **bit-identical** to the previous run; only JSON timestamp formatting changed. Removed the older directory `run_2026-05-13_125056_7aba513c` so one canonical run remains.
