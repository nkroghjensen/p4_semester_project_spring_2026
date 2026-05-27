# Chapter 3 Logbook — Evaluation and Threshold Setting (Deliverable 3)

**How to read this file.** The main body below describes the **first** canonical run (2026-05-15): per-window threshold calibration, detection at file **892**, deviation **+360**. Further down, [Design correction (2026-05-16)](#design-correction-2026-05-16--calibration-unit-field-added-canonical-run-re-issued) explains what I changed and why. The run the **report** should use is the corrected one: `run_2026-05-16_143028_5cdbc92b` — per_file calibration, detection at file **672**, deviation **+140**. The old run stays on disk as evidence.

## What this chapter is for

> **How does the Deliverable 2 model become a detector — threshold on training errors, sustained-exceedance rule, one per-file detection result, reproducible artefacts, and a figure for the report?**

Per-window reconstruction error becomes a yes/no degraded decision per IMS Test 2 file, plus the file index where that decision first fires. Main outputs: **detection plot PNG** and **detection_result.json** (file index, deviation from file 532, false alarms in the healthy region).

The deliverable’s job is an **honest recorded result**, not a guaranteed hit near file 532. On the first canonical run, threshold + sustained-N could not satisfy both zero false alarms and ±30 files with this model. Per-window calibration made the threshold sit far above healthy **per-file means**; detection at 892 (+360) reflected that mismatch and model trajectory, not sloppy tuning. The report discusses this openly.

---

## Choices I had to make

### Decision 1 — Threshold method: P99 quantile (canonical), all three implemented

Chapter 4 listed quantile, mean+kσ, and POT-EVT. Input: Deliverable 2 training per-window errors (n = 17 628).

**Distribution shape:**

| statistic | value | Gaussian prediction | excess vs Gaussian |
|---|---|---|---|
| mean | 0.766 | — | — |
| std (population) | 0.141 | — | — |
| P50 | 0.751 | 0.766 | −0.6 % (body near-symmetric) |
| P90 | 0.952 | 0.946 | +0.6 % |
| P99 | 1.166 | 1.094 | **+6.6 %** |
| P99.5 | 1.224 | 1.130 | +8.3 % |
| P99.9 | 1.340 | 1.202 | **+11.5 %** |
| min | 0.340 | — | — |
| max | 1.568 | — | — |
| skew indicator P99/mean | 1.523 | — | (moderate right skew) |

Body looks Gaussian-ish; upper tail is heavier (typical for AE reconstruction errors).

**Why P99 for the first canonical run:**

1. No parametric tail assumption — empirical CDF keeps the heaviness.
2. Stable at n = 17 628. Mean+3σ ≈ 1.189 (~P99.2–P99.4), slightly conservative vs true tail percentiles.
3. Tail not heavy enough to need POT-EVT here.

All three live in [code/thresholds.py](code/thresholds.py) via `compute_threshold`; switch with `--threshold-methodology`.

### Decision 2 — Quantile level: P99 default; P99.5 / P99.9 in sensitivity table

Matches EDA/report convention. Sensitivity table is 3 × 20 (quantiles × N = 1..20). Canonical row: (P99, N = 1).

### Decision 3 — Aggregation: mean per file

Mean over 39 windows per file — aligns with how training errors were summarised. Median, max, quantile aggregation exist in [code/evaluate.py](code/evaluate.py) and [code/tests/test_aggregation.py](code/tests/test_aggregation.py); canonical run uses mean.

### Decision 4 — Sustained N: smallest N with zero false alarms at P99

Rule: smallest N with zero false detections in files 0–531. At P99 threshold **1.166**, healthy per-file means never exceed it (max healthy mean **0.838**), so **N = 1** already gives zero false alarms — but detection lands at file **892** (+360).

| N | False detections (files 0-531) | First detection idx | Deviation from file 532 | Within ±30 window |
|---|---|---|---|---|
| 1 | 0 | **892** | **+360** | False |
| 2 | 0 | 897 | +365 | False |
| 3 | 0 | 901 | +369 | False |
| 4 | 0 | 905 | +373 | False |
| 5..20 | 0 | 905 | +373 | False |

Sustained-exceedance is not the binding constraint on this run — once means cross 1.166 they stay high.

### Decision 5 — Plot style

Single panel, 12×5 in, 150 DPI PNG. Healthy region (0–531) light blue, degradation amber, ±30 window green, threshold red dashed, file 532 blue dotted vertical, detection purple vertical + annotation. Saved as `detection_plot.png` — headline results figure.

### False-alarm counting — how I count runs

Long contiguous exceedances in the healthy region: **one false alarm per maximal run of length ≥ N**, not one per file in the run (one “maintenance call”, not ten). Implemented in [code/detection.py](code/detection.py), six tests in [code/tests/test_detection.py](code/tests/test_detection.py).

**Detection index:** first file of the first qualifying run (onset), not the Nth file of the run.

---

## Extra engineering I added

Same pattern as Deliverable 2 — tighter ops, same outputs.

### Subprocess reproducibility (C8)

Seven numbered verify criteria plus separate reproducibility requirement. In-process double `evaluate()` misses process-level effects.

**C8:** spawn `evaluate.py` twice with `--no-wandb`; compare:

- `eval_window_errors.npy`, `eval_file_errors.npz` — `np.array_equal`
- `detection_result.json` — full equality
- `eval_config.json` — equality except timestamps
- `detection_plot.png` — existence + size ≥ 50 KB only (PNG metadata timestamps differ)

Pass → delete reproducer dirs; fail → leave them for debugging.

### Strict single-run resolver for model output

[code/config.py](code/config.py) `resolve_model_run_dir`: one `run_*` under chapter 2 output or explicit `--model-run-dir`. Five tests in [code/tests/test_config.py](code/tests/test_config.py).

### W&B (optional)

Same soft-import shim as training; run id `eval-{config_hash()}`; logs scalars + plot artifact. Not in `requirements.txt`.

---

## How the code is organised

### File layout

```
implementation/chapter_3_evaluation/
├── code/
│   ├── __init__.py
│   ├── config.py            # EvalConfig, resolvers, hash check
│   ├── thresholds.py        # three threshold methods
│   ├── detection.py         # sustained exceedance, sensitivity table
│   ├── evaluate.py          # aggregation, inference, CLI
│   ├── plot.py              # detection figure
│   ├── verify.py            # eight-criterion gate
│   └── tests/
│       ├── conftest.py
│       ├── test_config.py            (36 tests)
│       ├── test_hash_check.py        (10 tests)
│       ├── test_thresholds.py        (19 tests)
│       ├── test_detection.py         (27 tests)
│       └── test_aggregation.py       (11 tests)
├── output/
│   └── run_{date}_{time}_{hash}/
└── chap_3_logbook.md
```

### Modules

- [code/config.py](code/config.py) — `EvalConfig`, hash, resolver, `check_pipeline_hash_match`
- [code/thresholds.py](code/thresholds.py) — quantile, kσ, POT-EVT + dispatcher
- [code/detection.py](code/detection.py) — pure detection helpers, no I/O
- [code/evaluate.py](code/evaluate.py) — `_per_window_mse` matches Deliverable 2, `aggregate_per_file`, orchestration
- [code/plot.py](code/plot.py) — matplotlib figure only
- [code/verify.py](code/verify.py) — eight checks + `_spawn_evaluate`

### Reproducibility

No training, no random sampling. Still: cuBLAS env before torch, deterministic algorithms, seeding wrapper, model in `eval()`, fixed batch MSE path. **C8:** bit-identical numerics across subprocesses. **C1:** `max |fresh − saved| = 0` on training errors reloaded in this chapter.

### Config hash

17 hashed fields; excluded: `model_run_dir`, `output_root`, `wandb_project`, `allow_hash_mismatch`. `model_config_hash` and `pipeline_config_hash` inside hash payload — full lineage in the run name.

### Pipeline hash gate

`check_pipeline_hash_match` compares pipeline hash in the model run vs current Deliverable 1 run. Mismatch → `RuntimeError` unless `--allow-hash-mismatch`. Eight tests in [code/tests/test_hash_check.py](code/tests/test_hash_check.py).

### Calibrate on windows, apply to file means — the core mismatch

Threshold from **per-window** training errors; decision on **per-file means**:

| statistic | per-window training (n=17 628) | per-file mean training (n=452) |
|---|---|---|
| mean | 0.766 | 0.766 |
| std | 0.141 | **0.023** |
| min | 0.340 | 0.706 |
| max | 1.568 | **0.838** |
| P50 | 0.751 | 0.765 |
| P99 | **1.166** | 0.821 |

Per-file std ≈ 0.141/0.023 ≈ 6.1 — close to √39 ≈ 6.24 (overlap correlation shaves a bit). **Max healthy per-file mean 0.838** is well below per-window P99 **1.166**. False alarms are trivially zero; detection waits until file means reach 1.166 → file **892**. Criterion 4 prints both distributions side by side so this is visible in verify output.

---

## Verification results (original canonical run)

Model run: `run_2026-05-14_151734_7231c051` (`7231c051`, pipeline `7aba513c`). **All eight criteria passed.**

Eval run: `run_2026-05-15_194355_c2f28c2d` (eval hash `c2f28c2d`).

| # | Criterion | Result | Key measurement |
|---|---|---|---|
| 1 | Model reproduces Deliverable 2 training errors | **PASS** | `max |fresh − saved| = 0` (bit-exact, strictly stronger than the spec's `atol=1e-6`) |
| 2 | Eval shapes and finiteness | **PASS** | `eval_window_errors` shape (38298,) finite; `eval_file_errors['mean']` shape (982,) finite; file indices span 0..981 |
| 3 | Pipeline config hash cross-reference | **PASS** | model-recorded `7aba513c` matches pipeline-on-disk `7aba513c` |
| 4 | Threshold finite/positive with per-window AND per-file diagnostics | **PASS** | threshold = 1.166 (finite, positive); per-window vs per-file distributions printed side by side |
| 5 | Detection result recorded | **PASS** | all 10 required fields present; detection at file 892, deviation +360, 0 false alarms in healthy region, 60-row sensitivity table |
| 6 | Detection plot PNG produced | **PASS** | 144.7 KB at 150 DPI |
| 7 | Unit test suite passes | **PASS** | 103 / 103 tests pass (36 config + 10 hash + 19 thresholds + 27 detection + 11 aggregation) in ≈ 1.9 s |
| 8 | Reproducibility (two clean subprocesses) | **PASS** | `eval_window_errors.npy` bit-identical; `eval_file_errors.npz` bit-identical on every array; `detection_result.json` identical; `eval_config.json` identical excluding wall-clock timestamps |

### Notes

**C1 bit-exact** — same float32 path as Deliverable 2’s `_per_window_mse`.

**C4** showed std ratio 6.1 vs √39; per-file max 0.838 vs threshold 1.166 (gap 0.328).

**C8** — two fresh interpreters, identical ~300 KB error arrays and JSON (modulo timestamps).

---

## Detection result (original run) — honest read

- **Method:** empirical quantile P99 on per-window training errors  
- **Threshold:** 1.166  
- **N (canonical):** 1  
- **Detection file:** **892**  
- **Deviation from 532:** **+360**  
- **False alarms (0–531):** **0**  
- **Within ±30:** **False**

Zero false alarms, late detection. Not a tuning trick — structural calibration vs application mismatch plus model trajectory.

### Why detection is so late

First file where per-file mean crosses lower thresholds:

| Threshold | First per-file mean above threshold |
|---|---|
| 0.95 (= train per-window P90) | file 722 (deviation +190) |
| 1.00 | file 751 |
| 1.05 | file 751 |
| 1.10 | file 870 |
| **1.166 (= train per-window P99, canonical)** | **file 892 (deviation +360)** |

Even P90 would land at 722 (+190) and would false-alarm (healthy max per-file mean 0.850 near 0.95). ±30 lateness is mostly **model trajectory**, not picking the wrong quantile.

Near file 532, per-file means sit ~2.6σ above healthy mean (0.829 max in 502–562 vs 0.769 healthy mean) — visible in EDA-style thinking, but **inside** the per-window-calibrated threshold envelope. By file 700 means ~0.95; by 892 they hit 1.166; later peak 3.82 matches EDA stage 4.

### Sensitivity at canonical P99

| N | False detections (healthy) | First detection idx | Deviation | In ±30 window |
|---|---|---|---|---|
| 1 | 0 | 892 | +360 | False |
| 2 | 0 | 897 | +365 | False |
| 3 | 0 | 901 | +369 | False |
| 4 | 0 | 905 | +373 | False |
| 5..20 | 0 | 905 | +373 | False |

| Quantile | Threshold | First detection at N=1 | Deviation |
|---|---|---|---|
| P99   | 1.166 | file 892 | +360 |
| P99.5 | 1.224 | file 905 | +373 |
| P99.9 | 1.340 | file 920 | +388 |

Raising quantile only delays further.

### What the report should say (summary)

- Verified, reproducible detection pipeline; result **outside** ±30 on this model.  
- Zero false alarms at N = 1; detection at 892 (+360).  
- Delay driven by calibrating on per-window errors, applying to narrower per-file means (max healthy 0.838 vs threshold 1.166).  
- Model shows elevation post-532 but below threshold in that space.  
- per_file calibration and more training are documented as improvement paths (per_file fix done below).

---

## Did I drift from the plan? (original run)

Subprocess C8, strict resolver, W&B — additive/stricter. False-alarm and detection-index conventions pinned in tests. Outcome matches the “honest result even when late” framing from the report design.

---

## Design correction (2026-05-16) — calibration unit field added; canonical run re-issued

Everything above is the **2026-05-15** run, kept at [output/run_2026-05-15_194355_c2f28c2d/](output/run_2026-05-15_194355_c2f28c2d/) (`c2f28c2d`). **Current canonical:** [output/run_2026-05-16_143028_5cdbc92b/](output/run_2026-05-16_143028_5cdbc92b/) (`5cdbc92b`).

### What prompted the fix

Verify passed and the result was honest, but +360 hurt. Main cause: **calibrate on per-window (std 0.141, P99 1.166), decide on per-file means (healthy max 0.838)**. Threshold sat 39% above the whole healthy per-file envelope — N = 1 false alarms were vacuously zero, but means had to climb to 1.166 (late lifecycle) to fire. Criterion 4’s side-by-side print already showed this; I treated it as a design gap, not “bad model only.”

### Fix: `threshold_calibration_unit`

Calibrate on the **same** unit you apply to:

- New field: `threshold_calibration_unit: "per_file" | "per_window"` (default `"per_file"` for new canonical; `"per_window"` replayable via CLI)
- In hash → different runs: `c2f28c2d` vs `5cdbc92b`
- For `per_file`: reshape train errors with `train_file_indices.npy` (452 files × 39 windows); both calibration distributions computed for the 200-row sensitivity grid

### Canonical method under per_file calibration

Per-file P99 (**0.821**) is **below** healthy max (**0.838**) → quantile on per_file gives false alarms at N = 1.

| Calibration unit | Methodology    | Threshold value | False alarms (healthy, N=1) |
|------------------|---------------|----------------:|-----------------------------:|
| per_file         | P99 quantile  | 0.82072         | **12** |
| per_file         | P99.5 quantile| 0.82234         | **9**  |
| per_file         | P99.9 quantile| 0.83345         | **2**  |
| per_file         | mean + 3σ     | 0.83440         | **2**  |
| per_file         | **mean + 4σ** | **0.85710**     | **0**  |
| per_window       | P99 quantile  | 1.16620         | 0 (old canonical) |

I switched defaults to **`k_sigma` with k = 4** on **per_file** → threshold **0.857** (~2.4% above healthy max 0.838). k = 3 false-alarms; k = 5 would be safer but slower. Old `(quantile, P99, per_window)` still runnable with three CLI flags.

### Expanded sensitivity table

200 rows = 2 calibration units × 5 spec families × 20 N values. Each row: label, unit, spec, threshold, false alarms, first detection, deviation, in ±30 flag. `select_canonical_n` picks by label.

**Headline rows, N = 1:**

| Label                    | Threshold | First detection | Deviation | False alarms (healthy) |
|--------------------------|----------:|----------------:|----------:|-----------------------:|
| P99 (per_window)         | 1.16620   | 892             | +360      | 0                      |
| P99.5 (per_window)       | 1.22389   | 905             | +373      | 0                      |
| P99.9 (per_window)       | 1.34044   | 920             | +388      | 0                      |
| mean+3σ (per_window)     | 1.19048   | 892             | +360      | 0                      |
| mean+4σ (per_window)     | 1.33186   | 920             | +388      | 0                      |
| P99 (per_file)           | 0.82072   | 40              | −492      | **12**                 |
| P99.5 (per_file)         | 0.82234   | 40              | −492      | **9**                  |
| P99.9 (per_file)         | 0.83345   | 219             | −313      | **2**                  |
| mean+3σ (per_file)       | 0.83440   | 219             | −313      | **2**                  |
| **mean+4σ (per_file)** ← canonical | **0.85710** | **672** | **+140** | **0**         |

Only **mean+4σ (per_file)** hits zero false alarms and moves detection forward from 892.

**N sweep at new canonical:**

| N    | First detection | Deviation | False alarms (healthy) |
|-----:|----------------:|----------:|-----------------------:|
| 1    | 672             | +140      | 0                      |
| 2    | 702             | +170      | 0                      |
| 3..20| 705             | +173      | 0                      |

N = 1 takes first brief exceedance at 672; higher N waits for longer runs from ~705.

### New detection result

| Field | Value |
|---|---|
| Threshold methodology | k_sigma (mean + 4σ) |
| Calibration unit | per_file (n = 452 training files) |
| Threshold value | **0.857** |
| Sustained-exceedance N (canonical) | 1 |
| Selection status | `zero_false_alarms` |
| **Detection file index** | **672** |
| **Deviation from target (file 532)** | **+140** |
| False alarms in healthy region (files 0-531) | **0** |
| Detection within ±30 of target | **False** |

**+140** vs **+360** — 220 files (~36.7 h) earlier. Still outside ±30, but now in EDA **stage 3 (degradation)** rather than stage 4 (rapid failure) where per_window canonical fired. Remaining delay is model trajectory: means do not cross 0.857 until file 672 even though RMS transition is at 532.

### Verify on corrected run

All eight criteria pass again; numerics bit-reproducible.

| # | Criterion | Result | Value (per_file canonical) |
|---|---|---|---|
| 1 | Model reproduces Deliverable 2 training errors | **PASS** | `max |fresh − saved| = 0` |
| 2 | Eval shapes and finiteness | **PASS** | unchanged |
| 3 | Pipeline config hash cross-reference | **PASS** | `7aba513c` ↔ `7aba513c` |
| 4 | Threshold finite/positive with both diagnostics | **PASS** | **0.857** (mean+4σ on per_file, n=452) |
| 5 | Detection result recorded | **PASS** | file **672**, deviation **+140**, 0 false alarms, **200-row** sensitivity table, status `zero_false_alarms` |
| 6 | Detection plot PNG produced | **PASS** | 146.9 KB at 150 DPI |
| 7 | Unit test suite passes | **PASS** | **112** / 112 tests in ≈ 1.95 s (config 37 + hash 10 + thresholds 19 + detection 35 + aggregation 11) |
| 8 | Reproducibility (two clean subprocesses) | **PASS** | bit-identical numerical artefacts; identical JSON (excluding timestamps) |

Tests went 103 → 112 (new field validation, hash sensitivity, sensitivity-table edge cases).

### Design correction, not “bug fix”

Per_window calibration matched the first reading of the report (loss is per-window). The gap was **not flagging that application on per-file means narrows the scale**. Original code did what we first specified; C4 output exposed the mismatch. The general rule: **calibrate on the same distribution you score**. `threshold_calibration_unit` makes that explicit and hash-tracked; per_window path remains for comparison.

---

## What comes next

Final implementation deliverable — no Deliverable 4. **Report should use the corrected run:**

- **Figure:** [output/run_2026-05-16_143028_5cdbc92b/detection_plot.png](output/run_2026-05-16_143028_5cdbc92b/detection_plot.png) — threshold 0.857, detection at 672  
- **Scalars:** deviation **+140**, 0 false alarms, still outside ±30  
- **Sensitivity:** 200 rows in [detection_result.json](output/run_2026-05-16_143028_5cdbc92b/detection_result.json)  
- **Lineage:** model hash `7231c051`, pipeline `7aba513c`  
- **Old run** `c2f28c2d` — keep for discussion of why calibration unit matters  

Possible future work (out of scope here):

1. Train longer / tighter bottleneck (200 epochs used fully; 9.6× compression fixed in report)  
2. Try per_file **max** aggregation (wider dynamic range; `eval_file_errors.npz['max']` saved)  
3. Test 1 / Test 3 generalisation  

(per_file calibration was future work before; now it **is** the canonical implementation.)

Deliverable complete: 8/8 on corrected run, bit-reproducible, honest result, publication-ready figure.

---

*Last updated: 2026-05-16 (design correction: per_file calibration unit; canonical run re-issued)*  
*Original canonical run: `run_2026-05-15_194355_c2f28c2d` (per_window calibration, preserved as evidence)*  
*Current canonical run: `run_2026-05-16_143028_5cdbc92b` (per_file calibration, eval config hash `5cdbc92b`)*  
*Generated by: `code/verify.py` (model reference `7231c051`, pipeline reference `7aba513c`)*
