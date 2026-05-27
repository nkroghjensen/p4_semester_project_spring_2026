# Chapter 2 Logbook — Model and Training Loop (Deliverable 2)

## What this chapter is for

> **How is the chapter 4 autoencoder (154 → 64 → 32 → 16 → … → 154) trained on Deliverable 1’s tensors, with reproducible weights and a clear link back to the pipeline run?**

This deliverable produces the trained model and per-window reconstruction errors. **Thresholds and detection are not here** — that is Deliverable 3.

Architecture (154→64→32→16 bottleneck, leaky ReLU, linear output, MSE, Adam) was fixed in the report. My job was the engineering underneath: frozen config with upstream hashes, deterministic training, verify script, optional W&B, and a reproducibility check that actually spawns separate processes.

---

## Choices I had to make

### Decision 1 — Dropout: two layers (symmetric), not three

The report said dropout after each leaky ReLU in encoder and decoder, but **not** before the bottleneck and **not** after the output linear. That sentence has two readings:

**Reading A (literal):** only skip dropout before the bottleneck; you still get dropout after decoder L2 → **three** dropout modules.

**Reading B (symmetric):** skip dropout before **both** non-activated linears (bottleneck and output) → **two** dropouts — after encoder L1 and decoder L1 only.

I went with **Reading B**. Clearer wording would have been: *dropout after each leaky ReLU except the ones right before the bottleneck and the output linear.*

If training looked overfit later, Reading A would be the obvious fallback. Three tests in [code/tests/test_model.py](code/tests/test_model.py) (`test_encoder_topology_reading_b`, `test_decoder_topology_reading_b`, `test_total_dropout_module_count_is_two`) lock the topology so it cannot drift back by accident.

### Decision 2 — DataLoader workers: zero

`num_workers=0`. Training data is ~17 628 × 154 float64 ≈ 21 MB — fits in RAM. Sync loading is fast enough. More workers add worker RNG seeding and determinism headaches for no gain at this scale.

### Decision 3 — Early stopping on validation loss

Monitor **validation** reconstruction error (80 files × 39 windows = 3 120 windows — stable epoch signal). Training loss is available via `early_stopping_monitor="train"` but the canonical run uses val.

### Decision 4 — Logging: stdout + JSON + optional W&B

`training_history.json` is required output. I also print one line per epoch to stdout and log to Weights & Biases when it is installed. The three paths do not interfere: stdout is fire-and-forget, JSON is written once at the end, W&B failures are caught.

---

## Extra engineering I added

These tighten reliability without changing what the deliverable **outputs**.

### Subprocess reproducibility check (C6)

Criterion 6 wants two identical training runs. Calling `train()` twice **inside one Python process** can miss bugs: module-level caches, global RNG, one-shot torch deterministic setup.

**What I did:** real CLI on `train.py`; last stdout line is the output directory. `verify.py` runs it twice via `subprocess` with `--no-wandb`, then compares:

- `model.pt` — `torch.equal` on every tensor
- `reconstruction_errors.npz` — `np.array_equal`
- `training_history.json` — all fields except `elapsed_s` (wall clock is not reproducible)
- `model_config.json` — all fields except UTC/local timestamps

On pass, reproducer dirs are deleted; on fail, they are **left for debugging**.

### Strict single-run resolver for the pipeline output

“Pick the newest `run_*` folder” fails silently if two runs sit in `chapter_1_data_pipeline/output/`. [code/config.py](code/config.py) `resolve_pipeline_run_dir`: exactly one `run_*` → use it; zero or many → `RuntimeError` and ask for `--pipeline-run-dir`. Four tests in [code/tests/test_config.py](code/tests/test_config.py).

### Weights & Biases (optional, soft dependency)

W&B is additive — never blocks training.

- Init after seeding, before model build; run id = `config.config_hash()`; `resume="allow"`
- Per-epoch metrics; end-of-run histograms + `sanity_check.txt` artifact
- Any import/auth/network error → no-op shim + warning
- `torch.manual_seed` again after `wandb.init` (extra safety; C6 still bit-exact with `--no-wandb`)
- `wandb` **not** in `requirements.txt`; opt-in: `pip install wandb` + `wandb login`
- `wandb_project` not in the config hash (tracking only)

---

## How the code is organised

### File layout

```
implementation/chapter_2_model_training/
├── code/
│   ├── __init__.py
│   ├── model.py             # AutoEncoder nn.Module
│   ├── config.py            # ModelConfig, resolvers
│   ├── train.py             # training loop, EarlyStopper, W&B, CLI
│   ├── verify.py            # seven-criterion gate
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── test_model.py            (17 tests)
│       ├── test_config.py           (51 tests)
│       └── test_early_stopping.py   (11 tests)
├── output/
│   └── run_{date}_{time}_{hash}/    # canonical run artefacts
└── chap_2_logbook.md
```

### Modules

- [code/model.py](code/model.py) — model only; constructor validates shapes
- [code/config.py](code/config.py) — frozen config, hash, JSON, pipeline resolver, `read_pipeline_config_hash`
- [code/train.py](code/train.py) — `EarlyStopper`, seeding, W&B shim, `train()`, CLI
- [code/verify.py](code/verify.py) — seven checks + `_spawn_train` for C6

### Reproducibility

1. `CUBLAS_WORKSPACE_CONFIG=:4096:8` before `import torch`
2. `torch.use_deterministic_algorithms(True)` — nondeterministic ops raise
3. `_seed_everything` before allocations
4. DataLoader `generator=torch.Generator().manual_seed(seed)`; val loader `shuffle=False`
5. Best weights kept as deep-copied CPU state dict; restored before saving errors

History includes **epoch 0** (loss before any Adam step) so “final val < epoch 0 val” is unambiguous.

### Config hash

18 fields hashed; excluded: `pipeline_run_dir`, `output_root`, `wandb_project`. Library versions recorded in JSON but not hashed. `pipeline_config_hash` **inside** the hashed payload ties each model run to a specific pipeline run.

---

## Verification results

End-to-end verify against pipeline run `run_2026-05-13_135116_7aba513c` (hash `7aba513c`). **All seven criteria passed.**

Canonical model run: `run_2026-05-14_151734_7231c051` (model hash `7231c051`).

| # | Criterion | Result | Key measurement |
|---|---|---|---|
| 1 | Forward pass on a single (154,) window | **PASS** | input `(154,)` → output `(154,)`, all finite |
| 2 | All required output artefacts present | **PASS** | 5/5 artefacts present, history length 201 (200 epochs + baseline), final val_loss = 7.849 × 10⁻¹ (finite) |
| 3 | Final val loss < val loss at epoch 0 | **PASS** | epoch 0 val = 1.0088 → best val = 0.7846 at epoch 197 (improvement: 22.2 %) |
| 4 | Train recon-error distribution well-formed | **PASS** | n = 17 628 windows, all finite; mean = 7.663 × 10⁻¹, std = 1.414 × 10⁻¹; P50 = 0.751, P90 = 0.952, P99 = 1.166, P99.9 = 1.340 |
| 5 | File 200 reconstructs sensibly | **PASS** | file 200 fell in **val** subset under seed 42; 39 windows; per-window mean = 7.564 × 10⁻¹, sitting at **P51.5** of the training distribution; per-window max = 1.152 (below training P99.9 of 1.340) |
| 6 | Reproducibility (two clean subprocesses) | **PASS** | `model.pt` bit-identical (every tensor via `torch.equal`); `reconstruction_errors.npz['train']` and `['val']` bit-identical; `training_history.json` identical excluding wall-clock `elapsed_s`; `model_config.json` identical excluding wall-clock timestamps |
| 7 | Unit test suite | **PASS** | 79 / 79 tests pass (17 model + 51 config + 11 early-stopping) in ≈ 1 s |

### Lab notes

**No early stopping fired.** Val loss still improved slowly to epoch 197 (best 0.7846), three epochs before `max_epochs=200`. Thin oscillation in the last ~30 epochs. Typical for a tight healthy distribution — no clear overfit signal. Marginal gain per epoch at the end was tiny (~5 × 10⁻⁴); 200 epochs seems a reasonable budget.

**File 200** landed at **P51.5** of the training error distribution — basically median healthy behaviour on a **validation** file. Per-window max 1.152 sits between training P90 (0.952) and P99 (1.166).

**C6 was byte-identical** across two fresh Python processes — strongest check that determinism scaffolding works.

---

## Did I drift from the plan?

**No change to deliverable outputs.** Subprocess C6, strict resolver, and W&B are stricter or additive, not weaker. Dropout Reading B was an ambiguity call, documented above and pinned in tests.

---

## What comes next

Deliverable 3 consumes `run_2026-05-14_151734_7231c051/`:

- `model.pt` + `model_config.json` — reload for inference
- `reconstruction_errors.npz` — threshold calibration
- `pipeline_config_hash` = `7aba513c` — must match the pipeline run used for eval

Full eval uses `eval_tensor.npy` from Deliverable 1. Re-train only if you intentionally change pipeline or hyperparameters. Regenerate via `verify.py` in ~2.5 min CPU if needed.

---

*Last updated: 2026-05-14*  
*Generated by: `code/verify.py` (model configuration hash `7231c051`, pipeline reference `7aba513c`)*
