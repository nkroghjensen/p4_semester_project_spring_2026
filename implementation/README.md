# Implementation (Deliverables 1–3)

This folder is the main project code: data pipeline, autoencoder training, and evaluation/detection for IMS Test 2. It is structured in three chapters (or deliverables) that match the report appendices.

## How to read this folder

Start with the logbooks — they record what I built, what I ran, and why:

- `chapter_1_data_pipeline/chap_1_logbook.md` — windowing, FFT, z-score, train/val split
- `chapter_2_model_training/chap_2_logbook.md` — architecture, training loop, canonical model run
- `chapter_3_evaluation/chap_3_logbook.md` — thresholds, detection, design corrections

Each chapter has a `code/` directory (source + tests + `verify.py`) and an `output/` folder with run artefacts. The logbooks tie those runs to the written report; if code output and a logbook disagree, trust the logbook and the figures in the report.

## AI use and my role

I used AI heavily to scaffold this implementation — boilerplate, test structure, verify scripts, and repetitive I/O. That is different from the EDA scripts: here I also **coded, ran, tested, and debugged** the result until it matched what the report describes.

What I did myself:

- Defined the pipeline and model design (from EDA conclusions and the report)
- Ran `verify.py` and pytest per chapter; fixed failures (config hashes, calibration bugs, reproducibility)
- Chose and recorded canonical run directories in the logbooks
- Reviewed outputs against saved artefacts, not just “green tests”

I am not claiming I wrote every line from scratch. I **am** claiming I understand what each deliverable does, that the canonical runs in the logbooks are real, and that the engineering decisions in the logbooks and report are mine.

## Running the code (roughly)

From each chapter’s `code/` directory:

```bash
python verify.py          # end-to-end checks; prints PASS/FAIL
python -m pytest tests/ -v
```

Deliverable 2 needs a Deliverable 1 run directory; Deliverable 3 needs a Deliverable 2 run. Each CLI prints its output directory as the last line of stdout. Dependencies are pinned in `../requirements.txt`.

## Note on specification files

During development I used working-contract markdown files — per-chapter `design_specification.md` copies and three root `*_specification.md` files under `IMS/`. Those were scaffolding while building the code, not part of the final story.

**They are not included in this submission bundle.** The logbooks here and the written report are the source of truth.

## What not to submit

- `.venv/` — local virtual environment used for testing
- `.pytest_cache/` — pytest cache
- Extra `output/run_*` folders beyond the canonical runs cited in the logbooks

## Thank you 
Thank you for reading this README.md file, I hope it served the transparency needed, and made the Implementation folder's AI use and my role clear. 