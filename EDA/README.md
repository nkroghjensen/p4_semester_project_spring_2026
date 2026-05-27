# EDA and time-series analysis (IMS bearings)

This folder holds the exploratory work on the IMS dataset — sanity checks, health indicators, FFT comparisons, windowing experiments, and the lifecycle analysis that fed into the report and the later implementation in `../implementation/`.

It is **not** the main deliverable code. Think of it as the investigation phase: figure out what the data looks like, what to exclude, and what design choices make sense before building the pipeline and model.

## How to read this folder

Start with the logbooks — one per chapter:

- `chapter_1/chap_1_logbook.md` — can we trust the files?
- `chapter_2/chap_2_logbook.md` — health indicators and baseline stats
- `chapter_3/chap_3_logbook.md` — FFT / frequency-domain comparison
- `chapter_4/chap_4_logbook.md` — normalised lifecycle trajectory
- `chapter_5/chap_5_logbook.md` — windowing and segmentation

The Python scripts (`chap_*_*.py`) and `output/` folders are supporting evidence: what was run, what numbers came out. The logbooks are where the reasoning lives. Design decisions that fed into the model are recorded in the written report and in `../implementation/` logbooks — not in a separate EDA chapter here.

## AI use and my role

The time series analysis course covered **time-series methodology**, not hands-on coding for this kind of analysis. Under time pressure I relied heavily on AI to help write and structure the scripts — pandas/numpy/scipy plumbing, plotting, repetitive file I/O, and boilerplate.

What I did myself:

- Defined the questions each chapter should answer
- Reviewed outputs against the raw IMS data (file counts, stopped-machine files, sensible ranges)
- Made judgment calls recorded in the logbooks (exclusions, window sizes, which features to track)
- Sometimes hardcoded paths or values after checking them manually
- Read through the code at my level and approved what I could follow — honestly, parts of it were hard to fully audit line by line

I am **not** claiming expert-level review of every function. I am claiming that the **conclusions in the logbooks and the report** reflect data I inspected and decisions I stand behind. If a script and the logbook disagree, trust the logbook and the reported figures.

The logbook prose was also AI-assisted for structure and readability; the underlying decisions and verification notes are mine.

## What is in each chapter (roughly)

| Chapter | Focus |
|---------|--------|
| 1 | File integrity, exclusions, DC offset |
| 2 | Health indicators on Test 2 |
| 3 | FFT comparison (e.g. 1000 Hz cap rationale) |
| 4 | Normalised lifecycle / degradation stages |
| 5 | Window length and overlap |

## Note on the old chapter 6

A former `chapter_6/` folder held a design-spec bridge from EDA to implementation. That work is done — the methodology lives in the report and the implementation logbooks, so chapter 6 is not part of this submission.

## Limitations

This is exploratory code, not production software. Scripts were written to answer specific project related questions, not to be reused as a general IMS toolkit. Expect hardcoded paths, one-off outputs, and style that varies chapter to chapter.

If something here looks over-engineered for an EDA pass, that is partly what happens when AI helps scaffold analysis faster than you can fully internalise every line — which is why the logbooks matter more than the scripts for understanding what was actually decided.

## Thank you 
Thank you for reading this README.md file, I hope it served the transparency needed, and made the EDA folder's AI use and my review role clear. 