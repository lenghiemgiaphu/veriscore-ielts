# VeriScore-IELTS

A learning app for IELTS Writing, built on a research system for automated essay scoring: rubric-aware
ordinal neural scorers, factual grounding for Task 1, and conformal band intervals.

**Status:** the learning app works without a trained model. The scoring pipeline is implemented and
tested on synthetic data and a five-essay sample. No model has been trained on real data yet, so there
are no performance numbers, and the app says so instead of showing a band.
This is a research project, not an official IELTS product.

## Learning app
```bash
make learn   # or: python scripts/start_app.py
```
It opens http://127.0.0.1:8000 in the browser. The interface is Vietnamese; the English being taught stays English.

- **Lessons.** 24 short lessons in six units. Each asks first and explains after the answer: choose, tap
  in a text, order, match, fill, read a chart, write a sentence.
- **Writing practice.** Original Task 1 and Task 2 questions, or your own. Feedback marks places in the
  essay and links to the lesson about them. After a revision it says what improved.
- **Review.** Questions answered wrongly and saved words come back after 1, 3, 7, 14, 30 and 60 days.
- **Private.** Progress and essays are kept in the browser. An essay goes to your own server for
  feedback, and the app does not store it there.

The feedback is rule-based. It misses errors and can be wrong; it is not a grade.

The app is plain HTML, CSS and JavaScript in [src/veriscore/web](src/veriscore/web), without a build
step. Lessons are JSON files in `web/content`, checked against
[learn/content.py](src/veriscore/learn/content.py) at start.

## Scoring pipeline

```mermaid
flowchart LR
  A[CSV] --> B[Ingest and audit] --> C[Dual CV: Track A / Track B]
  C --> D[Linguistic and factual features]
  C --> E[DeBERTa-v3 / ModernBERT multi-task ordinal]
  D --> F[Level-2 stack]
  E --> F
  F --> G[Nested blend and rounding] --> H[Conformal interval] --> I[FastAPI / Streamlit]
```

## Method in brief
- **Ordinal scoring.** Each of five targets (Overall, TR, CC, LR, GRA) has 16 cumulative thresholds;
  the predicted band is $\hat y = 1 + \frac12\sum_{k=1}^{16} P(y > \tau_k)$.
- **Two evaluation tracks.** Track A mixes prompts across folds. Track B keeps each prompt cluster in
  one fold and so measures essays on unseen prompts.
- **Task 1 grounding.** Figures in the essay are checked against the text description of the chart.
- **Stack.** Preprocessing and every learner are fitted without the fold they score. Blend weights
  are non-negative and sum to one.
- **Intervals.** CV+ conformal intervals scaled by model disagreement, reported with their empirical
  coverage.

## Setup
Python 3.10 or newer.
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
make setup
make test
```
Without `make` (for example on Windows), run the command behind each target in the
[Makefile](Makefile) directly.

If Windows Smart App Control blocks a library's DLL (`WinError 4551`), install a release of that
library that Windows accepts. On the development machine these loaded: scikit-learn 1.8.0,
catboost 1.2.8, xgboost 2.1.4 and regex 2025.11.3.

## Data
A CSV with columns `ID,prompt,image_description,essay,Overall,TR,CC,LR,GRA`. The four sub-scores are
optional. Every command takes `DATA=path/to/file.csv`; the default is `data/sample_essays.csv`, which
you have to provide. No essays are included in this repository.
```bash
make audit DATA=data/train.csv   # writes artifacts/data_audit.{json,md}
```
To try the code without any data, generate meaningless synthetic rows:
```bash
python scripts/make_synthetic_data.py --out data/synthetic.csv
make smoke DATA=data/synthetic.csv
```

## Run
| Command | What it does |
|---|---|
| `make smoke` | CPU check of the whole pipeline without a neural model |
| `make gpu-check` | Trains both real backbones briefly on synthetic rows, to test a GPU machine |
| `make train-baseline DATA=...` | Reference system `baseline_v1`, Tracks A and B (GPU) |
| `make train-v2 DATA=...` | DeBERTa-v3, ModernBERT, then the full stack (GPU) |
| `make ablations DATA=...` | One component changed at a time, with paired tests |
| `make report` | Figures, and result tables in the docs, from saved runs only |
| `make learn` | Learning app, opened in the browser |
| `make api` | Learning app and API on port 8000 (API reference at `/docs`) |
| `make ui` | Streamlit research studio on port 8501 |

[docs/GPU_RUN.md](docs/GPU_RUN.md) has the full GPU procedure. [docs/KAGGLE.md](docs/KAGGLE.md) goes
through it on Kaggle, cell by cell, in Vietnamese.

Smoke results go to `artifacts/smoke/`. The numbers of such a tiny run only show that the code works.

## Serving
`GET /api/v1/health` reports which model is loaded. Every score carries a `model_tier`:

| Tier | Meaning |
|---|---|
| `full_ensemble` | Neural checkpoints and the stack |
| `tabular_only` | The stack without a neural model |
| `heuristic_fallback` | No trained model found; an untrained rule that has not been validated |

The last two always come with a `fallback_reason`. Set `VERISCORE_ARTIFACTS` and `VERISCORE_RUN` to
serve a particular run.

## Results
<!-- veriscore:results:start -->
TBD (awaiting GPU run)
<!-- veriscore:results:end -->

## Limitations
- Not for admissions, certification or any other high-stakes decision.
- Task 1 grounding reads a text description, never the chart image.
- Conformal guarantees assume exchangeable essays, which does not hold for new prompts.
- Cross-validated scores of a stack are slightly optimistic; see the technical report.

See the [model card](docs/MODEL_CARD.md) and the [technical report](docs/TECHNICAL_REPORT.md).
