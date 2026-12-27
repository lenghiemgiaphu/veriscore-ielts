# VeriScore-IELTS

Automated Essay Scoring for IELTS Writing Task 1 and Task 2, with rubric-aware ordinal neural
scorers, factual grounding for Task 1, and conformal band intervals.

**Status:** the whole pipeline is implemented and tested on synthetic data and a five-essay sample.
No model has been trained on real data yet, so there are no performance numbers.
This is a research project, not an official IELTS product.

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
| `make train-baseline DATA=...` | Reference system `baseline_v1`, Tracks A and B (GPU) |
| `make train-v2 DATA=...` | DeBERTa-v3, ModernBERT, then the full stack (GPU) |
| `make ablations DATA=...` | One component changed at a time, with paired tests |
| `make report` | Figures, and result tables in the docs, from saved runs only |
| `make api` | FastAPI on port 8000 |
| `make ui` | Streamlit studio on port 8501 |

[docs/GPU_RUN.md](docs/GPU_RUN.md) has the full GPU procedure, including Colab and Kaggle.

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
