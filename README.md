# VeriScore-IELTS

Automated Essay Scoring for IELTS Writing Task 1 and Task 2, with rubric-aware ordinal neural
scorers, factual grounding for Task 1, and conformal band intervals.

**Status:** data ingestion, audit, cross-validation splits and feature extraction work (Phases 1-2).
Models are not implemented or trained yet.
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

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
make install
make test
```
Put your data at `data/sample_essays.csv` with columns
`ID,prompt,image_description,essay,Overall,TR,CC,LR,GRA` (sub-scores optional), then audit it:
```bash
python scripts/audit_data.py                       # data.csv_path from configs/base.yaml
python scripts/audit_data.py --data path/to/my.csv # any other file
```
The report is written to `artifacts/data_audit.json` and `artifacts/data_audit.md`.

## Results
| Model | Track | MAE | QWK | ±0.5 Acc | 90% coverage | Mean width |
|---|---|---|---|---|---|---|
| baseline_v1 | A | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | n/a | n/a |
| baseline_v1 | B | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | n/a | n/a |
| VeriScore-v2 | A | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| VeriScore-v2 | B | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |

See `docs/MODEL_CARD.md` and `docs/TECHNICAL_REPORT.md`.
