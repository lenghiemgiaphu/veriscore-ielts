# CLAUDE.md: VeriScore-IELTS operating rules

Automated Essay Scoring for IELTS Writing Task 1 and Task 2. Phase 0 (scaffold) is done.
You implement Phases 1-6.

## Source of truth
1. Read `docs/CLAUDE_CODE_HANDOFF.md` before replacing any `TODO(Phase X)` stub.
2. If that file still says `HANDOFF SPEC NOT PASTED`, tell the user and ask whether to proceed
   from its "Fallback spec" section plus the module docstrings.
3. Items under "Open decisions" need the user's answer. Never guess them silently.

## Build order
| Phase | Scope |
|---|---|
| 1 | `utils/io.py`, `data/`, `scripts/audit_data.py` |
| 2 | `features/` |
| 3 | `models/{losses,awp,neural,train_neural,tfidf_baseline}.py` |
| 4 | `models/tabular.py`, `calibration/`, `evaluation/{metrics,stats,slices}.py`, `scripts/run_pipeline.py` |
| 5 | `evaluation/{explain,report}.py`, `api/app.py`, `app/dashboard.py`, `scripts/{run_ablations,export_plots}.py` |
| 6 | End-to-end smoke run, GPU run by the user, fill report and model card from real artifacts |

## Phase gate (every phase)
- At the start, delete the `skip` markers for that phase's tests and write the test bodies.
- At the end, run `make test` and `make lint`. Both must pass with no skipped tests for this phase
  or earlier ones. Do not start the next phase before that.

## Hard guardrails
- Use `torch.amp.autocast` / `torch.amp.GradScaler`. Never `torch.cuda.amp.*`.
- Never pass `token_type_ids` to ModernBERT.
- No fitting on validation or test rows: imputers, scalers, vocabularies, selection, clipping,
  blend weights, rounding thresholds and conformal scores come from training folds only.
- Never invent metrics. A number appears in docs only if a run wrote it to `artifacts/`;
  otherwise it stays `TBD (awaiting GPU run)`.
- Every prediction carries `model_tier`. Without neural checkpoints, report the fallback tier
  and `fallback_reason`.
- No hardcoded `/kaggle/input/...` or other machine-specific paths. Paths come from `configs/`.
- Folds are written once to `artifacts/folds_*.parquet`. A row-ID hash mismatch is an error.

## Commands
    make install   # editable install with dev extras
    make test      # pytest -q
    make lint      # ruff check .
    make smoke     # CPU end-to-end with configs/smoke_cpu.yaml (works from Phase 4)
