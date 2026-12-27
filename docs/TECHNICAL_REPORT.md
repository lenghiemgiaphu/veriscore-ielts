# VeriScore-IELTS technical report

## 1. Research questions
1. Do multi-task ordinal rubric losses reduce MAE against baseline_v1?
2. How large is the in-prompt versus cross-prompt gap?
3. Are the conformal intervals empirically calibrated?

## 2. Data
Corpus statistics: TBD (awaiting GPU run).

**Label convention.** With $m = \frac14(TR + CC + LR + GRA)$, the overall band is
$R(m) = \lfloor 2m + 0.5 \rfloor / 2$, clipped to $[1, 9]$. IELTS publishes this rule for the overall
score across the four skills; here it is a dataset convention applied to the four writing criteria.
All five rows of `data/sample_essays.csv` follow it, but none has a mean ending in .25, the only case
where half-up and ties-to-even differ. `scripts/audit_data.py` repeats this check on any CSV.

**Leakage control.** Exact and near-duplicate essays (Jaccard over word 3-grams) are dropped before
splitting. Track A is stratified by band. Track B also keeps each prompt cluster in a single fold.

## 3. Method
**Features.** Three groups are computed per essay without fitting: 22 surface features with 176
interactions of 11 of them (`legacy.py`), readability, lexical diversity, cohesion and syntax proxies
(`linguistic.py`), and Task 1 figures checked against the image description (`factual.py`).
Imputation, clipping and column selection are learned on training folds only (`selection.py`).
Syllables come from a rule-based counter, so values do not depend on an optional dictionary.

See the module docstrings in `losses.py`, `awp.py`, `factual.py` and `conformal.py`.

## 4. Results
| Model | Track A MAE | Track B MAE | Δ vs baseline_v1 (95% CI) | Wilcoxon p |
|---|---|---|---|---|
| TF-IDF + Ridge | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| baseline_v1 | TBD (awaiting GPU run) | TBD (awaiting GPU run) | reference | reference |
| DeBERTa-v3 multi-task | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| ModernBERT | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| Full stack | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) | TBD (awaiting GPU run) |

## 5. Ablations
| Removed component | ΔMAE (A) | ΔMAE (B) |
|---|---|---|
| Monotonicity penalty | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| Rubric coupling | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| AWP | TBD (awaiting GPU run) | TBD (awaiting GPU run) |
| Factual features | TBD (awaiting GPU run) | TBD (awaiting GPU run) |

## 6. Error analysis and conclusions
TBD (awaiting GPU run)
