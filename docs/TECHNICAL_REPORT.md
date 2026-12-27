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

**Remaining dependency in the stack.** Each learner that scores a fold is fitted without it. Blend
weights, learned rounding thresholds and conformal quantiles are fitted on rows outside the fold, but
those rows were scored by models that saw it. The same holds for neural scores used as features. This
is standard stacking, it can make cross-validated results slightly optimistic, and only an untouched
test set removes it.

See the module docstrings in `losses.py`, `awp.py`, `factual.py` and `conformal.py`.

**Implementation choices.** These differ from, or add to, the usual recipes:
- Learned rounding thresholds use exact coordinate descent, because MAE is piecewise constant in them.
- With fewer than 10 rows outside a fold, blend weights are uniform and rounding is half-up.
- LightGBM and XGBoost sample 80% of rows and columns, so that different seeds give different models.
- The number of boosting rounds is chosen on 15% of the training fold, then the model is fitted again
  on the whole fold.
- Coverage of labelled essays is measured by cross-conformal prediction, which has no finite-sample
  guarantee. New essays get CV+ intervals.
- Interval scales are 0.25 bands plus the spread between models and the width of the quantile learners.
  The constant keeps rows on which the models agree by chance from widening every interval.
- On Track B the bootstrap resamples prompt clusters. Wilcoxon treats rows as independent, so prefer
  the bootstrap interval there.

**Not implemented:** LoRA, weight averaging (EMA), late fusion of numeric features into the neural
model, and parser- or grammar-checker-based features.

## 4. Results
<!-- veriscore:results:start -->
TBD (awaiting GPU run)
<!-- veriscore:results:end -->

## 5. Ablations
One component is changed at a time, on identical rows and folds.

<!-- veriscore:ablations:start -->
TBD (awaiting GPU run)
<!-- veriscore:ablations:end -->

## 6. Error analysis and conclusions
TBD (awaiting GPU run)
