# Model card: VeriScore-IELTS

## Summary
Research automated essay scorer for IELTS Writing Task 1 and 2. Not affiliated with or endorsed
by IELTS. Version: TBD (awaiting GPU run).

## Intended use
Study of automated scoring and formative feedback. **Not** for admissions, certification or any
high-stakes decision.

## Data
| Item | Value |
|---|---|
| Source, licence and consent | TBD (user to fill before publication) |
| Essays / unique prompts | TBD (awaiting GPU run) |
| Task 1 / Task 2 | TBD (awaiting GPU run) |
| Labelling process and rater agreement | TBD (user to fill before publication) |
| Band rounding | Half-up to 0.5 on the mean of the four criteria (see below) |

IELTS publishes the half-up rule for the overall score across the four skills. This dataset applies
it to the four writing criteria of one essay, which is a dataset convention rather than a published
IELTS rule for a single essay.

## Performance
<!-- veriscore:results:start -->
TBD (awaiting GPU run)
<!-- veriscore:results:end -->

## Fairness and slices
TBD (awaiting GPU run)

Error, bias and coverage by task, band, length and prompt are saved in
`artifacts/experiments/<run>/track_{a,b}/metrics.json`. The data has no information about writers, so
fairness across groups of people cannot be assessed.

## Limitations
- The `heuristic_fallback` tier is an untrained rule. Its scores have not been validated.
- Feature and token attributions describe what the model reacts to, not why an essay is good or bad.
- Factual grounding checks numbers against a text description, not the chart image.
- CV+ guarantees about 1-2α under exchangeability; it does not cover prompt shift.
- Length can act as a shortcut feature; check the length-bin slices.
- Essays written to game surface features may be over-scored.
- Selecting checkpoints on the scored fold, if used, makes OOF results optimistic.
