# GPU run

All results in the docs come from this procedure. Until it has been run they stay `TBD`.

## 1. Requirements
- An NVIDIA GPU. `v2_deberta_multitask` is sized for 16 GB. `v2_modernbert` expects 24 GB; on 16 GB
  set `batch_size: 2` and `grad_accum_steps: 8` in `configs/v2_modernbert.yaml`.
- These sizes are estimates and have not been measured on a GPU. If memory runs out, use
  `batch_size: 1` with `grad_accum_steps: 16`, or set `awp.enabled: false`.
- Disk: every run keeps one checkpoint per fold and track, so ten per model with the default five
  folds. A checkpoint of a large backbone takes about 1.7 GB.
- Internet access for the first download of the backbones.

## 2. Set up
```bash
git clone <your repository URL> veriscore-ielts && cd veriscore-ielts
make setup
make test
```
In a notebook (Colab, Kaggle) put `!` before each command and `%cd` instead of `cd`. Install into the
existing environment so that its CUDA build of PyTorch is kept. Copy `artifacts/` to persistent
storage before the session ends.

## 3. Add the data
Put the full CSV at `data/train.csv` (any path works through `DATA=`). `data/` is ignored by git.
```bash
make audit DATA=data/train.csv
```
Read `artifacts/data_audit.md` before training: rejected rows, duplicates, the rounding check and
Task 1 essays whose figures are not in the description.

## 4. Train and evaluate
```bash
make all-gpu DATA=data/train.csv
```
This is the same as the following, which can be run one at a time:
```bash
make train-baseline DATA=data/train.csv
make train-v2 DATA=data/train.csv
make ablations DATA=data/train.csv
make report
```
- An interrupted run continues: folds that already have a matching checkpoint are not trained again.
- `artifacts/folds_track_{a,b}.parquet` are written once. If the data changes, the run stops with a
  mismatch error. Move `artifacts/` away to start over.
- `make ablations` varies the tabular part only. The neural ablations retrain a model per variant,
  fold and track, so start them separately:
  `python scripts/run_ablations.py --config configs/v2_deberta_multitask.yaml --data data/train.csv --group neural`

- To serve the models on another machine, install the same library versions there. Record them with
  `python -m pip freeze > artifacts/requirements-trained.txt`: `bundle.joblib` may not load, or may
  behave differently, with other versions of scikit-learn, LightGBM, XGBoost or CatBoost.

## 5. Check the results
- `artifacts/experiments/<run>/track_{a,b}/metrics.json` holds every number, with the configuration
  and row hash that produced it.
- `make report` fills the marked tables in `README.md` and `docs/`. It never shows runs on fewer than
  100 essays as results.
- Compare Track A with Track B, and the empirical coverage with the nominal 90%, before drawing
  conclusions.
- Fill in the data source, licence and consent in `docs/MODEL_CARD.md` before publishing anything.
