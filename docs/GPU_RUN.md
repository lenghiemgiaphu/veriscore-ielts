# GPU run

All results in the docs come from this procedure. Until it has been run they stay `TBD`.

## 1. Requirements
- An NVIDIA GPU. The configurations are sized for 16 GB.
- These sizes are estimates and have not been measured on a GPU. `make gpu-check` tests them. If
  memory runs out, use `batch_size: 1` with `grad_accum_steps: 16`, or set `awp.enabled: false`.
- Disk: about 2 GB for `artifacts/` plus the downloaded backbones. The weights of a fold (about
  1.7 GB) are deleted once its held-out rows are scored, because `configs/base.yaml` sets
  `keep_checkpoints: false`. Results, ablations and resuming do not need them, but the API and the
  dashboard then cannot score new essays with the neural models. To serve them, set
  `keep_checkpoints: true` before training: about 17 GB per model with five folds and two tracks.
- Internet access for the first download of the backbones.

## 2. Set up
```bash
git clone <your repository URL> veriscore-ielts && cd veriscore-ielts
make setup
make test
```
In a notebook (Colab, Kaggle) put `!` before each command and `%cd` instead of `cd`. Install into the
existing environment so that its CUDA build of PyTorch is kept. Copy `artifacts/` to persistent
storage before the session ends. For Kaggle, follow [KAGGLE.md](KAGGLE.md).

Before using real data, train both backbones briefly on synthetic rows of the maximum length:
```bash
make gpu-check
```
It fails within minutes if a download, the GPU or the memory is a problem. Its scores mean nothing.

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
- An interrupted run continues: finished folds are not trained again if data and settings are unchanged.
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
