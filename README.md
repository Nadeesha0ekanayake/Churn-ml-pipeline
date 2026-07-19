# Churn ML Pipeline

An end-to-end machine-learning pipeline for **customer churn prediction**, built
from scratch on the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset. It covers the full lifecycle — data prep → feature engineering →
model training with experiment tracking → evaluation → drift monitoring — as a
small, readable, runnable project.

Everything runs on open data with a couple of `python run.py` commands. MLflow
and other heavy tooling are **optional** — the pipeline works without them.

## The lifecycle, in one package

```
churnkit/
├── dataset.py      # download, clean, stratified train/test split
├── features.py     # engineered features (avg monthly spend, tenure buckets)
├── modeling.py     # ColumnTransformer + model -> single sklearn Pipeline
├── tracking.py     # lightweight JSONL run log (+ MLflow if installed)
├── evaluation.py   # metrics, per-segment slices, saved charts
└── monitoring.py   # Population Stability Index (PSI) drift detection
run.py              # CLI: train | evaluate | monitor | all
config.yaml         # everything configurable — no code changes to experiment
tests/              # pytest suite (fast, synthetic data)
```

## Quickstart

```bash
pip install -r requirements.txt

python run.py train      # download data, engineer features, train, evaluate, track
python run.py monitor    # simulate drift and run PSI monitoring
python run.py evaluate   # re-evaluate the saved model
```

## Example results

Trained with the default config (`gradient_boosting`) on the Telco dataset:

| Metric | Value |
|--------|-------|
| Accuracy | 0.776 |
| Precision | 0.593 |
| Recall | 0.505 |
| F1 | 0.545 |
| ROC-AUC | 0.831 |

**Top churn drivers** (feature importance) and **confusion matrix**:

![Feature importance](examples/feature_importance.png)
![Confusion matrix](examples/confusion_matrix.png)

Month-to-month contracts are by far the strongest churn signal, followed by
charges and tenure — consistent with the domain intuition that low-commitment
customers churn most.

The evaluation also reports **per-segment F1** (a slice analysis by contract
type). It surfaces that the model does well on month-to-month customers but
essentially never predicts churn for one/two-year contracts — a useful,
honest weakness to know about rather than hide behind a single accuracy number.

## Experiment without touching code

Edit `config.yaml`:

- **Model**: `logistic_regression`, `random_forest`, or `gradient_boosting`
- **Hyperparameters**: `n_estimators`, `max_depth`, `learning_rate`, `C`, …
- **Features**: add/remove numeric & categorical columns; toggle engineered features
- **Scaling**: turn `scale_numeric` off for tree models

Every `train` run is appended to `artifacts/runs/runs.jsonl` so you can compare
configurations. If MLflow is installed it's logged there too, automatically.

## Design notes

- **One pipeline object.** Preprocessing and the model are bundled into a single
  `sklearn.Pipeline`, so the exact same transforms apply at train and predict
  time — this eliminates train/serve skew, the most common production ML bug.
- **Stratified split.** Preserves the ~73/27 churn balance in both splits.
- **PSI for drift.** `monitoring.py` implements the Population Stability Index in
  numpy (no dependency): PSI < 0.1 = stable, 0.1–0.25 = watch, > 0.25 = retrain.
- **Optional dependencies.** MLflow is auto-detected; the project runs fine
  without it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers the split, engineered features, pipeline fit/predict, and the PSI drift
detector.
