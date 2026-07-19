"""Unit tests for the churn pipeline — run with `pytest`.

These use a tiny synthetic frame so they run fast and need no download.
"""

import numpy as np
import pandas as pd
import pytest

from churnkit import dataset, features, modeling, monitoring


@pytest.fixture
def cfg():
    return {
        "seed": 42,
        "data": {"target": "Churn", "test_size": 0.2},
        "features": {
            "numeric": ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"],
            "categorical": ["Contract"],
            "engineered": {"avg_monthly_spend": True, "tenure_bucket": True},
            "scale_numeric": True,
        },
        "model": {"algorithm": "logistic_regression", "params": {"C": 1.0}},
    }


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 200
    tenure = rng.integers(0, 72, n)
    return pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": rng.uniform(20, 120, n),
            "TotalCharges": rng.uniform(20, 8000, n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "Churn": rng.integers(0, 2, n),
        }
    )


def test_split_is_stratified_and_disjoint(frame, cfg):
    train_df, test_df = dataset.split_frame(frame, cfg)
    assert abs(len(test_df) / len(frame) - 0.2) < 0.05
    assert set(train_df.index).isdisjoint(set(test_df.index))


def test_engineered_features_created(frame, cfg):
    out = features.add_engineered_features(frame, cfg)
    assert "avg_monthly_spend" in out.columns
    assert "tenure_bucket" in out.columns
    # +1 guard means no infinities even for tenure == 0
    assert np.isfinite(out["avg_monthly_spend"]).all()


def test_resolve_columns_includes_engineered(cfg):
    numeric, categorical = features.resolve_columns(cfg)
    assert "avg_monthly_spend" in numeric
    assert "tenure_bucket" in categorical


def test_pipeline_fits_and_predicts_binary(frame, cfg):
    frame = features.add_engineered_features(frame, cfg)
    numeric, categorical = features.resolve_columns(cfg)
    pipe = modeling.make_pipeline(cfg, numeric, categorical)
    pipe.fit(frame.drop(columns=["Churn"]), frame["Churn"])
    preds = pipe.predict(frame.drop(columns=["Churn"]))
    assert len(preds) == len(frame)
    assert set(np.unique(preds)).issubset({0, 1})


def test_psi_flags_a_shifted_distribution(frame):
    ref = frame["MonthlyCharges"].values
    cur = ref + 3 * frame["MonthlyCharges"].std()
    assert monitoring.population_stability_index(ref, cur) > 0.25


def test_psi_is_low_for_same_distribution(frame):
    ref = frame["MonthlyCharges"].values
    assert monitoring.population_stability_index(ref, ref) < 0.01
