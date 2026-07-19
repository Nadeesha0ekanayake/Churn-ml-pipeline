"""Feature engineering — domain features created at the pandas level.

Standard column preprocessing (scaling / one-hot encoding) is handled later in
`modeling.py` inside the sklearn pipeline. This module only creates *new
columns* that need domain logic.
"""

import pandas as pd

# Tenure buckets (months). -1 lower bound so tenure == 0 lands in the first bin.
_TENURE_BINS = [-1, 6, 24, 48, 10_000]
_TENURE_LABELS = ["0-6m", "6-24m", "24-48m", "48m+"]


def add_engineered_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add configured engineered features to a copy of the frame."""
    df = df.copy()
    eng = cfg["features"].get("engineered", {})

    if eng.get("avg_monthly_spend"):
        # +1 guards against divide-by-zero for tenure == 0 customers
        df["avg_monthly_spend"] = df["TotalCharges"] / (df["tenure"] + 1)

    if eng.get("tenure_bucket"):
        df["tenure_bucket"] = pd.cut(
            df["tenure"], bins=_TENURE_BINS, labels=_TENURE_LABELS
        ).astype(str)

    return df


def resolve_columns(cfg: dict) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists, including engineered ones.

    Must stay in sync with `add_engineered_features` so the pipeline sees
    exactly the columns that were created.
    """
    numeric = list(cfg["features"]["numeric"])
    categorical = list(cfg["features"]["categorical"])
    eng = cfg["features"].get("engineered", {})

    if eng.get("avg_monthly_spend"):
        numeric.append("avg_monthly_spend")
    if eng.get("tenure_bucket"):
        categorical.append("tenure_bucket")

    return numeric, categorical
