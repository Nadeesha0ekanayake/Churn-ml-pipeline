"""Dataset acquisition, cleaning, and splitting."""

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def ensure_dataset(cfg: dict) -> Path:
    """Download the raw CSV once, if it isn't already on disk."""
    dest = Path(cfg["data"]["raw_csv"])
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset -> {dest}")
    urllib.request.urlretrieve(cfg["data"]["url"], dest)
    return dest


def load_frame(cfg: dict) -> pd.DataFrame:
    """Load and clean the churn dataset into a model-ready frame.

    - `TotalCharges` arrives as strings with blanks for brand-new customers;
      coerce to numeric and drop the handful of resulting NaNs.
    - Encode the target `Churn` from Yes/No to 1/0.
    - Drop the `customerID` identifier (not a feature).
    """
    df = pd.read_csv(ensure_dataset(cfg))

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    target = cfg["data"]["target"]
    df[target] = (df[target] == "Yes").astype(int)

    return df.drop(columns=["customerID"], errors="ignore")


def split_frame(df: pd.DataFrame, cfg: dict):
    """Stratified train/test split (preserves the churn class balance)."""
    target = cfg["data"]["target"]
    return train_test_split(
        df,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["seed"],
        stratify=df[target],
    )
