"""Data-drift monitoring using the Population Stability Index (PSI).

No external dependency — PSI is computed in numpy. PSI compares a feature's
distribution between a reference set (training) and a current set (new data):

    PSI < 0.1   : no significant shift
    0.1 - 0.25  : moderate shift, worth watching
    PSI > 0.25  : significant shift, consider retraining
"""

import numpy as np
import pandas as pd


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI between two 1-D numeric distributions, using reference quantile bins."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # (near-)constant column
        return 0.0

    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)

    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_features: list[str],
    threshold: float = 0.25,
) -> dict:
    """PSI for each numeric feature, flagged against a drift threshold."""
    report = {}
    for col in numeric_features:
        psi = population_stability_index(reference[col].values, current[col].values)
        report[col] = {"psi": round(psi, 4), "drift": psi > threshold}
    return report


def simulate_shift(df: pd.DataFrame, column: str, n_std: float = 2.0) -> pd.DataFrame:
    """Shift a numeric column by n_std standard deviations to fake drift.

    Handy for exercising the monitoring path without real production data.
    """
    df = df.copy()
    df[column] = df[column] + n_std * df[column].std()
    return df
