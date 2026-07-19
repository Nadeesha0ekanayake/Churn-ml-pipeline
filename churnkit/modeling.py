"""Model + preprocessing pipeline construction."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ALGORITHMS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


def make_estimator(cfg: dict):
    """Instantiate the configured classifier, keeping only params it accepts."""
    name = cfg["model"]["algorithm"]
    if name not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm '{name}'. Choose from {list(ALGORITHMS)}."
        )
    cls = ALGORITHMS[name]

    requested = dict(cfg["model"].get("params", {}))
    valid_keys = cls().get_params().keys()
    params = {k: v for k, v in requested.items() if k in valid_keys}

    if name == "logistic_regression":
        params.setdefault("max_iter", 1000)
    if name in ("random_forest", "gradient_boosting"):
        params.setdefault("random_state", cfg["seed"])

    return cls(**params)


def make_pipeline(cfg: dict, numeric: list[str], categorical: list[str]) -> Pipeline:
    """Build a full sklearn Pipeline: preprocessing + model.

    Bundling preprocessing into the pipeline means the exact same transforms
    are applied at train and predict time — no train/serve skew.
    """
    numeric_tf = StandardScaler() if cfg["features"].get("scale_numeric", True) else "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_tf, numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", make_estimator(cfg)),
        ]
    )
