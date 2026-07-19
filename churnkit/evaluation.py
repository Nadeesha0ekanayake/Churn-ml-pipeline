"""Model evaluation: metrics, per-segment slices, and saved charts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless — save charts without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return {k: round(float(v), 4) for k, v in metrics.items()}


def slice_f1(pipeline, test_df: pd.DataFrame, cfg: dict) -> dict:
    """F1 per segment of a categorical column — surfaces where the model fails."""
    target = cfg["data"]["target"]
    col = cfg["evaluation"]["slice_column"]
    out = {}
    for value in sorted(test_df[col].unique()):
        seg = test_df[test_df[col] == value]
        y_pred = pipeline.predict(seg.drop(columns=[target]))
        out[str(value)] = {
            "n": int(len(seg)),
            "f1": round(float(f1_score(seg[target], y_pred, zero_division=0)), 4),
        }
    return out


def _save_confusion_matrix(y_true, y_pred, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["No churn", "Churn"])
    ax.set_yticks([0, 1], ["No churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _save_feature_importance(pipeline, path: Path, top_n: int = 15) -> None:
    """Save a feature-importance (tree) or |coefficient| (linear) chart."""
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        values, label = model.feature_importances_, "Feature importance"
    elif hasattr(model, "coef_"):
        values, label = np.abs(model.coef_).ravel(), "|Coefficient|"
    else:
        return

    order = np.argsort(values)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(len(order)), values[order][::-1], color="#2a9d8f")
    ax.set_yticks(range(len(order)), [names[i] for i in order][::-1], fontsize=8)
    ax.set_xlabel(label)
    ax.set_title(f"Top {len(order)} features")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate(pipeline, test_df: pd.DataFrame, cfg: dict) -> dict:
    """Full evaluation: metrics + slices, plus saved JSON and charts."""
    target = cfg["data"]["target"]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    metrics = compute_metrics(y_test, y_pred, y_proba)
    slices = slice_f1(pipeline, test_df, cfg)

    reports = Path(cfg["output"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "evaluation.json", "w") as f:
        json.dump({"metrics": metrics, "slices": slices}, f, indent=2)
    _save_confusion_matrix(y_test, y_pred, reports / "confusion_matrix.png")
    _save_feature_importance(pipeline, reports / "feature_importance.png")

    print("Metrics:", metrics)
    print("Per-segment F1:", slices)
    return {"metrics": metrics, "slices": slices}
