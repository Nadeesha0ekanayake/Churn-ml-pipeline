"""Lightweight experiment tracking.

Every training run is appended to a local JSONL file so you can compare runs
without any infrastructure. If MLflow happens to be installed, the run is also
logged there — but MLflow is entirely optional.
"""

import json
from pathlib import Path


def _flatten(params: dict) -> dict:
    """MLflow params must be scalars; stringify lists/dicts."""
    out = {}
    for k, v in params.items():
        out[k] = ",".join(map(str, v)) if isinstance(v, (list, tuple)) else v
    return out


class RunTracker:
    def __init__(self, cfg: dict):
        self.dir = Path(cfg["tracking"]["dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "runs.jsonl"

        # MLflow is optional — degrade gracefully if it's not installed.
        try:
            import mlflow  # noqa: F401

            self._mlflow = mlflow
        except ImportError:
            self._mlflow = None

    def log(self, run_name: str, params: dict, metrics: dict) -> dict:
        record = {"run_name": run_name, "params": params, "metrics": metrics}

        with open(self.log_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

        if self._mlflow is not None:
            self._mlflow.set_experiment("churn-prediction")
            with self._mlflow.start_run(run_name=run_name):
                self._mlflow.log_params(_flatten(params))
                self._mlflow.log_metrics(metrics)

        backend = "JSONL + MLflow" if self._mlflow else "JSONL"
        print(f"Logged run '{run_name}' ({backend}) -> {self.log_path}")
        return record
