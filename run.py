"""Command-line entrypoint that wires the churn pipeline stages together.

Usage:
    python run.py train      # download data, build features, train, evaluate, track
    python run.py evaluate   # re-evaluate the saved model
    python run.py monitor    # simulate drift and run PSI monitoring
    python run.py all        # train + monitor
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from churnkit import load_config
from churnkit import dataset, features, modeling, evaluation, monitoring
from churnkit.tracking import RunTracker


def train(cfg: dict) -> None:
    df = dataset.load_frame(cfg)
    train_df, test_df = dataset.split_frame(df, cfg)
    train_df = features.add_engineered_features(train_df, cfg)
    test_df = features.add_engineered_features(test_df, cfg)
    print(f"Split: train={len(train_df)}, test={len(test_df)}")

    numeric, categorical = features.resolve_columns(cfg)
    pipeline = modeling.make_pipeline(cfg, numeric, categorical)

    target = cfg["data"]["target"]
    pipeline.fit(train_df.drop(columns=[target]), train_df[target])

    Path(cfg["output"]["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, cfg["output"]["model_path"])
    test_df.to_csv(cfg["output"]["test_csv"], index=False)
    print(f"Saved model -> {cfg['output']['model_path']}")

    results = evaluation.evaluate(pipeline, test_df, cfg)
    RunTracker(cfg).log(
        run_name=cfg["model"]["algorithm"],
        params={
            "algorithm": cfg["model"]["algorithm"],
            **cfg["model"].get("params", {}),
            "numeric": numeric,
            "categorical": categorical,
            "scale_numeric": cfg["features"].get("scale_numeric", True),
        },
        metrics=results["metrics"],
    )


def evaluate_only(cfg: dict) -> None:
    pipeline = joblib.load(cfg["output"]["model_path"])
    test_df = pd.read_csv(cfg["output"]["test_csv"])
    evaluation.evaluate(pipeline, test_df, cfg)


def monitor(cfg: dict) -> None:
    df = features.add_engineered_features(dataset.load_frame(cfg), cfg)
    numeric, _ = features.resolve_columns(cfg)

    drifted = monitoring.simulate_shift(df, column="MonthlyCharges", n_std=2.0)
    print("Simulated drift: shifted MonthlyCharges by 2 std devs")

    report = monitoring.drift_report(df, drifted, numeric)
    for col, r in report.items():
        flag = "DRIFT" if r["drift"] else "ok"
        print(f"  {col:20s} PSI={r['psi']:.3f}  [{flag}]")


COMMANDS = {
    "train": train,
    "evaluate": evaluate_only,
    "monitor": monitor,
    "all": lambda cfg: (train(cfg), monitor(cfg)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end churn ML pipeline")
    parser.add_argument("command", choices=COMMANDS.keys())
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    COMMANDS[args.command](cfg)


if __name__ == "__main__":
    main()
