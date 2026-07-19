"""churnkit — a small, self-contained toolkit for an end-to-end churn model.

Stages: data -> features -> model -> train/track -> evaluate -> monitor.
Each stage lives in its own module and is wired together by ../run.py.
"""

from pathlib import Path

import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML config file into a dict."""
    with open(Path(path)) as f:
        return yaml.safe_load(f)
