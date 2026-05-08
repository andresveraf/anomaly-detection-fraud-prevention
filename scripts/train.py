#!/usr/bin/env python3
"""CLI entrypoint to train anomaly detection pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# Ensure project root on path when run from scripts/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generation import generate_transactions, train_val_test_split  # noqa: E402
from src.model import train_anomaly_pipeline  # noqa: E402
from src.utils.io import save_csv  # noqa: E402


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]

    # 1) Data
    df = generate_transactions(cfg["schema"]["n_samples"], cfg["schema"]["anomaly_rate"], seed=cfg["seed"])
    save_csv(df, paths["raw_data"])

    # 2) Split
    train_df, val_df, test_df = train_val_test_split(df, seed=cfg["seed"])

    # 3) Train pipeline + log
    artifacts = train_anomaly_pipeline(train_df, val_df, cfg, paths)

    # 4) Save processed split (optional)
    save_csv(train_df, paths["processed_data"])

    print("Training complete. Metrics:")
    print(json.dumps(artifacts.metrics, indent=2))


if __name__ == "__main__":
    main()
