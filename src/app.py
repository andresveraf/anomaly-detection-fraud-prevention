"""Streamlit dashboard for anomaly detection results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]

    metrics_path = Path(paths["metrics"])
    scores_path = Path(paths["scores"])

    st.set_page_config(page_title="Anomaly Detection Dashboard", layout="wide")
    st.title("Anomaly Detection – Fraud Prevention")

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        st.subheader("Metrics")
        st.json(metrics)
    else:
        st.warning("Run training to generate metrics and scores.")
        return

    if scores_path.exists():
        scores_df = pd.read_csv(scores_path)
        st.subheader("Score Distribution")
        st.bar_chart(scores_df["score"].value_counts(bins=30, sort=False))

        st.subheader("Top Anomalies")
        top_n = min(cfg["app"]["top_n_anomalies"], len(scores_df))
        st.dataframe(scores_df.sort_values("score", ascending=False).head(top_n))
    else:
        st.warning("Scores file missing; run training first.")


if __name__ == "__main__":
    main()
