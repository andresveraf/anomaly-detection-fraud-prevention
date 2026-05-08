"""Training utilities for anomaly detection (Isolation Forest + LOF)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FeatureConfig, build_preprocessor
from src.utils.io import save_csv, save_json
from src.alerts import write_alerts


@dataclass
class AnomalyArtifacts:
    pipeline: Pipeline
    metrics: Dict
    scores: pd.DataFrame


def _fit_models(X_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, cfg: Dict) -> Tuple[IsolationForest, LocalOutlierFactor]:
    if_params = cfg["isolation_forest"]
    lof_params = cfg["lof"]
    iforest = IsolationForest(
        n_estimators=if_params["n_estimators"],
        max_samples=if_params["max_samples"],
        max_features=if_params["max_features"],
        contamination=cfg["contamination"],
        random_state=42,
    )
    iforest.fit(X_train)

    lof = LocalOutlierFactor(
        n_neighbors=lof_params["n_neighbors"],
        leaf_size=lof_params["leaf_size"],
        novelty=True,
    )
    lof.fit(X_train)

    # Validate to get metrics
    if_scores = -iforest.score_samples(X_val)
    lof_scores = -lof.score_samples(X_val)
    combined = (if_scores + lof_scores) / 2.0

    metrics = _compute_metrics(combined, y_val)
    return iforest, lof, metrics


def _compute_metrics(scores: np.ndarray, y_true: np.ndarray) -> Dict:
    roc = roc_auc_score(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    metrics = {
        "roc_auc": float(roc),
        "pr_auc": float(pr_auc),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
    }
    return metrics


def train_anomaly_pipeline(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: Dict, paths: Dict) -> AnomalyArtifacts:
    feat_cfg = FeatureConfig(
        numeric=cfg["schema"]["features"]["numeric"],
        categorical=cfg["schema"]["features"]["categorical"],
    )
    preprocessor = build_preprocessor(feat_cfg)

    X_train = preprocessor.fit_transform(train_df)
    y_train = train_df["is_anomaly"].values

    X_val = preprocessor.transform(val_df)
    y_val = val_df["is_anomaly"].values

    iforest, lof, metrics = _fit_models(X_train, X_val, y_val, cfg["model"])

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("isolation_forest", iforest),
            ("lof", lof),
        ]
    )

    # Score all data for artifact output
    X_all = preprocessor.transform(pd.concat([train_df, val_df]))
    scores_if = -iforest.score_samples(X_all)
    scores_lof = -lof.score_samples(X_all)
    combined_scores = (scores_if + scores_lof) / 2.0
    labels_all = pd.concat([train_df, val_df])["is_anomaly"].values

    scores_df = pd.DataFrame({
        "transaction_id": pd.concat([train_df, val_df])["transaction_id"].values,
        "score_if": scores_if,
        "score_lof": scores_lof,
        "score": combined_scores,
        "is_anomaly": labels_all,
    })

    threshold = np.percentile(combined_scores, cfg["threshold"]["percentile"])
    scores_df["pred_anomaly"] = (scores_df["score"] >= threshold).astype(int)

    metrics.update({
        "threshold": float(threshold),
        "predicted_rate": float((scores_df["pred_anomaly"].mean())),
    })

    # Persist
    save_json(metrics, paths["metrics"])
    save_csv(scores_df, paths["scores"])
    write_alerts(scores_df, threshold, cfg["alerts"]["max_daily_alerts"], paths["alerts"])
    joblib.dump(pipeline, paths["model"])

    with mlflow.start_run():
        mlflow.log_params(cfg["model"]["isolation_forest"])
        mlflow.log_params({f"lof_{k}": v for k, v in cfg["model"]["lof"].items()})
        mlflow.log_metric("roc_auc", metrics["roc_auc"])
        mlflow.log_metric("pr_auc", metrics["pr_auc"])
        mlflow.log_metric("threshold", metrics["threshold"])
        mlflow.log_artifact(paths["scores"])
        mlflow.log_artifact(paths["metrics"])
        mlflow.set_tags({"model": "iforest+lof", "percentile": cfg["threshold"]["percentile"]})

    return AnomalyArtifacts(pipeline=pipeline, metrics=metrics, scores=scores_df)


def score_single(pipeline: Pipeline, payload_df: pd.DataFrame) -> float:
    """Compute combined anomaly score for a single row."""
    X = pipeline.named_steps["preprocessor"].transform(payload_df)
    iforest: IsolationForest = pipeline.named_steps["isolation_forest"]
    lof: LocalOutlierFactor = pipeline.named_steps["lof"]
    score = (-iforest.score_samples(X)[0] + -lof.score_samples(X)[0]) / 2.0
    return float(score)


def score_batch(pipeline: Pipeline, payload_df: pd.DataFrame) -> np.ndarray:
    """Compute combined anomaly scores for a dataframe of rows."""
    X = pipeline.named_steps["preprocessor"].transform(payload_df)
    iforest: IsolationForest = pipeline.named_steps["isolation_forest"]
    lof: LocalOutlierFactor = pipeline.named_steps["lof"]
    scores = (-iforest.score_samples(X) + -lof.score_samples(X)) / 2.0
    return scores
