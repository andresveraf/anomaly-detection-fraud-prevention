"""FastAPI service for anomaly scoring."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.model import score_single, score_batch


class TransactionPayload(BaseModel):
    transaction_id: str | None = None
    amount_clp: float
    hour: int
    dayofweek: int
    claim_amount_ratio: float
    vendor_category: str
    claim_type: str
    region: str
    payment_channel: str
    device_type: str
    country: str


class ScoreResponse(BaseModel):
    score: float
    is_anomaly: int
    threshold: float


def load_yaml(path: str) -> Dict:
    return yaml.safe_load(Path(path).read_text())


@lru_cache(maxsize=1)
def load_artifacts(config_path: str = "configs/config.yaml") -> Dict:
    cfg = load_yaml(config_path)
    paths = cfg["paths"]
    model_path = Path(paths["model"])
    metrics_path = Path(paths["metrics"])
    if not model_path.exists():
        return {"pipeline": None, "threshold": None, "metrics": {}}
    pipeline = joblib.load(model_path)
    metrics = {} if not metrics_path.exists() else yaml.safe_load(metrics_path.read_text())
    thr = metrics.get("threshold", None)
    return {"pipeline": pipeline, "threshold": thr, "metrics": metrics, "cfg": cfg}


app = FastAPI(title="Anomaly Detection API", version="0.1.0")


@app.get("/health")
def health():
    artifacts = load_artifacts()
    ready = artifacts["pipeline"] is not None
    return {"status": "ok" if ready else "missing model"}


@app.post("/score", response_model=ScoreResponse)
def score(payload: TransactionPayload):
    artifacts = load_artifacts()
    pipeline = artifacts["pipeline"]
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Model not found. Train first.")
    df = pd.DataFrame([payload.dict()])
    s = score_single(pipeline, df)
    threshold = artifacts.get("threshold")
    is_anom = int(s >= threshold) if threshold is not None else 0
    return ScoreResponse(score=s, is_anomaly=is_anom, threshold=threshold or 0.0)


@app.post("/batch_score")
def batch_score(payloads: List[TransactionPayload]):
    artifacts = load_artifacts()
    pipeline = artifacts["pipeline"]
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Model not found. Train first.")
    df = pd.DataFrame([p.dict() for p in payloads])
    scores = score_batch(pipeline, df)
    threshold = artifacts.get("threshold")
    preds = (scores >= threshold).astype(int) if threshold is not None else [0] * len(scores)
    results = []
    for s, pred, row in zip(scores, preds, df.to_dict(orient="records")):
        row.update({"score": float(s), "is_anomaly": int(pred), "threshold": threshold or 0.0})
        results.append(row)
    return {"results": results}


@app.get("/metrics")
def metrics():
    return load_artifacts()["metrics"]

