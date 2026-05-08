"""Simple alert writer for top-scoring anomalies."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def write_alerts(scores_df: pd.DataFrame, threshold: float, max_alerts: int, path: str | Path) -> None:
    """Write alerts as JSONL when score exceeds threshold (capped by max_alerts)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    alerts = scores_df[scores_df["score"] >= threshold].copy()
    alerts = alerts.sort_values("score", ascending=False).head(max_alerts)
    lines = [json.dumps(row, default=float) for row in alerts.to_dict(orient="records")]
    Path(path).write_text("\n".join(lines))
