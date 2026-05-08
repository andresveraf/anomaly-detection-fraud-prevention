"""Basic I/O helpers for saving CSV/JSON with parent creation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_parent(path: str | Path) -> Path:
    """Ensure parent directories exist and return the Path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    """Write JSON with indentation."""
    p = ensure_parent(path)
    p.write_text(json.dumps(obj, indent=2))


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write DataFrame to CSV (no index)."""
    p = ensure_parent(path)
    df.to_csv(p, index=False)
