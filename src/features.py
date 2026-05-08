"""Feature preprocessing for anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


@dataclass
class FeatureConfig:
    numeric: List[str]
    categorical: List[str]


def build_preprocessor(cfg: FeatureConfig) -> ColumnTransformer:
    """Robust scale numerics and one-hot encode categoricals."""
    numeric_transformer = Pipeline(steps=[("scaler", RobustScaler())])
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, cfg.numeric),
            ("cat", categorical_transformer, cfg.categorical),
        ]
    )
