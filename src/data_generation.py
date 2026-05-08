"""Synthetic transaction data generation for anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_transactions(n_samples: int, anomaly_rate: float, seed: int = 42) -> pd.DataFrame:
    """Create synthetic transactions with injected anomalies.

    - Normal transactions: log-normal amounts with moderate variance.
    - Anomalies: heavier-tailed amounts; random rare categories.
    - Adds time features (hour, dayofweek) for seasonality.
    """

    rng = np.random.default_rng(seed)
    n_anom = int(n_samples * anomaly_rate)
    n_norm = n_samples - n_anom

    # Base timestamps hourly
    ts = pd.date_range("2024-01-01", periods=n_samples, freq="1h")
    amounts_norm = rng.lognormal(mean=9, sigma=0.8, size=n_norm)
    amounts_anom = rng.lognormal(mean=12, sigma=1.5, size=n_anom)  # larger

    vendor_cats = ["Medical", "Hospital", "Pharmacy", "Lab", "Other"]
    claim_types = ["Consultation", "Procedure", "Medication", "Lab_Test", "Emergency"]
    regions = ["North", "Central", "South"]
    payment_channels = ["Card", "Transfer", "Cash", "Wallet"]
    device_types = ["Mobile", "Web", "POS"]
    countries = ["CL", "PE", "AR", "BR", "US"]

    def sample_categories(size: int):
        return pd.DataFrame(
            {
                "vendor_category": rng.choice(vendor_cats, size=size, p=[0.30, 0.25, 0.25, 0.15, 0.05]),
                "claim_type": rng.choice(claim_types, size=size, p=[0.25, 0.20, 0.30, 0.15, 0.10]),
                "region": rng.choice(regions, size=size, p=[0.4, 0.4, 0.2]),
                "payment_channel": rng.choice(payment_channels, size=size, p=[0.6, 0.2, 0.1, 0.1]),
                "device_type": rng.choice(device_types, size=size, p=[0.6, 0.35, 0.05]),
                "country": rng.choice(countries, size=size, p=[0.7, 0.05, 0.05, 0.1, 0.1]),
            }
        )

    norm_df = sample_categories(n_norm)
    anom_df = sample_categories(n_anom)

    df_norm = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i:08d}" for i in range(n_norm)],
            "timestamp": ts[:n_norm],
            "amount_clp": amounts_norm,
        }
    ).join(norm_df)

    df_anom = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i+n_norm:08d}" for i in range(n_anom)],
            "timestamp": ts[n_norm:],
            "amount_clp": amounts_anom,
        }
    ).join(anom_df)

    df_norm["is_anomaly"] = 0
    df_anom["is_anomaly"] = 1

    df = pd.concat([df_norm, df_anom], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["claim_amount_ratio"] = df["amount_clp"] / (df["amount_clp"].median() + 1e-9)

    return df


def train_val_test_split(df: pd.DataFrame, seed: int = 42):
    """Split dataframe into 70/15/15 train/val/test sets."""

    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    train_end = int(0.7 * len(df))
    val_end = int(0.85 * len(df))
    train_idx, val_idx, test_idx = idx[:train_end], idx[train_end:val_end], idx[val_end:]
    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]
