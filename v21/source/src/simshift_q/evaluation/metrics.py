"""Forecast-error metrics computed in unnormalized delivered-pair units."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inverse_target(y: np.ndarray, scaler: dict) -> np.ndarray:
    return np.asarray(y) * float(scaler["target_std"]) + float(scaler["target_mean"])


def aggregate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.size == 0:
        raise ValueError("Expected matching nonempty [N, horizon] arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite actuals and predictions")
    errors = predicted - actual
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "negative_prediction_pct": float(100 * (predicted < 0).mean()),
    }


def run_level_metrics(actual: np.ndarray, predicted: np.ndarray,
                      index: pd.DataFrame) -> pd.DataFrame:
    """One row per independent simulator run; overlapping windows remain nested."""
    if len(index) != len(actual) or len(actual) != len(predicted):
        raise ValueError("Window index and predictions must align")
    rows = []
    for run_id, positions in index.groupby("run_id", sort=False).indices.items():
        pos = np.asarray(positions, dtype=int)
        info = index.iloc[pos[0]]
        rows.append({
            "run_id": str(run_id), "split": info["split"],
            "seed": int(info["seed"]),
            "classical_delay_ms": float(info["classical_delay_ms"]),
            "windows": len(pos), **aggregate_metrics(actual[pos], predicted[pos]),
        })
    return pd.DataFrame(rows)


def per_horizon_metrics(actual: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    if actual.shape != predicted.shape or actual.ndim != 2:
        raise ValueError("Expected matching [N, horizon] arrays")
    return pd.DataFrame([
        {"horizon_step": h + 1, **aggregate_metrics(actual[:, h:h + 1], predicted[:, h:h + 1])}
        for h in range(actual.shape[1])
    ])
