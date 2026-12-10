"""Simple forecasting baselines using only observed history."""

from __future__ import annotations

import numpy as np


def history_baseline(X: np.ndarray, *, horizon: int, delivery_channel: int,
                     scaler: dict, method: str, average_bins: int = 4) -> np.ndarray:
    """Return predictions in normalized target units; X is feature-scaled."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or horizon < 1:
        raise ValueError("Expected X with shape [N, lookback, channels]")
    if delivery_channel < 0 or delivery_channel >= X.shape[-1]:
        raise ValueError("Invalid delivery_channel")
    if method == "persistence":
        history_scaled = X[:, -1, delivery_channel]
    elif method == "moving_average":
        if not 1 <= average_bins <= X.shape[1]:
            raise ValueError("average_bins must be between 1 and lookback")
        history_scaled = X[:, -average_bins:, delivery_channel].mean(axis=1)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    # X and y may have different scaling stats; convert via physical units.
    observed_count = (
        history_scaled * float(scaler["feature_std"][delivery_channel])
        + float(scaler["feature_mean"][delivery_channel])
    )
    target_scaled = (observed_count - float(scaler["target_mean"])) / float(scaler["target_std"])
    return np.repeat(target_scaled[:, None], horizon, axis=1).astype(np.float32)
