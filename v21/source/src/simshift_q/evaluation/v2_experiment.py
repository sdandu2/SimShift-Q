"""Schedule-only future covariates and unbiased run-level comparison helpers."""

from __future__ import annotations
import numpy as np
import pandas as pd


def make_future_schedule(index: pd.DataFrame, manifest: pd.DataFrame, *,
                         horizon: int, time_bin_ms: float, duration_ms: float) -> np.ndarray:
    """Create future-known [active, signed time-to-start, signed time-to-end].

    Bins use their midpoint. No future simulator measurements or labels enter.
    The planned request window is read only from the run-level manifest.
    """
    if horizon < 1 or time_bin_ms <= 0 or duration_ms <= 0:
        raise ValueError("Invalid horizon / bin duration")
    if manifest["run_id"].duplicated().any():
        raise ValueError("Duplicate run IDs")
    aligned = index[["run_id", "forecast_origin_bin", "first_target_bin", "last_target_bin"]].merge(
        manifest[["run_id", "request_start_ms", "request_end_ms"]],
        how="left", on="run_id", sort=False, validate="many_to_one",
    )
    if aligned[["request_start_ms", "request_end_ms"]].isna().any().any():
        raise ValueError("Missing schedule metadata")
    if not (aligned["first_target_bin"] == aligned["forecast_origin_bin"] + 1).all():
        raise AssertionError("Forecast targets overlap observed history")
    if not (aligned["last_target_bin"] == aligned["forecast_origin_bin"] + horizon).all():
        raise AssertionError("Forecast horizon index mismatch")
    target_bin = aligned["forecast_origin_bin"].to_numpy(dtype=float)[:, None] + np.arange(1, horizon + 1)[None, :]
    time_ms = (target_bin - 0.5) * time_bin_ms
    starts = aligned["request_start_ms"].to_numpy(dtype=float)[:, None]
    ends = aligned["request_end_ms"].to_numpy(dtype=float)[:, None]
    if not (starts < ends).all():
        raise ValueError("Invalid request intervals")
    active = ((time_ms >= starts) & (time_ms < ends)).astype(np.float32)
    to_start = np.clip((starts - time_ms) / duration_ms, -1.0, 1.0)
    to_end = np.clip((ends - time_ms) / duration_ms, -1.0, 1.0)
    result = np.stack([active, np.broadcast_to(to_start, active.shape), np.broadcast_to(to_end, active.shape)], axis=-1)
    return result.astype(np.float32)


def train_active_mean_rate(manifest: pd.DataFrame, root) -> float:
    """Compute a startup fallback exclusively from raw TRAIN run active bins."""
    from pathlib import Path
    subset = manifest.loc[manifest["split"] == "train"]
    if subset.empty:
        raise ValueError("Empty training manifest")
    active_values = []
    for row in subset.itertuples(index=False):
        frame = pd.read_csv(Path(root) / row.raw_csv)
        values = frame.loc[frame["scheduled_request_active"] == 1, "new_delivered_pairs"].to_numpy(dtype=float)
        active_values.extend(values.tolist())
    if not active_values:
        raise ValueError("No active training bins")
    return float(np.mean(active_values))


def schedule_gated_average(X: np.ndarray, future_known: np.ndarray, scaler: dict, *,
                           target_channel: int, active_fallback: float, average_bins: int = 4) -> np.ndarray:
    """Moving-average baseline with scheduled on/off mask and train-only cold-start rate."""
    if future_known.shape != (len(X), future_known.shape[1], 3):
        raise ValueError("Future schedule shape mismatch")
    raw = X[:, -average_bins:, target_channel] * scaler["feature_std"][target_channel] + scaler["feature_mean"][target_channel]
    recent_rate = raw.mean(axis=1)
    cold_start = (raw.max(axis=1) <= 1e-8)
    rate = np.where(cold_start, active_fallback, recent_rate)
    future_raw = np.maximum(rate[:, None], 0) * future_known[:, :, 0]
    return ((future_raw - scaler["target_mean"]) / scaler["target_std"]).astype(np.float32)


def phase_by_future_bin(index: pd.DataFrame, manifest: pd.DataFrame, *,
                        horizon: int, time_bin_ms: float, boundary_ms: float = 10.0) -> np.ndarray:
    """Labels each target step based on planned request boundaries only."""
    m = index[["run_id", "forecast_origin_bin"]].merge(
        manifest[["run_id", "request_start_ms", "request_end_ms"]],
        on="run_id", how="left", sort=False, validate="many_to_one",
    )
    if m[["request_start_ms", "request_end_ms"]].isna().any().any():
        raise ValueError("Missing phase schedule")
    ts = (m["forecast_origin_bin"].to_numpy()[:, None] + np.arange(1, horizon + 1)[None, :] - 0.5) * time_bin_ms
    starts = m["request_start_ms"].to_numpy()[:, None]
    ends = m["request_end_ms"].to_numpy()[:, None]
    phase = np.full(ts.shape, "steady_active", dtype="<U16")
    phase[ts < starts] = "pre_request"
    phase[(ts >= starts) & (ts < starts + boundary_ms)] = "startup"
    phase[(ts >= ends - boundary_ms) & (ts < ends + boundary_ms)] = "shutdown"
    phase[ts >= ends + boundary_ms] = "post_request"
    return phase


def per_run_skill(per_run: pd.DataFrame, baseline: str = "moving_average") -> pd.DataFrame:
    """Compute paired MAE skill from run-level scores; negative means worse."""
    base = per_run.loc[per_run["model"] == baseline, ["run_id", "mae"]].rename(columns={"mae": "baseline_mae"})
    combined = per_run.merge(base, on="run_id", how="left", validate="many_to_one")
    if combined["baseline_mae"].isna().any():
        raise AssertionError("Missing baseline run")
    combined["skill_vs_average"] = np.where(
        combined["baseline_mae"] > 0,
        1 - combined["mae"] / combined["baseline_mae"], np.nan,
    )
    return combined
