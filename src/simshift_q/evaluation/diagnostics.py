"""Post-hoc diagnostics for previously saved multi-horizon forecasts.

Only evaluation outputs are read. Phase labels are assigned using recorded
simulation schedules, not used as model features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["split", "run_id", "forecast_origin_bin", "horizon_step", "target_bin"]
REQUIRED = set(KEYS + ["seed", "classical_delay_ms", "model", "actual_pairs", "predicted_pairs"])
PHASE_ORDER = ["pre_request", "startup", "steady_active", "shutdown", "post_request"]


def validate_predictions(predictions: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Audit exported forecast identities and agreement among model labels."""
    absent = REQUIRED - set(predictions.columns)
    if absent:
        raise ValueError(f"Prediction export is missing columns: {sorted(absent)}")
    if not {"run_id", "split", "classical_delay_ms", "seed"}.issubset(manifest.columns):
        raise ValueError("Run manifest is missing run/split/condition identifiers")
    if predictions.empty or manifest["run_id"].duplicated().any():
        raise ValueError("Empty predictions or duplicate run IDs in manifest")
    if predictions[KEYS + ["model"]].duplicated().any():
        raise ValueError("Duplicate forecast/model/step rows")
    if predictions["model"].isna().any() or predictions["run_id"].isna().any():
        raise ValueError("Null model or run ID")
    for col in ["actual_pairs", "predicted_pairs", "classical_delay_ms"]:
        if not np.isfinite(pd.to_numeric(predictions[col], errors="coerce")).all():
            raise ValueError(f"Nonfinite {col}")
    for col in ["target_bin", "horizon_step", "forecast_origin_bin"]:
        if not np.isfinite(pd.to_numeric(predictions[col], errors="coerce")).all():
            raise ValueError(f"Invalid {col}")
    if (predictions["horizon_step"] < 1).any():
        raise ValueError("Horizon steps must be positive")
    if not (predictions["target_bin"] == predictions["forecast_origin_bin"] + predictions["horizon_step"]).all():
        raise ValueError("Forecast target times don't follow origins")
    if (predictions["actual_pairs"] < 0).any():
        raise ValueError("Negative observed pair counts")

    expected = manifest.set_index("run_id")
    if not set(predictions["run_id"]).issubset(set(expected.index)):
        raise ValueError("Forecasts reference run IDs absent from manifest")
    for col in ("split", "seed", "classical_delay_ms"):
        mapped = predictions["run_id"].map(expected[col])
        if col == "classical_delay_ms":
            matches = np.isclose(mapped.astype(float), predictions[col].astype(float))
        else:
            matches = mapped.astype(str).to_numpy() == predictions[col].astype(str).to_numpy()
        if not np.all(matches):
            raise ValueError(f"Run/forecast {col} does not match manifest")

    # The ground truth at each origin/step must be identical across models.
    actual_variations = predictions.groupby(KEYS, sort=False)["actual_pairs"].nunique(dropna=False)
    if (actual_variations > 1).any():
        raise ValueError("Models disagree about the actual target at the same forecast")

    # Every model must be evaluated on exactly the same forecast identities.
    models = set(predictions["model"].unique())
    if not {"PatchTST", "persistence", "moving_average"}.issubset(models):
        raise ValueError("Expected PatchTST, persistence, and moving_average predictions")
    forecast_counts = predictions.groupby(KEYS, sort=False)["model"].nunique()
    if not (forecast_counts == len(models)).all():
        raise ValueError("Some forecasts are missing one or more model predictions")


def phase_for_bins(bins: np.ndarray, *, request_start_ms: float, request_end_ms: float,
                   bin_width_ms: float, boundary_bins: int = 2) -> np.ndarray:
    """Label target bins using a half-open [request_start, request_end) interval."""
    if bin_width_ms <= 0 or boundary_bins < 1 or request_end_ms <= request_start_ms:
        raise ValueError("Invalid request window or bin width")
    start_units = request_start_ms / bin_width_ms
    end_units = request_end_ms / bin_width_ms
    if not (np.isclose(start_units, round(start_units)) and np.isclose(end_units, round(end_units))):
        raise ValueError("Request times must align to bin edges for these labels")
    first_active = int(round(start_units)) + 1
    last_active = int(round(end_units))
    if last_active - first_active + 1 < 2 * boundary_bins + 1:
        raise ValueError("Active interval is too short for these phase labels")
    b = np.asarray(bins, dtype=np.int64)
    if b.size == 0 or (b < 1).any():
        raise ValueError("Positive target-bin indices are required")
    labels = np.full(b.shape, "post_request", dtype=object)
    labels[b < first_active] = "pre_request"
    labels[(b >= first_active) & (b < first_active + boundary_bins)] = "startup"
    labels[(b >= first_active + boundary_bins) & (b <= last_active - boundary_bins)] = "steady_active"
    labels[(b > last_active - boundary_bins) & (b <= last_active + boundary_bins)] = "shutdown"
    return labels


def attach_phases(predictions: pd.DataFrame, run_configs: dict[str, dict], *, boundary_bins: int = 2) -> pd.DataFrame:
    """Decorate predictions with evaluation-only schedule labels."""
    output = predictions.copy()
    output["phase"] = None
    for run_id, positions in output.groupby("run_id", sort=False).indices.items():
        if run_id not in run_configs:
            raise KeyError(f"Missing simulation configuration for {run_id}")
        cfg = run_configs[run_id]["simulation"]
        idx = np.asarray(positions, dtype=int)
        output.iloc[idx, output.columns.get_loc("phase")] = phase_for_bins(
            output.iloc[idx]["target_bin"].to_numpy(),
            request_start_ms=float(cfg["request_start_ms"]),
            request_end_ms=float(cfg["request_end_ms"]),
            bin_width_ms=float(cfg["time_bin_ms"]),
            boundary_bins=boundary_bins,
        )
    return output


def score_runs(predictions: pd.DataFrame, *, by_phase: bool = False) -> pd.DataFrame:
    """Summarize MAE, RMSE, signed bias, and dispersion inside each full run."""
    groups = ["split", "classical_delay_ms", "run_id", "seed", "model"]
    if by_phase:
        groups.insert(-1, "phase")
    rows = []
    for key, group in predictions.groupby(groups, sort=False, dropna=False):
        actual = group["actual_pairs"].to_numpy(dtype=float)
        prediction = group["predicted_pairs"].to_numpy(dtype=float)
        err = prediction - actual
        row = dict(zip(groups, key))
        row.update({
            "forecast_values": len(group),
            "unique_target_bins": group["target_bin"].nunique(),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt(np.square(err).mean())),
            "bias": float(err.mean()),
            "actual_mean": float(actual.mean()),
            "actual_std": float(actual.std(ddof=0)),
            "prediction_mean": float(prediction.mean()),
            "prediction_std": float(prediction.std(ddof=0)),
            "negative_pct": float(100 * (prediction < 0).mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def paired_skill(run_scores: pd.DataFrame, *, baseline: str = "moving_average", by_phase: bool = False) -> pd.DataFrame:
    """Compare models on matched run + optionally target phase; no window-level pseudo-replicates."""
    keys = ["split", "classical_delay_ms", "run_id", "seed"]
    if by_phase:
        keys.append("phase")
    pivot = run_scores.pivot(index=keys, columns="model", values="mae")
    if baseline not in pivot.columns or "PatchTST" not in pivot.columns:
        raise ValueError("Missing PatchTST or baseline scores")
    table = pivot.reset_index()[keys + ["PatchTST", baseline]].copy()
    table = table.rename(columns={"PatchTST": "patchtst_mae", baseline: "baseline_mae"})
    table["skill_vs_baseline"] = np.where(
        table["baseline_mae"] > 0,
        1 - table["patchtst_mae"] / table["baseline_mae"].replace(0, np.nan),
        np.nan,
    )
    return table


def fluctuation_scores(predictions: pd.DataFrame, *, horizon_step: int = 1, phase: str = "steady_active") -> pd.DataFrame:
    """Within-run forecast variation and correlation at one fixed horizon."""
    subset = predictions[(predictions["horizon_step"] == horizon_step) & (predictions["phase"] == phase)]
    rows = []
    for key, group in subset.groupby(["split", "classical_delay_ms", "run_id", "seed", "model"], sort=False):
        group = group.sort_values("target_bin")
        actual = group["actual_pairs"].to_numpy(dtype=float)
        predicted = group["predicted_pairs"].to_numpy(dtype=float)
        actual_std = float(actual.std(ddof=0))
        predicted_std = float(predicted.std(ddof=0))
        if len(actual) >= 3 and actual_std > 1e-8 and predicted_std > 1e-8:
            corr = float(np.corrcoef(actual, predicted)[0, 1])
        else:
            corr = np.nan
        rows.append({
            "split": key[0], "classical_delay_ms": key[1], "run_id": key[2],
            "seed": key[3], "model": key[4], "horizon_step": horizon_step,
            "phase": phase, "target_bins": len(group),
            "actual_std": actual_std, "prediction_std": predicted_std,
            "std_ratio": predicted_std / actual_std if actual_std > 1e-8 else np.nan,
            "pearson_r": corr,
        })
    return pd.DataFrame(rows)


def clipped_prediction_scores(predictions: pd.DataFrame, *, model: str = "PatchTST") -> pd.DataFrame:
    """Audit unmodified predictions against a nonnegative projection (post hoc only)."""
    subset = predictions[predictions["model"] == model]
    rows = []
    for key, group in subset.groupby(["split", "classical_delay_ms", "run_id", "seed"], sort=False):
        y = group["actual_pairs"].to_numpy(dtype=float)
        p = group["predicted_pairs"].to_numpy(dtype=float)
        rows.append({
            "split": key[0], "classical_delay_ms": key[1], "run_id": key[2],
            "seed": key[3], "forecast_values": len(p),
            "negative_predictions": int((p < 0).sum()),
            "negative_prediction_pct": float(100 * (p < 0).mean()),
            "original_mae": float(np.abs(p - y).mean()),
            "clipped_mae": float(np.abs(np.maximum(p, 0) - y).mean()),
        })
    return pd.DataFrame(rows)
