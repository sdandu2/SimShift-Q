"""Run-isolated, schedule-consistent V9 development benchmarks.

This module deliberately separates the development split from the frozen
V11 evaluation. Every supervised baseline trains on entire V9 training runs
and the results shown by this module are *development*, not held-out paper
claims. The simulated target is an end-to-end delivered-pair count per 5 ms.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from simshift_q.data.coherence_windows_v9 import prepare_v9_windows
from simshift_q.evaluation.v2_experiment import (
    make_future_schedule, schedule_gated_average, train_active_mean_rate,
)


@dataclass(frozen=True)
class DevelopmentData:
    arrays: dict
    indexes: dict
    manifests: dict
    scaler: dict
    future: dict
    history_channels: tuple[int, ...]
    root: Path
    config: dict


def load_v9_development(root: Path) -> DevelopmentData:
    """Use only seed-disjoint V9 training and validation runs.

    Checks that the regenerated train-only normalizer matches the frozen V9
    scaler exactly (within floating point tolerance). Never accesses V9 test
    or V11 trace files.
    """
    root = Path(root).resolve()
    config = yaml.safe_load((root / "configs/coherence_v9.yaml").read_text(encoding="utf-8"))
    pilot = yaml.safe_load((root / config["base_config"]).read_text(encoding="utf-8"))
    data_dir = root / "data/processed" / config["output"]["dataset_name"]
    manifests = {}
    for split in ("train", "validation"):
        path = data_dir / f"{split}_run_manifest.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing V9 {split} manifest: {path}. Restore the separately released "
                "SimShift-Q_Research_Artifacts_v0.1.0.zip first."
            )
        manifests[split] = pd.read_csv(path)
        if manifests[split].empty or set(manifests[split]["split"]) != {split}:
            raise ValueError(f"Invalid V9 {split} manifest")
    if set(manifests["train"].seed) & set(manifests["validation"].seed):
        raise AssertionError("Training and validation share scenario seeds")
    if set(manifests["train"].run_id) & set(manifests["validation"].run_id):
        raise AssertionError("Training and validation share run IDs")
    all_manifest = pd.concat(list(manifests.values()), ignore_index=True)
    fc = config["forecasting"]
    arrays, indexes, scaler = prepare_v9_windows(
        all_manifest, root, input_columns=fc["input_columns"],
        target_column=fc["target_column"],
        lookback=int(fc["lookback_bins"]), horizon=int(fc["horizon_bins"]),
        stride=int(fc["stride_bins"]),
    )
    frozen_path = data_dir / "scaler.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(f"Missing frozen training-only scaler: {frozen_path}")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for key in ("feature_mean", "feature_std", "target_mean", "target_std"):
        if not np.allclose(np.asarray(scaler[key], float),
                           np.asarray(frozen[key], float), atol=1e-7, rtol=1e-7):
            raise AssertionError(f"Reconstructed V9 scaler differs from archived {key}")
    if frozen["input_columns"] != fc["input_columns"]:
        raise AssertionError("V9 archived feature order differs from experiment config")
    future = {
        split: make_future_schedule(
            indexes[split], all_manifest, horizon=int(fc["horizon_bins"]),
            time_bin_ms=float(pilot["simulation"]["time_bin_ms"]),
            duration_ms=float(pilot["simulation"]["duration_ms"]),
        )
        for split in ("train", "validation")
    }
    # Identical history information to the coherence-aware adaptation.
    history_names = list(fc["history_features"]) + [fc["coherence_feature"]]
    history_channels = tuple(fc["input_columns"].index(name) for name in history_names)
    if len(set(history_channels)) != len(history_channels):
        raise AssertionError("Duplicate history channel selected")
    for split in ("train", "validation"):
        if len(arrays[split]["X"]) != len(indexes[split]) or len(future[split]) != len(indexes[split]):
            raise AssertionError("Split windows, schedule and index must align")
        if not np.isfinite(arrays[split]["X"]).all() or not np.isfinite(arrays[split]["y"]).all():
            raise AssertionError("Nonfinite development input or target")
    return DevelopmentData(arrays, indexes, manifests, frozen, future,
                           history_channels, root, config)


def tabular_features(x: np.ndarray, future: np.ndarray,
                     history_channels: tuple[int, ...]) -> np.ndarray:
    """Past observed channels + planned future schedule; NO future outcomes."""
    if x.ndim != 3 or future.ndim != 3 or len(x) != len(future) or future.shape[2] != 3:
        raise ValueError("Expected [windows, history, channels] and [windows, horizon, 3]")
    if len(x) == 0 or not history_channels or len(set(history_channels)) != len(history_channels):
        raise ValueError("Empty windows or invalid history channels")
    if any(channel < 0 or channel >= x.shape[2] for channel in history_channels):
        raise ValueError("History channel out of bounds")
    features = np.concatenate([
        x[:, :, list(history_channels)].reshape(len(x), -1),
        future.reshape(len(x), -1),
    ], axis=1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite tabular features")
    return features


def physical_counts(normalized: np.ndarray, scaler: dict, future: np.ndarray) -> np.ndarray:
    """Inverse normalize, enforce nonnegative counts and known inactive bins."""
    normalized = np.asarray(normalized, dtype=float)
    if normalized.ndim != 2 or future.shape[:2] != normalized.shape or future.shape[2] != 3:
        raise ValueError("Predictions and future schedule shapes mismatch")
    if not np.isfinite(normalized).all():
        raise ValueError("Nonfinite model predictions")
    raw = normalized * float(scaler["target_std"]) + float(scaler["target_mean"])
    raw = np.maximum(raw, 0) * future[:, :, 0]
    return raw.astype(np.float32)


def run_level_scores(truth: np.ndarray, predictions: np.ndarray,
                     index: pd.DataFrame, manifest: pd.DataFrame,
                     schedule: np.ndarray, *, model: str) -> pd.DataFrame:
    """Compute run-level errors, not independent per-window 'test examples'."""
    if truth.shape != predictions.shape or truth.shape != schedule.shape[:2] or len(index) != len(truth):
        raise ValueError("Shapes must match")
    if not np.isfinite(truth).all() or not np.isfinite(predictions).all():
        raise ValueError("Nonfinite counts")
    if (predictions < -1e-6).any() or (np.abs(predictions[schedule[:, :, 0] == 0]) > 1e-5).any():
        raise AssertionError("Forecasts must be nonnegative and zero in inactive bins")
    if index.run_id.isna().any() or manifest.run_id.duplicated().any():
        raise ValueError("Invalid provenance")
    info = manifest.set_index("run_id")
    rows = []
    for run_id, positions in index.groupby("run_id", sort=False).indices.items():
        if run_id not in info.index:
            raise AssertionError(f"Unmatched run {run_id}")
        ix = np.asarray(positions, dtype=int)
        actual, pred, active = truth[ix], predictions[ix], schedule[ix, :, 0] > 0.5
        error = pred - actual
        rows.append({
            "model": model,
            "run_id": run_id,
            "seed": int(info.at[run_id, "seed"]),
            "classical_delay_ms": float(info.at[run_id, "classical_delay_ms"]),
            "coherence_time_s": float(info.at[run_id, "coherence_time_s"]),
            "total_delivered_pairs": float(info.at[run_id, "total_delivered_pairs"]),
            "throughput_regime": "zero" if info.at[run_id, "total_delivered_pairs"] == 0 else "functioning",
            "mae": float(np.abs(error).mean()),
            "active_mae": float(np.abs(error)[active].mean()) if active.any() else np.nan,
            "rmse": float(np.sqrt(np.square(error).mean())),
            "bias": float(error.mean()),
            "n_forecast_windows": len(ix),
        })
    return pd.DataFrame(rows)


def summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight complete run averages. Active MAE averages active run errors."""
    if scores.empty:
        raise ValueError("No scores")
    rows = []
    for name, group in scores.groupby("model", sort=False):
        rows.append({
            "model": name,
            "runs": int(group.run_id.nunique()),
            "scenario_families": int(group.seed.nunique()),
            "mean_run_mae": float(group.mae.mean()),
            "mean_run_rmse": float(group.rmse.mean()),
            "mean_run_active_mae": float(group.active_mae.mean()),
            "mean_run_bias": float(group.bias.mean()),
            "functioning_run_mae": float(group.loc[group.throughput_regime == "functioning", "mae"].mean()),
            "zero_run_mae": float(group.loc[group.throughput_regime == "zero", "mae"].mean()),
        })
    return pd.DataFrame(rows).sort_values("mean_run_mae", kind="stable")


def fit_predict_baselines(data: DevelopmentData, *, methods: tuple[str, ...] =
                          ("ridge", "histgb", "lightgbm", "dlinear_covariate", "frozen_patchtst_v9"),
                          seed: int = 31, quick: bool = False) -> dict[str, np.ndarray]:
    """Fit using V9 train only and predict V9 validation; fixed hyperparameters."""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor

    xtrain, xval = (tabular_features(data.arrays[s]["X"], data.future[s], data.history_channels)
                    for s in ("train", "validation"))
    ytrain = data.arrays["train"]["y"]
    horizon = ytrain.shape[1]
    outputs = {}

    # Include an explainable baseline calibrated on TRAIN runs only.
    baseline = schedule_gated_average(
        data.arrays["validation"]["X"], data.future["validation"], data.scaler,
        target_channel=data.scaler["input_columns"].index(data.scaler["target_column"]),
        active_fallback=train_active_mean_rate(data.manifests["train"], data.root),
        average_bins=4,
    )
    outputs["schedule_gated_average"] = physical_counts(baseline, data.scaler, data.future["validation"])

    for method in methods:
        if method == "ridge":
            reg = Ridge(alpha=10.0)
            reg.fit(xtrain, ytrain)
            pred = reg.predict(xval)
        elif method == "histgb":
            cols = []
            for h in range(horizon):
                reg = HistGradientBoostingRegressor(
                    max_iter=50 if quick else 120, learning_rate=0.055,
                    max_leaf_nodes=15, min_samples_leaf=24,
                    l2_regularization=5.0, early_stopping=False,
                    random_state=seed,
                )
                reg.fit(xtrain, ytrain[:, h]); cols.append(reg.predict(xval))
            pred = np.column_stack(cols)
        elif method == "lightgbm":
            try:
                from lightgbm import LGBMRegressor
            except ImportError as exc:
                raise ImportError("Install the optional benchmark dependency: python -m pip install lightgbm") from exc
            # Keep identical feature names at fit and inference (also avoids
            # recent scikit-learn / LightGBM feature-name warnings).
            train_frame = pd.DataFrame(xtrain)
            validation_frame = pd.DataFrame(xval, columns=train_frame.columns)
            cols = []
            for h in range(horizon):
                reg = LGBMRegressor(
                    n_estimators=50 if quick else 150, learning_rate=0.04,
                    max_depth=-1, num_leaves=15, min_child_samples=30,
                    reg_lambda=5.0, n_jobs=2, random_state=seed,
                    verbosity=-1, deterministic=True, force_col_wise=True,
                )
                reg.fit(train_frame, np.ascontiguousarray(ytrain[:, h]))
                cols.append(reg.predict(validation_frame))
            pred = np.column_stack(cols)
        elif method == "frozen_patchtst_v9":
            from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
            from simshift_q.models.physical_v4 import CountForecastHead
            from simshift_q.models.feature_training import predict_feature_model
            import torch

            checkpoint = (data.root / "results/checkpoints/"
                "coherence_aware_v9_seed31_20261030T161143Z/coherence_aware.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing frozen V9 reference checkpoint: {checkpoint}")
            fc = data.config["forecasting"]
            backbone = FeatureFusionPatchTST(
                lookback=int(fc["lookback_bins"]), horizon=int(fc["horizon_bins"]),
                n_channels=len(data.history_channels), n_future_features=3,
                **data.config["model"],
            )
            model = CountForecastHead(backbone, data.scaler["target_mean"],
                                      data.scaler["target_std"], nonnegative=True)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            pred = predict_feature_model(
                model, data.arrays["validation"]["X"][:, :, list(data.history_channels)],
                data.future["validation"], device=torch.device("cpu"),
            )
        elif method == "dlinear_covariate":
            from .dlinear_covariate import train_predict_dlinear
            pred = train_predict_dlinear(
                data.arrays["train"]["X"][:, :, list(data.history_channels)],
                data.future["train"], ytrain,
                data.arrays["validation"]["X"][:, :, list(data.history_channels)],
                data.future["validation"], data.arrays["validation"]["y"],
                seed=seed, quick=quick,
            )
        else:
            raise ValueError(f"Unknown baseline {method!r}")
        outputs[method] = physical_counts(pred, data.scaler, data.future["validation"])
    return outputs


def run_development(root: Path, output_dir: Path, *,
                    methods: tuple[str, ...] = ("ridge", "histgb", "lightgbm", "dlinear_covariate", "frozen_patchtst_v9"),
                    seed: int = 31, quick: bool = False) -> pd.DataFrame:
    """Evaluate V9 validation only; no V11 artifact consumption or selection."""
    data = load_v9_development(root)
    truth = (data.arrays["validation"]["y"] * float(data.scaler["target_std"])
             + float(data.scaler["target_mean"]))
    predictions = fit_predict_baselines(data, methods=methods, seed=seed, quick=quick)
    scores = pd.concat([
        run_level_scores(truth, pred, data.indexes["validation"],
                         data.manifests["validation"], data.future["validation"], model=name)
        for name, pred in predictions.items()
    ], ignore_index=True)
    summary = summary_table(scores)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "run_scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    metadata = {
        "experiment": "v0.2 development baseline comparison",
        "status": "development_only_not_frozen_holdout",
        "dataset": "V9 training/validation (NOT V11)",
        "training_seeds": sorted(int(v) for v in data.manifests["train"].seed.unique()),
        "validation_seeds": sorted(int(v) for v in data.manifests["validation"].seed.unique()),
        "training_runs": int(len(data.manifests["train"])),
        "validation_runs": int(len(data.manifests["validation"])),
        "validation_windows": int(len(truth)),
        "history_bins": int(data.scaler["lookback_bins"]),
        "horizon_bins": int(data.scaler["horizon_bins"]),
        "methods": list(predictions),
        "seed": int(seed),
        "quick_mode": bool(quick),
        "note": "Validation outcomes were used for model development. These numbers are not "
                "comparable with V11 paper results and must not be called held-out SOTA results.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Independent audit trail: one row for each future target bin.
    index = data.indexes["validation"]
    forecast_rows = []
    for name, pred in predictions.items():
        frame = pd.DataFrame({
            "model": np.repeat(name, len(truth) * truth.shape[1]),
            "run_id": np.repeat(index.run_id.to_numpy(), truth.shape[1]),
            "forecast_origin_bin": np.repeat(index.forecast_origin_bin.to_numpy(), truth.shape[1]),
            "horizon_step": np.tile(np.arange(1, truth.shape[1] + 1), len(truth)),
            "actual": truth.reshape(-1), "predicted": pred.reshape(-1),
            "scheduled_active": data.future["validation"][:, :, 0].reshape(-1),
        })
        forecast_rows.append(frame)
    pd.concat(forecast_rows, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    return summary
