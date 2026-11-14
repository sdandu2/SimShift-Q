"""Leakage-safe multivariate forecasting windows and train-only normalization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from simshift_q.simulation.trace_export import validate_trace


def window_one_run(trace: pd.DataFrame, *, input_columns: list[str], target_column: str,
                   lookback: int, horizon: int, stride: int = 1):
    """Return raw windows. Targets start strictly after the forecast origin."""
    if lookback < 1 or horizon < 1 or stride < 1:
        raise ValueError("lookback, horizon, stride must be positive")
    needed = [*input_columns, target_column, "run_id", "bin_index"]
    missing = sorted(set(needed) - set(trace.columns))
    if missing:
        raise ValueError(f"Missing required trace columns: {missing}")
    if trace["run_id"].nunique() != 1:
        raise ValueError("Input windows must contain exactly one complete run")
    if trace["bin_index"].tolist() != list(range(1, len(trace) + 1)):
        raise AssertionError("Unexpected bin order")
    if trace[needed].isna().any().any():
        raise AssertionError("Null values in forecasting data")
    if len(trace) < lookback + horizon:
        raise ValueError(f"Not enough bins: {len(trace)} < lookback+horizon={lookback+horizon}")

    x_values = trace[input_columns].to_numpy(dtype=np.float32)
    y_values = trace[target_column].to_numpy(dtype=np.float32)
    X, y, origins = [], [], []
    for start in range(0, len(trace) - lookback - horizon + 1, stride):
        origin = start + lookback - 1
        future_start = origin + 1
        future_end = future_start + horizon
        X.append(x_values[start:origin + 1])
        y.append(y_values[future_start:future_end])
        origins.append({
            "run_id": str(trace["run_id"].iloc[0]),
            "forecast_origin_bin": int(trace["bin_index"].iloc[origin]),
            "first_target_bin": int(trace["bin_index"].iloc[future_start]),
            "last_target_bin": int(trace["bin_index"].iloc[future_end - 1]),
        })
    return np.stack(X), np.stack(y), pd.DataFrame(origins)


def prepare_window_dataset(manifest: pd.DataFrame, root: Path, *, input_columns: list[str],
                           target_column: str, lookback: int, horizon: int, stride: int = 1):
    """Build normalized arrays per split; fit statistics using train runs only."""
    root = Path(root)
    required = {"run_id", "split", "regime", "seed", "classical_delay_ms", "raw_csv", "n_bins"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(manifest.columns))}")
    if manifest["run_id"].duplicated().any():
        raise ValueError("Duplicate run IDs in manifest")

    traces = {}
    for row in manifest.itertuples(index=False):
        path = root / row.raw_csv
        trace = pd.read_csv(path)
        validate_trace(trace, int(row.n_bins))
        if trace["run_id"].nunique() != 1 or trace["run_id"].iloc[0] != row.run_id:
            raise AssertionError(f"Trace provenance mismatch for {row.run_id}")
        traces[row.run_id] = trace

    # Raw per-bin values from TRAIN runs only; no validation/test/shift information.
    train_rows = manifest[manifest["split"] == "train"]
    if train_rows.empty:
        raise ValueError("Empty training split")
    fit_data = np.concatenate([traces[run_id][input_columns].to_numpy(dtype=np.float64)
                               for run_id in train_rows["run_id"]], axis=0)
    feature_mean = fit_data.mean(axis=0)
    feature_std = fit_data.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    train_target = np.concatenate([traces[run_id][target_column].to_numpy(dtype=np.float64)
                                   for run_id in train_rows["run_id"]])
    target_mean = float(train_target.mean())
    target_std = float(train_target.std())
    if target_std < 1e-8:
        target_std = 1.0

    arrays = {}
    indexes = {}
    for split in ("train", "validation", "test", "shift_test"):
        group = manifest[manifest["split"] == split]
        if group.empty:
            raise ValueError(f"Empty split: {split}")
        xs, ys, rows = [], [], []
        for entry in group.itertuples(index=False):
            X, y, index = window_one_run(
                traces[entry.run_id], input_columns=input_columns, target_column=target_column,
                lookback=lookback, horizon=horizon, stride=stride,
            )
            index["split"] = split
            index["regime"] = entry.regime
            index["seed"] = entry.seed
            index["classical_delay_ms"] = entry.classical_delay_ms
            xs.append(X)
            ys.append(y)
            rows.append(index)
        all_x = np.concatenate(xs, axis=0)
        all_y = np.concatenate(ys, axis=0)
        arrays[split] = {
            "X": ((all_x - feature_mean) / feature_std).astype(np.float32),
            "y": ((all_y - target_mean) / target_std).astype(np.float32),
        }
        indexes[split] = pd.concat(rows, ignore_index=True)
        if len(arrays[split]["X"]) != len(indexes[split]):
            raise AssertionError("Metadata and input windows are misaligned")
        if not (indexes[split]["first_target_bin"] == indexes[split]["forecast_origin_bin"] + 1).all():
            raise AssertionError("Forecast leakage from future bins")
        if not (indexes[split]["last_target_bin"] == indexes[split]["forecast_origin_bin"] + horizon).all():
            raise AssertionError("Incorrect horizon endpoint")

    train_ids = set(indexes["train"]["run_id"])
    for split in ("validation", "test", "shift_test"):
        if train_ids & set(indexes[split]["run_id"]):
            raise AssertionError("Train run leaked across split boundary")
    scaler = {
        "input_columns": list(input_columns),
        "target_column": target_column,
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "target_mean": target_mean,
        "target_std": target_std,
        "fit_split": "train",
        "lookback_bins": lookback,
        "horizon_bins": horizon,
        "stride_bins": stride,
        "x_shape": "[examples, lookback_bins, input_channels]",
        "y_shape": "[examples, horizon_bins]",
        "note": "Targets normalized with train-only statistics; inverse: y_raw=y_norm*target_std+target_mean",
    }
    return arrays, indexes, scaler


def save_window_dataset(arrays: dict, indexes: dict, scaler: dict, directory: Path) -> bool:
    """Save once, or verify that existing artifacts are byte-equivalent in values."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    expected = [directory / "scaler.json"]
    for split in arrays:
        expected += [directory / f"{split}_windows.npz", directory / f"{split}_windows_index.csv"]
    existing = [path for path in expected if path.exists()]
    if existing:
        if len(existing) != len(expected):
            raise FileExistsError("Partially saved dataset detected; inspect files before rerunning")
        saved_scaler = json.loads((directory / "scaler.json").read_text(encoding="utf-8"))
        if saved_scaler != scaler:
            raise FileExistsError("Saved normalization configuration differs; refusing overwrite")
        for split, components in arrays.items():
            with np.load(directory / f"{split}_windows.npz") as saved:
                for name, value in components.items():
                    if not np.array_equal(saved[name], value):
                        raise FileExistsError(f"Saved {split} {name} values differ; refusing overwrite")
            saved_index = pd.read_csv(directory / f"{split}_windows_index.csv")
            pd.testing.assert_frame_equal(saved_index, indexes[split], check_dtype=False)
        return True
    for split, components in arrays.items():
        np.savez_compressed(directory / f"{split}_windows.npz", **components)
        indexes[split].to_csv(directory / f"{split}_windows_index.csv", index=False)
    (directory / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    return False
