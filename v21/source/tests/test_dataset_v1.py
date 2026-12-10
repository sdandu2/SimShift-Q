"""Tests use artificial fixtures, not measured quantum-network data."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from simshift_q.data.splits import build_experiment_specs
from simshift_q.data.preprocessing import (window_one_run, prepare_window_dataset, save_window_dataset)


BASE = {
    "experiment_name": "base", "random_seed": 31,
    "simulation": {"classical_delay_ms": 0.1},
}
DATASET = {
    "experiment_prefix": "unit_test",
    "in_distribution": {
        "classical_delay_ms": 0.1,
        "train_seeds": [31, 32], "validation_seeds": [33], "test_seeds": [34],
    },
    "shifted_test": {"seeds": [34], "classical_delays_ms": [0.3, 0.5]},
}


def test_study_splits_keep_seeds_separate():
    specs = build_experiment_specs(BASE, DATASET)
    assert len(specs) == 6
    assert {x["seed"] for x in specs if x["split"] == "train"} == {31, 32}
    assert {x["seed"] for x in specs if x["split"] == "shift_test"} == {34}
    assert {x["classical_delay_ms"] for x in specs if x["split"] == "shift_test"} == {0.3, 0.5}
    assert specs[0]["config"]["simulation"]["classical_delay_ms"] == 0.1
    assert BASE["simulation"]["classical_delay_ms"] == 0.1


def test_reject_shift_seed_leakage():
    conf = deepcopy(DATASET)
    conf["shifted_test"]["seeds"] = [31]
    with pytest.raises(ValueError, match="held-out"):
        build_experiment_specs(BASE, conf)


def make_valid_trace(name: str, n: int, base: int, seed: int) -> pd.DataFrame:
    counts = np.arange(n) + base
    data = {
        "run_id": [name] * n,
        "seed": [seed] * n,
        "bin_index": np.arange(1, n + 1),
        "time_bin_start_ps": np.arange(n) * 100,
        "time_bin_end_ps": np.arange(1, n + 1) * 100,
        "observed_at_ps": np.arange(1, n + 1) * 100 - 1,
        "new_delivered_pairs": counts,
        "cumulative_delivered_pairs": counts.cumsum(),
        "request_approved_so_far": [True] * n,
    }
    for name_prefix in ("r1", "r2", "r3"):
        data[f"{name_prefix}_raw_memories"] = [4] * n
        data[f"{name_prefix}_occupied_memories"] = [4] * n
        data[f"{name_prefix}_entangled_memories"] = [0] * n
        data[f"{name_prefix}_purified_memories"] = [0] * n
        data[f"{name_prefix}_total_memories"] = [8] * n
        data[f"{name_prefix}_nonraw_fraction"] = [0.5] * n
    return pd.DataFrame(data)


def test_window_future_only_and_same_run():
    trace = make_valid_trace("train31", 25, 0, 31)
    X, y, idx = window_one_run(trace, input_columns=["new_delivered_pairs", "r1_nonraw_fraction"],
                               target_column="new_delivered_pairs", lookback=8, horizon=5)
    assert X.shape == (13, 8, 2)
    assert y.shape == (13, 5)
    np.testing.assert_equal(X[0, :, 0], np.arange(8))
    np.testing.assert_equal(y[0], np.arange(8, 13))
    assert idx.iloc[0]["forecast_origin_bin"] == 8
    assert idx.iloc[0]["first_target_bin"] == 9
    assert idx.iloc[0]["last_target_bin"] == 13


def test_train_only_scaling_and_idempotent_save(tmp_path):
    specs = build_experiment_specs(BASE, DATASET)
    rows = []
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for spec in specs:
        # High-valued validation and test fixtures must not affect scaler.
        offset = 0 if spec["split"] == "train" else 1000
        trace = make_valid_trace(spec["run_id"], 25, offset, spec["seed"])
        f = raw / (spec["run_id"] + ".csv")
        trace.to_csv(f, index=False)
        rows.append({
            "run_id": spec["run_id"], "seed": spec["seed"],
            "split": spec["split"], "regime": spec["regime"],
            "classical_delay_ms": spec["classical_delay_ms"],
            "raw_csv": str(f.relative_to(tmp_path)).replace("\\", "/"), "n_bins": 25,
        })
    arrays, idx, scaler = prepare_window_dataset(pd.DataFrame(rows), tmp_path,
        input_columns=["new_delivered_pairs", "r1_nonraw_fraction"],
        target_column="new_delivered_pairs", lookback=8, horizon=5)
    assert abs(scaler["target_mean"] - 12) < 1e-5
    assert scaler["feature_mean"] == [12.0, 0.5]
    assert arrays["train"]["X"].shape == (26, 8, 2)
    assert arrays["shift_test"]["y"].shape == (26, 5)
    assert idx["train"]["run_id"].nunique() == 2
    dest = tmp_path / "data" / "processed" / "test"
    assert save_window_dataset(arrays, idx, scaler, dest) is False
    assert save_window_dataset(arrays, idx, scaler, dest) is True
    changed_scaler = dict(scaler, target_mean=999.0)
    with pytest.raises(FileExistsError, match="normalization"):
        save_window_dataset(arrays, idx, changed_scaler, dest)
