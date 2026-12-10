"""Adversarial leakage, shape and run-level scoring tests for v0.2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v02 import (
    physical_counts, tabular_features, run_level_scores, summary_table,
)


def test_tabular_features_use_only_past_and_planned_schedule():
    x = np.zeros((2, 16, 4), np.float32)
    x[:, 0, 2] = 3
    x[:, -1, 0] = 4
    future = np.zeros((2, 5, 3), np.float32)
    future[:, 2, 0] = 1
    mat = tabular_features(x, future, (0, 2))
    assert mat.shape == (2, 16 * 2 + 5 * 3)
    assert mat[0, 1] == 3
    assert mat[0, 30] == 4
    assert mat[0, 32 + 2 * 3] == 1
    with pytest.raises(ValueError):
        tabular_features(x, future, (9,))


def test_physical_constraints_clip_negative_and_gate_schedule():
    scaler = {"target_mean": 2.0, "target_std": 3.0}
    norm = np.array([[-2.0, 0.0, 1.0, 2.0, -1.0]], np.float32)
    future = np.zeros((1, 5, 3), np.float32)
    future[0, 1:4, 0] = 1
    out = physical_counts(norm, scaler, future)
    np.testing.assert_allclose(out, [[0., 2., 5., 8., 0.]])


def test_run_level_evaluation_separates_complete_runs_and_active_bins():
    idx = pd.DataFrame({"run_id": ["a", "a", "b"], "forecast_origin_bin": [16, 17, 16]})
    manifest = pd.DataFrame({"run_id": ["a", "b"], "seed": [10, 20],
        "classical_delay_ms": [.1, .3], "coherence_time_s": [.001, .002],
        "total_delivered_pairs": [5, 0]})
    truth = np.array([[0, 2], [1, 0], [0, 0]], float)
    pred = np.array([[0, 3], [2, 0], [0, 0]], float)
    future = np.zeros((3, 2, 3))
    future[:, 1, 0] = 1
    future[1, 0, 0] = 1
    scores = run_level_scores(truth, pred, idx, manifest, future, model="demo")
    assert len(scores) == 2
    assert scores.loc[scores.run_id == "a", "mae"].item() == .5
    assert scores.loc[scores.run_id == "a", "active_mae"].item() == pytest.approx(2/3)
    assert scores.loc[scores.run_id == "b", "throughput_regime"].item() == "zero"
    assert summary_table(scores).iloc[0]["scenario_families"] == 2


def test_scoring_rejects_predictions_outside_request():
    idx = pd.DataFrame({"run_id": ["a"]})
    manifest = pd.DataFrame({"run_id": ["a"], "seed": [31], "classical_delay_ms": [.1],
                             "coherence_time_s": [.01], "total_delivered_pairs": [0]})
    future = np.zeros((1, 2, 3))
    with pytest.raises(AssertionError):
        run_level_scores(np.zeros((1, 2)), np.ones((1, 2)), idx, manifest, future, model="bad")
