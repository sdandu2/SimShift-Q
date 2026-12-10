"""Small, synthetic tests; never presented as measured simulation results."""

import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
from simshift_q.models.feature_training import fit_feature_model, predict_feature_model
from simshift_q.evaluation.v2_experiment import (
    make_future_schedule, schedule_gated_average, phase_by_future_bin, per_run_skill,
)


def _simple_index():
    return pd.DataFrame({"run_id": ["r1", "r1", "r2"],
                         "forecast_origin_bin": [16, 17, 16],
                         "first_target_bin": [17, 18, 17],
                         "last_target_bin": [21, 22, 21]})


def _simple_manifest():
    return pd.DataFrame({"run_id": ["r1", "r2"],
                         "request_start_ms": [90.0, 100.0],
                         "request_end_ms": [110.0, 120.0]})


def test_schedule_uses_manifest_and_future_bin_midpoints():
    result = make_future_schedule(_simple_index(), _simple_manifest(), horizon=5,
                                  time_bin_ms=5, duration_ms=250)
    assert result.shape == (3, 5, 3)
    # r1 origins 16 -> targets 17(82.5 ms), 18(87.5), 19(92.5) ...
    np.testing.assert_array_equal(result[0, :, 0], [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(result[1, :, 0], [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(result[2, :, 0], [0, 0, 0, 0, 1])


def test_schedule_rejects_missing_runs_and_future_overlap():
    bad = _simple_index().copy()
    bad.loc[0, "first_target_bin"] = 16
    with pytest.raises(AssertionError):
        make_future_schedule(bad, _simple_manifest(), horizon=5, time_bin_ms=5, duration_ms=250)
    missing = _simple_manifest().iloc[:1].copy()
    with pytest.raises(ValueError):
        make_future_schedule(_simple_index(), missing, horizon=5, time_bin_ms=5, duration_ms=250)


def test_phase_boundaries_are_target_step_specific():
    phase = phase_by_future_bin(_simple_index(), _simple_manifest(), horizon=5,
                                time_bin_ms=5, boundary_ms=10)
    assert phase[0, 0] == "pre_request"
    assert phase[0, 2] == "startup"
    assert phase.shape == (3, 5)


def test_feature_model_forward_gradient_and_future_validation():
    model = FeatureFusionPatchTST(lookback=16, horizon=5, n_channels=5,
                                  n_future_features=3, d_model=8, n_heads=2,
                                  n_layers=1, d_ff=16, dropout=0.)
    X = torch.randn(3, 16, 5)
    F = torch.randn(3, 5, 3)
    result = model(X, F)
    assert result.shape == (3, 5)
    result.square().mean().backward()
    assert model.patch_embedding.weight.grad is not None
    with pytest.raises(ValueError, match="future-known"):
        model(X)
    with pytest.raises(ValueError, match="Expected history"):
        model(torch.randn(3, 16, 1), F)
    plain = FeatureFusionPatchTST(lookback=16, horizon=5, n_channels=1,
                                  n_future_features=0, d_model=8, n_heads=2,
                                  n_layers=1, d_ff=16)
    assert plain(torch.randn(3, 16, 1)).shape == (3, 5)


def test_gated_moving_average_shutdown_and_train_fallback():
    X = np.zeros((2, 16, 1), dtype=np.float32)
    X[0, -4:, 0] = 5
    future = np.zeros((2, 5, 3), dtype=np.float32)
    future[0, :, 0] = [1, 1, 0, 0, 0]
    future[1, :, 0] = [0, 1, 1, 0, 0]
    scaler = {"feature_mean": [0.], "feature_std": [1.],
              "target_mean": 0., "target_std": 1.}
    pred = schedule_gated_average(X, future, scaler, target_channel=0, active_fallback=7., average_bins=4)
    np.testing.assert_allclose(pred, [[5, 5, 0, 0, 0], [0, 7, 7, 0, 0]])


def test_per_run_skill_has_correct_sign():
    table = pd.DataFrame({"run_id": ["r1", "r1", "r2", "r2"],
                          "model": ["moving_average", "other", "moving_average", "other"],
                          "mae": [2.0, 1.0, 4.0, 5.0]})
    score = per_run_skill(table)
    assert score.loc[score["run_id"].eq("r1") & score["model"].eq("other"), "skill_vs_average"].item() == 0.5
    assert score.loc[score["run_id"].eq("r2") & score["model"].eq("other"), "skill_vs_average"].item() == -0.25


def test_feature_training_two_epochs_smoke():
    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    X = rng.normal(size=(16, 16, 5)).astype("float32")
    F = rng.normal(size=(16, 5, 3)).astype("float32")
    y = rng.normal(size=(16, 5)).astype("float32")
    model = FeatureFusionPatchTST(lookback=16, horizon=5, n_channels=5,
                                  n_future_features=3, d_model=8, n_heads=2,
                                  n_layers=1, d_ff=16, dropout=0.)
    hist, best = fit_feature_model(model, X[:10], F[:10], y[:10], X[10:], F[10:], y[10:],
                                  device=torch.device("cpu"), max_epochs=2, patience=2,
                                  batch_size=5)
    assert len(hist) == 2
    assert 1 <= best <= 2
    result = predict_feature_model(model, X[10:], F[10:], device=torch.device("cpu"))
    assert result.shape == (6, 5) and np.isfinite(result).all()
