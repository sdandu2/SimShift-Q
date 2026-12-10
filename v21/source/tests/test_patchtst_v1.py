"""Lightweight unit checks with synthetic arrays, not simulator measurements."""

import numpy as np
import pandas as pd
import pytest
import torch

from simshift_q.models.patchtst import PatchTSTForecaster
from simshift_q.models.baselines import history_baseline
from simshift_q.models.training import fit_forecaster, predict_forecaster, seed_everything
from simshift_q.evaluation.metrics import aggregate_metrics, per_horizon_metrics, run_level_metrics


def test_patchtst_output_shape_and_gradient():
    seed_everything(31)
    model = PatchTSTForecaster(lookback=16, horizon=5, d_model=16,
                               n_heads=4, n_layers=1, d_ff=32, dropout=0.0)
    x = torch.randn(3, 16, 1)
    y = model(x)
    assert y.shape == (3, 5)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert model.patch_embedding.weight.grad is not None
    with pytest.raises(ValueError, match="Expected"):
        model(torch.randn(3, 16, 4))


def test_baselines_respect_feature_and_target_scalers():
    scaler = {"feature_mean": [10.0, 0.75], "feature_std": [2.0, 1.0],
              "target_mean": 7.0, "target_std": 3.0}
    x = np.zeros((2, 4, 2), dtype=np.float32)
    x[0, :, 0] = [-2, -1, 1, 3]  # physical [6, 8, 12, 16]
    x[1, :, 0] = [0, 0, 0, 0]   # physical [10,10,10,10]
    pers = history_baseline(x, horizon=5, delivery_channel=0,
                            scaler=scaler, method="persistence")
    ma = history_baseline(x, horizon=5, delivery_channel=0,
                          scaler=scaler, method="moving_average", average_bins=4)
    np.testing.assert_allclose(pers[0], (16.0 - 7) / 3)
    np.testing.assert_allclose(ma[0], ((6 + 8 + 12 + 16) / 4 - 7) / 3)
    assert pers.shape == (2, 5)


def test_metrics_use_all_steps_and_keep_run_ids():
    actual = np.array([[1, 2], [3, 4], [8, 9]], dtype=float)
    predicted = np.array([[2, 2], [2, 4], [8, 10]], dtype=float)
    result = aggregate_metrics(actual, predicted)
    assert result["mae"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(np.sqrt(3 / 6))
    h = per_horizon_metrics(actual, predicted)
    assert len(h) == 2
    idx = pd.DataFrame({"run_id": ["a", "a", "b"],
                        "split": ["test"] * 3, "seed": [1, 1, 2],
                        "classical_delay_ms": [0.1, 0.1, 0.3]})
    r = run_level_metrics(actual, predicted, idx)
    assert r["run_id"].tolist() == ["a", "b"]
    assert r["windows"].tolist() == [2, 1]


def test_training_loop_smoke():
    seed_everything(31)
    rng = np.random.default_rng(31)
    x = rng.standard_normal((18, 16, 1)).astype(np.float32)
    y = np.repeat(x[:, -1, :], 5, axis=1).astype(np.float32)
    model = PatchTSTForecaster(lookback=16, horizon=5, d_model=8,
                               n_heads=2, n_layers=1, d_ff=16, dropout=0.0)
    history, best = fit_forecaster(model, x[:12], y[:12], x[12:], y[12:],
                                   device=torch.device("cpu"), max_epochs=2,
                                   batch_size=6, patience=2)
    assert 1 <= best <= len(history) <= 2
    forecast = predict_forecaster(model, x[12:], device=torch.device("cpu"))
    assert forecast.shape == (6, 5)
    assert np.isfinite(forecast).all()
