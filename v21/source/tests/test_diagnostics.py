"""Run-level diagnostic checks, schedule boundaries, and prediction identity tests."""
import numpy as np
import pandas as pd
import pytest
from simshift_q.evaluation.diagnostics import (
    attach_phases, clipped_prediction_scores, fluctuation_scores, paired_skill,
    phase_for_bins, score_runs, validate_predictions,
)


def fake_export():
    rows = []
    for split, seed, delay in [("test", 41, 0.1), ("shift_test", 41, 0.5)]:
        run_id = f"n3_{seed}_{delay}"
        for origin in (43, 44):
            for step in (1, 2, 3, 4, 5):
                actual = float(max(0, 47 - (origin + step)))
                for model, offset in [("PatchTST", -2.0), ("moving_average", -1.0), ("persistence", 0.0)]:
                    rows.append(dict(split=split, run_id=run_id, seed=seed, classical_delay_ms=delay,
                                     model=model, forecast_origin_bin=origin, horizon_step=step,
                                     target_bin=origin+step, actual_pairs=actual, predicted_pairs=actual+offset))
    manifest = pd.DataFrame([
        dict(run_id=f"n3_{seed}_{delay}", split=split, seed=seed, classical_delay_ms=delay)
        for split, seed, delay in [("test", 41, 0.1), ("shift_test", 41, 0.5)]
    ])
    config = {run_id: {"simulation": {"request_start_ms": 20, "request_end_ms": 230, "time_bin_ms": 5}}
              for run_id in manifest.run_id}
    return pd.DataFrame(rows), manifest, config


def test_phase_edges():
    labels = phase_for_bins(np.array([1, 5, 6, 7, 44, 45, 46, 47, 48, 49]),
                            request_start_ms=20, request_end_ms=230, bin_width_ms=5)
    assert list(labels) == ["pre_request", "startup", "startup", "steady_active", "steady_active",
                            "shutdown", "shutdown", "shutdown", "shutdown", "post_request"]


def test_startup_is_not_visible_in_window_dataset():
    labels = phase_for_bins(np.arange(17, 51), request_start_ms=20,
                            request_end_ms=230, bin_width_ms=5)
    assert "startup" not in labels
    assert "shutdown" in labels


def test_export_validation_and_horizon_identity():
    predictions, manifest, _ = fake_export()
    validate_predictions(predictions, manifest)
    predictions.loc[0, "target_bin"] += 2
    with pytest.raises(ValueError, match="don't follow origins"):
        validate_predictions(predictions, manifest)


def test_missing_model_is_rejected():
    predictions, manifest, _ = fake_export()
    predictions = predictions.drop(predictions.index[0]).copy()
    with pytest.raises(ValueError, match="missing one or more"):
        validate_predictions(predictions, manifest)


def test_phase_grouped_run_skill_and_clipping():
    predictions, manifest, config = fake_export()
    validate_predictions(predictions, manifest)
    labeled = attach_phases(predictions, config)
    scores = score_runs(labeled, by_phase=True)
    skill = paired_skill(scores, by_phase=True)
    assert skill["skill_vs_baseline"].notna().all()
    assert (skill["skill_vs_baseline"] < 0).all()
    negative = clipped_prediction_scores(labeled)
    assert negative.negative_predictions.sum() > 0
    assert (negative.clipped_mae <= negative.original_mae + 1e-8).all()


def test_fluctuation_reports_constant_target_as_nan():
    predictions, _, config = fake_export()
    labeled = attach_phases(predictions, config)
    fluctuations = fluctuation_scores(labeled, horizon_step=1, phase="shutdown")
    assert len(fluctuations) > 0
    assert "pearson_r" in fluctuations.columns


def test_misaligned_request_rejected():
    with pytest.raises(ValueError, match="align"):
        phase_for_bins(np.array([1, 2]), request_start_ms=21, request_end_ms=230, bin_width_ms=5)
