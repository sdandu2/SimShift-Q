"""Tests of v2 split design and observability using artificial fixtures only."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simshift_q.data.expansion import (
    annotate_observed_trace, audit_expanded_specs, boundary_coverage,
    build_expanded_specs, confirm_manifest, expanded_manifest_row, save_feature_trace,
)
from simshift_q.data.preprocessing import prepare_window_dataset, save_window_dataset
from test_dataset_v1 import make_valid_trace

BASE = {
    "experiment_name": "pilot", "random_seed": 31,
    "simulation": {
        "classical_delay_ms": 0.1, "request_start_ms": 90,
        "request_end_ms": 190, "request_memory_size": 4,
        "quantum_link_length_km": 1., "coherence_time_s": 10.,
    },
}
CFG = {
    "experiment_prefix": "unit_v2", "reference_delay_ms": 0.1,
    "shifted_delays_ms": [0.3, 0.5],
    "splits": {
        "train": {"first_seed": 1000, "n_runs": 2},
        "validation": {"first_seed": 2000, "n_runs": 1},
        "test": {"first_seed": 3000, "n_runs": 2},
    },
    "scenario_design": {
        "design_seed": 31, "request_start_ms": [70, 90],
        "request_end_ms": [190, 230], "min_request_duration_ms": 70,
        "request_memory_size": [3, 4], "quantum_link_length_km": [1., 2.],
    },
}


def test_paired_design_only_changes_signaling_delay():
    a = build_expanded_specs(BASE, CFG)
    b = build_expanded_specs(BASE, CFG)
    assert a == b
    assert len(a) == 9
    assert len({x["run_id"] for x in a}) == 9
    assert {x["seed"] for x in a if x["split"] == "shift_test"} == {3000, 3001}
    assert len({x["run_id"] for x in a if x["split"] == "train"}) == 2
    assert BASE["simulation"]["request_start_ms"] == 90
    for seed in (3000, 3001):
        pair = [s for s in a if s["seed"] == seed]
        assert {s["classical_delay_ms"] for s in pair} == {0.1, 0.3, 0.5}
        settings = [dict(s["config"]["simulation"], classical_delay_ms=None) for s in pair]
        assert settings[0] == settings[1] == settings[2]


def test_overlap_and_invalid_delay_rejected():
    c = deepcopy(CFG)
    c["splits"]["validation"]["first_seed"] = 1001
    with pytest.raises(ValueError, match="overlap"):
        build_expanded_specs(BASE, c)
    c = deepcopy(CFG)
    c["shifted_delays_ms"] = [0.1]
    with pytest.raises(ValueError, match="distinct"):
        build_expanded_specs(BASE, c)


def test_audit_rejects_pair_changes():
    specs = build_expanded_specs(BASE, CFG)
    bad = deepcopy(specs)
    changed = next(x for x in bad if x["split"] == "shift_test")
    changed["request_end_ms"] += 5
    with pytest.raises(AssertionError, match="Paired scenario"):
        audit_expanded_specs(bad, 0.1)


def test_schedule_covariates_are_past_or_known():
    spec = build_expanded_specs(BASE, CFG)[0]
    trace = make_valid_trace(spec["run_id"], 50, 0, spec["seed"])
    # Convert fixture timestamps into 5 ms units; do not alter fixture deliveries.
    trace["time_bin_start_ps"] = np.arange(50) * int(5e9)
    trace["time_bin_end_ps"] = np.arange(1, 51) * int(5e9)
    trace["observed_at_ps"] = trace["time_bin_end_ps"] - 1
    enriched = annotate_observed_trace(trace, spec)
    assert len(enriched) == 50
    assert enriched["scheduled_request_active"].isin([0, 1]).all()
    assert (enriched["ms_until_request_end"] >= 0).all()
    assert "new_delivered_pairs" in enriched
    np.testing.assert_allclose(enriched["recent_deliveries_mean_3"].iloc[:3], [0, 0.5, 1.])
    # Changing future outcomes does not modify current trailing features.
    other = trace.copy()
    other.loc[3:, "new_delivered_pairs"] += 100
    other["cumulative_delivered_pairs"] = other["new_delivered_pairs"].cumsum()
    again = annotate_observed_trace(other, spec)
    assert enriched.loc[2, "recent_deliveries_mean_3"] == again.loc[2, "recent_deliveries_mean_3"]
    for field in ("scheduled_request_active", "ms_until_request_start", "ms_until_request_end"):
        np.testing.assert_array_equal(enriched[field], again[field])


def test_existing_derived_files_refuse_modified_data(tmp_path):
    spec = build_expanded_specs(BASE, CFG)[0]
    trace = make_valid_trace(spec["run_id"], 50, 1, spec["seed"])
    derived = annotate_observed_trace(trace, spec)
    path = save_feature_trace(derived, spec, tmp_path)
    assert path.exists()
    save_feature_trace(derived, spec, tmp_path)
    changed = derived.copy()
    changed["new_delivered_pairs"] += 1
    with pytest.raises(AssertionError):
        save_feature_trace(changed, spec, tmp_path)


def test_v2_windows_and_scheduled_boundaries(tmp_path):
    specs = build_expanded_specs(BASE, CFG)
    rows = []
    raw = tmp_path / "data" / "processed" / "dataset_v2" / "feature_traces"
    for spec in specs:
        offset = 100 if spec["split"] != "train" else 0
        trace = make_valid_trace(spec["run_id"], 50, offset, spec["seed"])
        trace["time_bin_start_ps"] = np.arange(50) * int(5e9)
        trace["time_bin_end_ps"] = np.arange(1, 51) * int(5e9)
        trace["observed_at_ps"] = trace["time_bin_end_ps"] - 1
        source = annotate_observed_trace(trace, spec)
        path = save_feature_trace(source, spec, raw)
        row = expanded_manifest_row(spec, {"time_bin_count": 50, "total_delivered_pairs": int(trace["new_delivered_pairs"].sum()), "simulator_version": "fixture"})
        row["raw_csv"] = str(path.relative_to(tmp_path)).replace("\\", "/")
        rows.append(row)
    manifest = pd.DataFrame(rows)
    path = tmp_path / "run_manifest.csv"
    assert confirm_manifest(manifest, path) is False
    assert confirm_manifest(manifest, path) is True
    features = ["new_delivered_pairs", "ms_until_request_end", "recent_deliveries_mean_3"]
    arrays, indexes, scaler = prepare_window_dataset(manifest, tmp_path, input_columns=features,
        target_column="new_delivered_pairs", lookback=16, horizon=5)
    assert len(arrays["train"]["X"]) == 60
    assert arrays["train"]["X"].shape[-1] == 3
    assert indexes["shift_test"]["run_id"].nunique() == 4
    assert scaler["fit_split"] == "train"
    assert float(scaler["target_mean"]) < 100
    cov = boundary_coverage(indexes, manifest, time_bin_ms=5)
    assert set(cov["boundary"]) == {"startup", "shutdown"}
    assert (cov["windows"] >= 0).all()
    assert cov[(cov["split"] == "train") & (cov["boundary"] == "startup")]["windows"].iloc[0] > 0
    dest = tmp_path / "saved_windows"
    assert save_window_dataset(arrays, indexes, scaler, dest) is False
    assert save_window_dataset(arrays, indexes, scaler, dest) is True
