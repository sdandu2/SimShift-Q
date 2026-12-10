"""Reuse validated SeQUeNCe traces, or generate each experiment once."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .sequence_runner import run_three_node_pilot
from .trace_export import validate_trace


def run_or_load(spec: dict, project_root: Path) -> tuple[pd.DataFrame, dict, bool]:
    """Return (trace, metadata, reused) without overwriting raw experiment evidence."""
    project_root = Path(project_root)
    raw = project_root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    csv_path = raw / (spec["run_id"] + ".csv")
    json_path = raw / (spec["run_id"] + ".json")
    if csv_path.exists() != json_path.exists():
        raise RuntimeError(f"Incomplete cached run: {spec['run_id']}; inspect the raw files")

    if csv_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if meta.get("config") != spec["config"] or meta.get("run_id") != spec["run_id"]:
            raise RuntimeError(f"Cached metadata does not match requested configuration: {spec['run_id']}")
        trace = pd.read_csv(csv_path)
        validate_trace(trace, expected_bins=meta["time_bin_count"])
        if int(trace["new_delivered_pairs"].sum()) != meta["total_delivered_pairs"]:
            raise AssertionError("Saved trace and metadata disagree on total deliveries")
        return trace, meta, True

    trace, meta = run_three_node_pilot(spec["config"])
    if meta["run_id"] != spec["run_id"]:
        raise AssertionError("Runner-generated ID differs from planned ID")
    validate_trace(trace, expected_bins=meta["time_bin_count"])
    if int(trace["new_delivered_pairs"].sum()) != meta["total_delivered_pairs"]:
        raise AssertionError("Simulated delivery totals disagree")
    # x mode prevents replacing existing evidence. Re-running recovers completed runs.
    with csv_path.open("x", encoding="utf-8", newline="") as file:
        trace.to_csv(file, index=False)
    with json_path.open("x", encoding="utf-8") as file:
        json.dump(meta, file, indent=2)
    return trace, meta, False


def manifest_row(spec: dict, meta: dict) -> dict:
    """Create a compact manifest row, retaining the full config in raw metadata JSON."""
    name = spec["run_id"]
    return {
        "run_id": name,
        "split": spec["split"],
        "regime": spec["regime"],
        "seed": spec["seed"],
        "classical_delay_ms": spec["classical_delay_ms"],
        "n_bins": meta["time_bin_count"],
        "total_delivered_pairs": meta["total_delivered_pairs"],
        "simulator_version": meta["simulator_version"],
        "raw_csv": f"data/raw/{name}.csv",
        "raw_metadata_json": f"data/raw/{name}.json",
    }
