"""Verify archived V11 summaries and checkpoint provenance without retraining.

Runs with only the Python standard library; does NOT constitute simulator replay.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = "final_robustness_v11_20261030T164210Z"
SCORES = ROOT / "results" / "metrics" / EXP / "run_scores.csv"
META = ROOT / "results" / "logs" / EXP / "experiment_metadata.json"
BASE = ROOT / "results" / "checkpoints"
FILES = {
    "coherence_aware.pt": BASE / "coherence_aware_v9_seed31_20261030T161143Z" / "coherence_aware.pt",
    "conditional_patchtst.pt": BASE / "regime_v10_20261030T162651Z" / "conditional_patchtst.pt",
    "configuration_only_classifier.joblib": BASE / "regime_v10_20261030T162651Z" / "configuration_only_classifier.joblib",
}
SCALER = ROOT / "data" / "processed" / "dataset_v9_coherence_aware" / "scaler.json"
EXPECTED = {
    "two_stage_patch_configuration_only": 0.935644,
    "coherence_aware_v9": 0.955593,
    "schedule_gated_average": 1.754807,
    "always_zero": 3.423800,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    data = json.loads(META.read_text(encoding="utf-8"))
    for name, path in FILES.items():
        assert digest(path) == data["source_artifact_sha256"][name], f"Hash mismatch: {name}"
    assert digest(SCALER) == data["scaler_sha256"], "Hash mismatch: V9 scaler"
    with SCORES.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1200, f"Expected 1,200 model-run scores, found {len(rows)}"
    seeds = {int(r["seed"]) for r in rows}
    runs = {r["run_id"] for r in rows}
    conditions = {(float(r["classical_delay_ms"]), float(r["coherence_time_s"])) for r in rows}
    assert len(seeds) == 20 and len(runs) == 300 and len(conditions) == 15
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    assert set(by_model) == set(EXPECTED)
    print("V11 archived score verification (not a fresh simulation)")
    print(f"  {len(seeds)} scenario seeds; {len(runs)} runs; {len(conditions)} conditions")
    for model, records in sorted(by_model.items()):
        assert len(records) == 300 and len({r["run_id"] for r in records}) == 300
        mae = sum(float(r["mae"]) for r in records) / len(records)
        assert abs(mae - EXPECTED[model]) < 1e-5, f"Unexpected MAE for {model}: {mae}"
        print(f"  {model:37s} MAE={mae:.6f}")
    reg = {r["regime"] for r in by_model["coherence_aware_v9"]}
    assert reg == {"functioning", "zero_throughput"}
    zero = sum(r["regime"] == "zero_throughput" for r in by_model["coherence_aware_v9"])
    assert zero == 60, f"Expected 60 zero-throughput runs, got {zero}"
    print("  60 zero-throughput runs; 240 functioning runs")
    print("  Three model artifacts and V9 scaler hashes: MATCH")


if __name__ == "__main__":
    main()
