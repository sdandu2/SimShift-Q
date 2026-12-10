"""Repair missing known signaling-delay feature in completed V12 *derived* traces.

The V12 simulation generator inadvertently omitted `classical_delay_ms_known`
when saving its per-run feature CSVs. This repair only appends the known
configuration value from the frozen run manifest; it does not modify targets,
other observed fields, model/checkpoint bytes, the frozen source files, or the
planned evaluation. Safe to run again after interruption.

Run: python scripts/repair_v12_delay_feature.py
Then: python scripts/run_v12_ood.py audit
      python scripts/run_v12_ood.py evaluate
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import pandas as pd

from simshift_q.benchmarks.v12 import (
    TEST_DIR, BUNDLE_DIR, V9_SCALER, hash_file, historic_seeds,
    make_v12_specs, verify_bundle, verify_manifest,
)

FEATURE = "classical_delay_ms_known"
REPORT = "feature_repair_known_delay_provenance.json"


def inspect_csv(path: Path, *, run_id: str, n_bins: int,
                delay_ms: float, required_fields: set[str]):
    """Check provenance and return (needs_repair, fieldnames, rows).

    Read all records as strings so rewriting does not change numerical data.
    """
    if not math.isfinite(delay_ms) or delay_ms <= 0:
        raise ValueError(f"Invalid signaling delay for {run_id}: {delay_ms}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate feature columns in {path}")
        rows = list(reader)
    if not fields or len(rows) != n_bins:
        raise ValueError(f"Wrong trace shape for {run_id}: {len(rows)} bins")
    if not (required_fields - {FEATURE}).issubset(fields):
        raise ValueError(f"Unexpected missing features in {run_id}: "
                         f"{sorted((required_fields - {FEATURE}) - set(fields))}")
    if not {"run_id", "bin_index"}.issubset(fields):
        raise ValueError(f"Missing run provenance in {run_id}")
    for bin_no, row in enumerate(rows, start=1):
        if None in row or row.get("run_id") != run_id or row.get("bin_index") != str(bin_no):
            raise ValueError(f"Malformed or mismatched V12 trace: {run_id}, bin {bin_no}")
        if FEATURE in fields:
            try:
                found = float(row[FEATURE])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid existing delay for {run_id}") from exc
            if not math.isclose(found, delay_ms, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Refusing to overwrite conflicting delay: {run_id} ")
    return FEATURE not in fields, fields, rows


def append_delay_atomically(path: Path, fields: list[str], rows: list[dict[str,str]], delay_ms: float):
    """Preserve all existing CSV cell strings; append one known covariate."""
    if FEATURE in fields:
        raise ValueError("Feature already exists; refusing to replace")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=".v12-delay-",
                                         suffix=".tmp", delete=False) as stream:
            tmp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields + [FEATURE],
                                    extrasaction="raise")
            writer.writeheader()
            encoded = format(delay_ms, ".17g")
            for item in rows:
                item = dict(item)
                item[FEATURE] = encoded
                writer.writerow(item)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def repair_v12_features(root: Path) -> dict:
    root = root.resolve()
    lock = verify_bundle(root)  # refuses changed source code, config, checkpoints
    specs = make_v12_specs(root, prohibited_seeds=historic_seeds(root))
    manifest_path = root / TEST_DIR / "test_run_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"V12 manifest missing: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    verify_manifest(manifest, specs)
    scaler = json.loads((root / V9_SCALER).read_text(encoding="utf-8"))
    required = set(scaler["input_columns"])
    if FEATURE not in required:
        raise AssertionError("The frozen V9 scaler does not expect this feature")

    # Pass 1: validate every trace before modifying a single CSV.
    instructions = []
    for entry in manifest.itertuples(index=False):
        path = (root / str(entry.raw_csv)).resolve()
        expected = (root / TEST_DIR / "features").resolve()
        if path.parent != expected or not path.is_file():
            raise FileNotFoundError(f"Unrecognized or missing feature trace: {entry.raw_csv}")
        fix, fields, rows = inspect_csv(path, run_id=str(entry.run_id),
            n_bins=int(entry.n_bins), delay_ms=float(entry.classical_delay_ms),
            required_fields=required)
        instructions.append((entry, path, fix, fields, rows, hash_file(path)))

    if len(instructions) != 360:
        raise AssertionError(f"Expected 360 V12 traces, got {len(instructions)}")
    n_fixed = 0
    file_report = []
    # Pass 2: safely append known covariate; any interrupted run may be resumed.
    for entry, path, fix, fields, rows, original_hash in instructions:
        if fix:
            append_delay_atomically(path, fields, rows, float(entry.classical_delay_ms))
            n_fixed += 1
        after_hash = hash_file(path)
        # Prove all original string fields are retained unchanged after writing.
        _, new_fields, new_rows = inspect_csv(path, run_id=str(entry.run_id),
            n_bins=int(entry.n_bins), delay_ms=float(entry.classical_delay_ms),
            required_fields=required)
        if new_fields != fields + ([FEATURE] if fix else []):
            raise AssertionError(f"Unexpected output columns in {entry.run_id}")
        if fix:
            for old, new in zip(rows, new_rows):
                if any(old[c] != new[c] for c in fields):
                    raise AssertionError(f"Original trace value changed: {entry.run_id}")
        file_report.append({"run_id":str(entry.run_id),
            "modified":bool(fix),"before_sha256":original_hash,
            "after_sha256":after_hash})

    report = {
        "repair":"append_missing_classical_delay_ms_known_to_derived_V12_features",
        "reason":"V12 generator omitted known-delay feature required by frozen V9 scaler",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "freeze_sha256":hash_file(root/BUNDLE_DIR/"freeze.json"),
        "frozen_plan_sha256":lock["plan_sha256"],
        "test_manifest_sha256":hash_file(manifest_path),
        "source_models_unchanged":True,
        "raw_simulations_unchanged":True,
        "historical_targets_unchanged":True,
        "added_feature_from":"frozen test_run_manifest.csv classical_delay_ms",
        "n_traces":len(instructions),"n_modified":n_fixed,
        "files":file_report,
    }
    report_path = root / TEST_DIR / REPORT
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("freeze_sha256") != report["freeze_sha256"] or old.get("test_manifest_sha256") != report["test_manifest_sha256"]:
            raise AssertionError("Prior repair log references a different freeze/manifest")
        # Preserve initial before/after hashes so the audit records the original state.
        report["files"] = old["files"]
        report["n_modified"] = old["n_modified"]
        report["created_at_utc"] = old["created_at_utc"]
    else:
        with report_path.open("x",encoding="utf-8") as stream:
            json.dump(report,stream,indent=2)
    print(f"V12 known-delay repair: {len(instructions)} traces checked; "
          f"{n_fixed} traces repaired; all 12 V9 input columns now present.")
    print(f"Frozen source/model integrity verified. Provenance: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    repair_v12_features(args.root)


if __name__ == "__main__":
    main()
