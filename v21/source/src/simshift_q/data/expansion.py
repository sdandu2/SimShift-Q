"""Reproducible scenario design and schedule features for dataset_v2.

The SeQUeNCe runner remains the source of all measured outcomes. Features in this
module either summarize observed history or use a schedule known at forecast time.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from simshift_q.simulation.trace_export import validate_trace


EXTRA_FIELDS = (
    "request_start_ms", "request_end_ms", "request_memory_size",
    "quantum_link_length_km", "coherence_time_s", "scenario_id",
)


def _positive_int(value, name: str) -> int:
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _delay_token(delay_ms: float) -> str:
    micros = int(round(delay_ms * 1000))
    if delay_ms <= 0 or abs(micros / 1000 - delay_ms) > 1e-9:
        raise ValueError("Signaling delays must be positive, integral microseconds")
    return f"cc{micros:04d}us"


def build_expanded_specs(base_config: dict, cfg: dict) -> list[dict]:
    """Plan independent run-level groups and paired, delay-only held-out shifts."""
    design = cfg["scenario_design"]
    ref_delay = float(cfg["reference_delay_ms"])
    shift_delays = [float(x) for x in cfg["shifted_delays_ms"]]
    if not shift_delays or any(x == ref_delay for x in shift_delays):
        raise ValueError("At least one shifted delay distinct from reference is needed")
    if len({_delay_token(x) for x in shift_delays}) != len(shift_delays):
        raise ValueError("Shifted delays must be unique")

    starts = tuple(int(v) for v in design["request_start_ms"])
    ends = tuple(int(v) for v in design["request_end_ms"])
    sizes = tuple(int(v) for v in design["request_memory_size"])
    links = tuple(float(v) for v in design["quantum_link_length_km"])
    min_duration = int(design["min_request_duration_ms"])
    valid_times = [(s, e) for s in starts for e in ends if e - s >= min_duration]
    if not valid_times or not sizes or not links:
        raise ValueError("Scenario design needs valid request windows, memory sizes, and links")

    seeds_by_split = {}
    for split in ("train", "validation", "test"):
        group = cfg["splits"][split]
        start_seed = int(group["first_seed"])
        n = _positive_int(group["n_runs"], f"{split}.n_runs")
        seeds_by_split[split] = list(range(start_seed, start_seed + n))

    if len(set().union(*(set(v) for v in seeds_by_split.values()))) != sum(len(v) for v in seeds_by_split.values()):
        raise ValueError("Train, validation, and test seed ranges overlap")

    prefix = str(cfg["experiment_prefix"])
    specs = []
    for split, seeds in seeds_by_split.items():
        for seed in seeds:
            # Scenario is independent of delay and remains identical for paired tests.
            rng = np.random.default_rng(int(design["design_seed"]) + seed)
            start, end = valid_times[int(rng.integers(len(valid_times)))]
            size = sizes[int(rng.integers(len(sizes)))]
            link = links[int(rng.integers(len(links)))]
            scenario_id = f"{split}_seed{seed}"
            delays = [ref_delay, *shift_delays] if split == "test" else [ref_delay]
            for delay in delays:
                regime = "reference" if delay == ref_delay else "shifted"
                assigned_split = "shift_test" if regime == "shifted" else split
                config = deepcopy(base_config)
                config["experiment_name"] = f"{prefix}_{split}_{_delay_token(delay)}"
                config["random_seed"] = seed
                sim = config["simulation"]
                sim.update({
                    "classical_delay_ms": delay,
                    "request_start_ms": start,
                    "request_end_ms": end,
                    "request_memory_size": size,
                    "quantum_link_length_km": link,
                })
                run_id = f"{config['experiment_name']}_seed{seed}"
                specs.append({
                    "run_id": run_id, "scenario_id": scenario_id, "seed": seed,
                    "split": assigned_split, "regime": regime,
                    "classical_delay_ms": delay,
                    "request_start_ms": start, "request_end_ms": end,
                    "request_memory_size": size,
                    "quantum_link_length_km": link,
                    "coherence_time_s": float(sim["coherence_time_s"]),
                    "config": config,
                })
    audit_expanded_specs(specs, ref_delay)
    return specs


def audit_expanded_specs(specs: list[dict], reference_delay_ms: float) -> None:
    """Verify split isolation and matched scenario parameters for shift tests."""
    if not specs:
        raise AssertionError("No scenarios")
    frame = pd.DataFrame([{k: v for k, v in s.items() if k != "config"} for s in specs])
    if frame["run_id"].duplicated().any():
        raise AssertionError("Duplicate run IDs")
    if set(frame["split"]) != {"train", "validation", "test", "shift_test"}:
        raise AssertionError("Missing split")
    for split in ("train", "validation", "test"):
        if (frame.loc[frame["split"] == split, "classical_delay_ms"] != reference_delay_ms).any():
            raise AssertionError("Reference split contains shifted delay")
    groups = {k: set(frame.loc[frame["split"] == k, "seed"]) for k in ("train", "validation", "test", "shift_test")}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"),
                 ("train", "shift_test"), ("validation", "shift_test")):
        if groups[a] & groups[b]:
            raise AssertionError(f"Seed leakage between {a} and {b}")
    if groups["test"] != groups["shift_test"]:
        raise AssertionError("Shift-test seeds must be paired to reference test")
    for seed, group in frame.loc[frame["split"].isin(["test", "shift_test"])].groupby("seed"):
        for field in ("scenario_id", "request_start_ms", "request_end_ms",
                      "request_memory_size", "quantum_link_length_km", "coherence_time_s"):
            if group[field].nunique() != 1:
                raise AssertionError(f"Paired scenario differs in {field} (seed {seed})")
        if group["classical_delay_ms"].duplicated().any():
            raise AssertionError(f"Repeated delay for test seed {seed}")


def expanded_manifest_row(spec: dict, metadata: dict) -> dict:
    """Include run provenance, scenario settings, and source raw paths."""
    result = {
        k: spec[k] for k in (
            "run_id", "scenario_id", "split", "regime", "seed", "classical_delay_ms",
            "request_start_ms", "request_end_ms", "request_memory_size",
            "quantum_link_length_km", "coherence_time_s"
        )
    }
    result.update({
        "n_bins": int(metadata["time_bin_count"]),
        "total_delivered_pairs": int(metadata["total_delivered_pairs"]),
        "simulator_version": metadata["simulator_version"],
        "source_raw_csv": f"data/raw/{spec['run_id']}.csv",
        "raw_metadata_json": f"data/raw/{spec['run_id']}.json",
    })
    return result


def annotate_observed_trace(trace: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Add schedule-known covariates and trailing historical mean, never future outcomes."""
    validate_trace(trace, len(trace))
    sim = spec["config"]["simulation"]
    output = trace.copy()
    t_ms = output["observed_at_ps"].to_numpy(dtype=np.float64) / 1e9
    start = float(sim["request_start_ms"])
    end = float(sim["request_end_ms"])
    output["scheduled_request_active"] = ((t_ms >= start) & (t_ms < end)).astype(np.float32)
    output["ms_until_request_start"] = np.maximum(start - t_ms, 0).astype(np.float32)
    output["ms_until_request_end"] = np.maximum(end - t_ms, 0).astype(np.float32)
    output["request_memory_size_known"] = float(sim["request_memory_size"])
    output["quantum_link_length_km_known"] = float(sim["quantum_link_length_km"])
    output["recent_deliveries_mean_3"] = (
        output["new_delivered_pairs"].rolling(3, min_periods=1).mean().astype(np.float32)
    )
    # This is intentionally NOT an event-level queue, attempt, or heralding log.
    validate_trace(output, len(output))
    return output


def save_feature_trace(trace: pd.DataFrame, spec: dict, directory: Path) -> Path:
    """Write one derived trace safely; refuse to replace disagreeing content."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / f"{spec['run_id']}.csv"
    if filename.exists():
        previous = pd.read_csv(filename)
        pd.testing.assert_frame_equal(previous, trace, check_dtype=False, check_exact=False, atol=1e-5, rtol=1e-6)
    else:
        trace.to_csv(filename, index=False, float_format="%.10g")
    return filename


def confirm_manifest(manifest: pd.DataFrame, path: Path) -> bool:
    """Save exactly once, or require equality with prior run assignments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = pd.read_csv(path)
        pd.testing.assert_frame_equal(previous, manifest, check_dtype=False)
        return True
    manifest.to_csv(path, index=False)
    return False


def boundary_coverage(indexes: dict, manifest: pd.DataFrame, *, time_bin_ms: int) -> pd.DataFrame:
    """Count forecast windows whose future time span contains scheduled boundaries."""
    if time_bin_ms <= 0:
        raise ValueError("time_bin_ms must be positive")
    metadata = manifest[["run_id", "request_start_ms", "request_end_ms"]]
    rows = []
    for split, index in indexes.items():
        m = index.merge(metadata, on="run_id", validate="many_to_one")
        first_boundary = (m["first_target_bin"] - 1) * time_bin_ms
        last_boundary = m["last_target_bin"] * time_bin_ms
        for name, field in (("startup", "request_start_ms"), ("shutdown", "request_end_ms")):
            contains = (first_boundary <= m[field]) & (m[field] <= last_boundary)
            rows.append({"split": split, "boundary": name, "windows": int(contains.sum()),
                         "runs_with_coverage": int(m.loc[contains, "run_id"].nunique())})
    return pd.DataFrame(rows)
