"""Deterministic run-level experiment specifications and split audits."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd


def build_experiment_specs(base_config: dict, dataset_config: dict) -> list[dict]:
    """Assign splits before simulation; reserve shifted settings for the test group."""
    ref = dataset_config["in_distribution"]
    shift = dataset_config["shifted_test"]
    prefix = str(dataset_config["experiment_prefix"])
    ref_delay = float(ref["classical_delay_ms"])
    if ref_delay <= 0:
        raise ValueError("classical_delay_ms must be positive")
    specs = []
    seen = set()

    def add(seed: int, delay: float, split: str, regime: str):
        if seed < 0 or delay <= 0:
            raise ValueError("Invalid seed or classical delay")
        delay_us = int(round(delay * 1000))
        if not abs(delay_us / 1000 - delay) < 1e-9:
            raise ValueError("Use classical delays that resolve to integral microseconds")
        config = deepcopy(base_config)
        config["random_seed"] = seed
        config["experiment_name"] = f"{prefix}_{regime}_cc{delay_us:04d}us"
        config["simulation"]["classical_delay_ms"] = delay
        run_id = f"{config['experiment_name']}_seed{seed}"
        if run_id in seen:
            raise ValueError(f"Duplicate run_id: {run_id}")
        seen.add(run_id)
        specs.append({
            "run_id": run_id,
            "seed": seed,
            "split": split,
            "regime": regime,
            "classical_delay_ms": delay,
            "config": config,
        })

    for label, key in (("train", "train_seeds"), ("validation", "validation_seeds"), ("test", "test_seeds")):
        for seed in ref[key]:
            add(int(seed), ref_delay, label, "reference")

    held_out_test = {int(s) for s in ref["test_seeds"]}
    shifted_seeds = {int(s) for s in shift["seeds"]}
    if not shifted_seeds or shifted_seeds != held_out_test:
        raise ValueError("shifted_test.seeds must equal the held-out reference test seeds")
    for delay in shift["classical_delays_ms"]:
        delay = float(delay)
        if abs(delay - ref_delay) < 1e-12:
            raise ValueError("Shifted delay must differ from reference delay")
        for seed in sorted(shifted_seeds):
            add(seed, delay, "shift_test", "shifted")

    audit_split_specs(specs)
    return specs


def audit_split_specs(specs: list[dict]) -> None:
    """Reject seed leakage between train/validation/test, including shift tests."""
    df = pd.DataFrame([{k: spec[k] for k in ("run_id", "seed", "split", "regime", "classical_delay_ms")}
                       for spec in specs])
    if df.empty or df["run_id"].duplicated().any():
        raise AssertionError("Experiment IDs must be nonempty and unique")
    expected = {"train", "validation", "test", "shift_test"}
    if set(df["split"]) != expected:
        raise AssertionError(f"Expected all four groups: {expected}")
    if (df.loc[df["split"] == "shift_test", "regime"] != "shifted").any():
        raise AssertionError("Only shifted configurations belong in shift_test")
    if (df.loc[df["split"] != "shift_test", "regime"] != "reference").any():
        raise AssertionError("Train, validation and reference test must use reference regime")
    seen_seeds = {label: set(df.loc[df["split"] == label, "seed"]) for label in expected}
    for a, b in (("train", "validation"), ("train", "test"),
                 ("train", "shift_test"), ("validation", "test"),
                 ("validation", "shift_test")):
        if seen_seeds[a] & seen_seeds[b]:
            raise AssertionError(f"Seed overlap between {a} and {b}")
    if seen_seeds["shift_test"] != seen_seeds["test"]:
        raise AssertionError("Shift test must use the reference test seeds for paired comparisons")
