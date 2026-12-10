"""Time-bin observation and validation helpers for the three-node SeQUeNCe pilot.

Snapshots are scheduled inside SeQUeNCe's discrete-event timeline, so these are
observations of the simulator state at known times, not inferred event histories.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd


VALID_MEMORY_STATES = {"RAW", "OCCUPIED", "ENTANGLED", "PURIFIED"}


class TraceProbe:
    """Capture in-run memory snapshots and RequestApp delivery-counter changes."""

    def __init__(self, timeline, routers, request_app, run_id: str, seed: int):
        self.timeline = timeline
        self.routers = routers
        self.request_app = request_app
        self.run_id = run_id
        self.seed = int(seed)
        self.rows = []
        self._last_deliveries = 0

    def capture(self, bin_index: int, end_ps: int) -> None:
        """Called by a scheduled Process just before the bin's right boundary."""
        row = {
            "run_id": self.run_id,
            "seed": self.seed,
            "bin_index": int(bin_index),
            "time_bin_start_ps": int((bin_index - 1) * (end_ps // bin_index)),
            "time_bin_end_ps": int(end_ps),
            "observed_at_ps": int(self.timeline.now()),
        }
        for name, node in self.routers.items():
            states = Counter(info.state for info in node.resource_manager.memory_manager)
            unknown = set(states) - VALID_MEMORY_STATES
            if unknown:
                raise ValueError(f"Unrecognized memory states on {name}: {unknown}")
            total = sum(states.values())
            if total == 0:
                raise ValueError(f"No memories available on router {name}")
            for state in ("RAW", "OCCUPIED", "ENTANGLED", "PURIFIED"):
                row[f"{name}_{state.lower()}_memories"] = states[state]
            row[f"{name}_total_memories"] = total
            row[f"{name}_nonraw_fraction"] = (total - states["RAW"]) / total

        deliveries = int(self.request_app.memory_counter)
        delta = deliveries - self._last_deliveries
        if delta < 0:
            raise AssertionError("RequestApp delivery counter decreased unexpectedly")
        row["cumulative_delivered_pairs"] = deliveries
        row["new_delivered_pairs"] = delta
        row["request_approved_so_far"] = bool(self.request_app.reservation_result)
        self._last_deliveries = deliveries
        self.rows.append(row)


def validate_trace(df: pd.DataFrame, expected_bins: int) -> None:
    """Validate provenance and basic physical/count constraints."""
    if len(df) != expected_bins:
        raise AssertionError(f"Expected {expected_bins} bins, got {len(df)}")
    if df.empty or df.isna().any().any():
        raise AssertionError("Trace is empty or contains missing values")
    if df["bin_index"].tolist() != list(range(1, expected_bins + 1)):
        raise AssertionError("Unexpected or unordered time bins")
    if not df["time_bin_end_ps"].is_monotonic_increasing:
        raise AssertionError("Time bins must increase monotonically")
    if not (df["observed_at_ps"] < df["time_bin_end_ps"]).all():
        raise AssertionError("Every snapshot must precede its right bin boundary")
    if not (df["observed_at_ps"] >= df["time_bin_start_ps"]).all():
        raise AssertionError("Snapshot must belong to its indicated bin")
    for col in df.columns:
        if col.endswith("_nonraw_fraction") and not df[col].between(0, 1).all():
            raise AssertionError(f"Invalid memory occupancy fraction in {col}")
        if col.endswith("_memories") and (df[col] < 0).any():
            raise AssertionError(f"Negative memory count in {col}")
    if (df["new_delivered_pairs"] < 0).any():
        raise AssertionError("Negative delivery counts")
    if (df["cumulative_delivered_pairs"].diff().fillna(df["cumulative_delivered_pairs"]) != df["new_delivered_pairs"]).any():
        raise AssertionError("Delivery deltas do not match the cumulative counter")
    for name in ("r1", "r2", "r3"):
        counts = df[[f"{name}_{s}_memories" for s in ("raw", "occupied", "entangled", "purified")]].sum(axis=1)
        if not (counts == df[f"{name}_total_memories"]).all():
            raise AssertionError(f"Memory state totals are inconsistent for {name}")
