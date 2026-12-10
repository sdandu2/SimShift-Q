"""Reproducible SeQUeNCe three-router pilot; explicit reference topology.

Based on the official SeQUeNCe three_node_eg_ep_es example, adapted with a
RequestApp and discrete-event probes. Does not generate artificial trace data.
"""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import platform
import random
from time import perf_counter

import numpy as np
import pandas as pd

from .trace_export import TraceProbe, validate_trace

PS_PER_MS = 10**9
METERS_PER_KM = 1000


def _check_config(config: dict) -> None:
    sim = config["simulation"]
    duration = sim["duration_ms"]
    width = sim["time_bin_ms"]
    if not (isinstance(duration, int) and isinstance(width, int) and duration > 0 and width > 0):
        raise ValueError("duration_ms and time_bin_ms must be positive integers")
    if duration % width:
        raise ValueError("duration_ms must be divisible by time_bin_ms")
    if not (0 < sim["request_start_ms"] < sim["request_end_ms"] < duration):
        raise ValueError("Request window must be within the simulation and ordered")
    if not (0 < sim["request_memory_size"] <= min(sim["memory_sizes"].values())):
        raise ValueError("Request memory size must fit at each router")
    for p in ("raw_fidelity", "request_fidelity"):
        if not 0 < sim[p] <= 1:
            raise ValueError(f"Invalid {p}")


def configure_memory_lifetime(memory_array, seconds: float, *, expiration_counter=None, router_name=None) -> None:
    """Set both SeQUeNCe lifetime fields consistently and optionally record expiry callbacks."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Memory coherence time must be a finite positive number of seconds')
    memory_array.update_memory_params('coherence_time', float(seconds))
    # Memory.__init__ derives this once; update_memory_params does not recompute it.
    memory_array.update_memory_params('decoherence_rate', 1.0 / float(seconds))
    for memory in memory_array.memories:
        if not np.isclose(memory.coherence_time, seconds) or not np.isclose(memory.decoherence_rate, 1.0 / seconds):
            raise AssertionError('Inconsistent memory coherence-time/decoherence-rate configuration')
        if expiration_counter is not None:
            prior = memory.expire
            def recorded_expire(_prior=prior, _name=router_name):
                expiration_counter[_name] = expiration_counter.get(_name, 0) + 1
                return _prior()
            memory.expire = recorded_expire


def run_three_node_pilot(config: dict) -> tuple[pd.DataFrame, dict]:
    """Return actual in-run snapshots and reproducibility metadata."""
    _check_config(config)
    try:
        from sequence.kernel.timeline import Timeline
        from sequence.kernel.event import Event
        from sequence.kernel.process import Process
        from sequence.topology.node import QuantumRouter, BSMNode
        from sequence.components.optical_channel import QuantumChannel, ClassicalChannel
        from sequence.app.request_app import RequestApp
    except ImportError as exc:
        raise ImportError("SeQUeNCe is required. In the project venv, run: python -m pip install sequence") from exc

    seed = int(config["random_seed"])
    sim = config["simulation"]
    run_id = f"{config['experiment_name']}_seed{seed}"
    random.seed(seed)
    np.random.seed(seed)

    tl = Timeline(int(sim["duration_ms"] * PS_PER_MS))
    r1 = QuantumRouter("r1", tl, int(sim["memory_sizes"]["r1"]))
    r2 = QuantumRouter("r2", tl, int(sim["memory_sizes"]["r2"]))
    r3 = QuantumRouter("r3", tl, int(sim["memory_sizes"]["r3"]))
    m1 = BSMNode("m1", tl, ["r1", "r2"])
    m2 = BSMNode("m2", tl, ["r2", "r3"])
    r1.add_bsm_node("m1", "r2")
    r2.add_bsm_node("m1", "r1")
    r2.add_bsm_node("m2", "r3")
    r3.add_bsm_node("m2", "r2")
    nodes = [r1, r2, r3, m1, m2]
    for i, node in enumerate(nodes):
        node.set_seed(seed + i)
    expiration_counts = {}
    for router in (r1, r2, r3):
        array = router.get_components_by_type("MemoryArray")[0]
        configure_memory_lifetime(
            array, float(sim["coherence_time_s"]),
            expiration_counter=expiration_counts if sim.get("audit_expirations", False) else None,
            router_name=router.name,
        )
        array.update_memory_params("raw_fidelity", float(sim["raw_fidelity"]))

    cc_delay_ps = int(round(float(sim["classical_delay_ms"]) * PS_PER_MS))
    for source in nodes:
        for dest in nodes:
            if source is dest:
                continue
            channel = ClassicalChannel(
                f"cc_{source.name}_{dest.name}", tl, 1000, delay=cc_delay_ps
            )
            channel.set_ends(source, dest.name)
    qc_length_m = int(float(sim["quantum_link_length_km"]) * METERS_PER_KM)
    for router, middle in ((r1, m1), (r2, m1), (r2, m2), (r3, m2)):
        channel = QuantumChannel(
            f"qc_{router.name}_{middle.name}", tl,
            float(sim["quantum_attenuation_db_per_m"]), qc_length_m
        )
        channel.set_ends(router, middle.name)

    routing = {
        "r1": {"r2": "r2", "r3": "r2"},
        "r2": {"r1": "r1", "r3": "r3"},
        "r3": {"r1": "r2", "r2": "r2"},
    }
    routers = {"r1": r1, "r2": r2, "r3": r3}
    for src, rules in routing.items():
        for dest, next_hop in rules.items():
            routers[src].network_manager.routing_protocol.update_forwarding_rule(dest, next_hop)

    # Both end nodes need RequestApp to process delivered resources correctly.
    initiator_app = RequestApp(r1)
    RequestApp(r3)
    tl.init()
    initiator_app.start(
        "r3", int(sim["request_start_ms"] * PS_PER_MS),
        int(sim["request_end_ms"] * PS_PER_MS),
        int(sim["request_memory_size"]), float(sim["request_fidelity"])
    )

    probe = TraceProbe(tl, routers, initiator_app, run_id=run_id, seed=seed)
    bin_ps = int(sim["time_bin_ms"] * PS_PER_MS)
    number_of_bins = int(sim["duration_ms"] // sim["time_bin_ms"])
    for i in range(1, number_of_bins + 1):
        end_ps = i * bin_ps
        # SeQUeNCe does not execute events at stop_time, so sample at end - 1 ps.
        # Infinity priority lets ordinary events at that timestamp execute first.
        tl.schedule(Event(end_ps - 1, Process(probe, "capture", [i, end_ps])))

    start = perf_counter()
    tl.run()
    elapsed = perf_counter() - start
    df = pd.DataFrame(probe.rows)
    validate_trace(df, number_of_bins)
    try:
        simulator_version = version("sequence")
    except PackageNotFoundError:
        simulator_version = "unknown"
    metadata = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "simulator": "SeQUeNCe",
        "simulator_version": simulator_version,
        "python_version": platform.python_version(),
        "seed": seed,
        "config": config,
        "time_unit": "picoseconds",
        "time_bin_count": number_of_bins,
        "n_events_executed": int(tl.run_counter),
        "wall_seconds": round(elapsed, 3),
        "total_delivered_pairs": int(initiator_app.memory_counter),
        "memory_lifetime_setup": "both coherence_time (seconds) and derived decoherence_rate (1/seconds) updated",
        "expiration_events_by_router": expiration_counts if sim.get("audit_expirations", False) else None,
        "expiration_events_total": int(sum(expiration_counts.values())) if sim.get("audit_expirations", False) else None,
        "delivery_definition": "Increment in initiator RequestApp.memory_counter within each observed bin",
        "sampling_definition": "Memory-state snapshots at right_bin_edge_minus_one_picosecond",
        "known_limitations": [
            "Single request; queue-length observations are not measured",
            "No per-attempt failure or heralding event log",
            "No cross-simulator comparison in this pilot",
            "Parameter values are exploratory, not validated physical estimates",
        ],
    }
    return df, metadata
