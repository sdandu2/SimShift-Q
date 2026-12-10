"""V16-A1 additive three-router optical degradation pilot; adapted from sequence_runner. No trace synthesis."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import platform
import random
from time import perf_counter

import numpy as np
import pandas as pd

from .trace_export import TraceProbe, validate_trace
from .sequence_runner import configure_memory_lifetime, _check_config
from dataclasses import dataclass
import math

PS_PER_MS = 10**9
METERS_PER_KM = 1000


@dataclass(frozen=True)
class OpticalIntervention:
    start_ms: int = 105
    end_ms: int = 155
    channels: tuple[str, ...] = ("qc_r2_m2", "qc_r3_m2")
    extra_db: float = 0.0

    def validate(self, sim):
        valid = {"qc_r1_m1", "qc_r2_m1", "qc_r2_m2", "qc_r3_m2"}
        if not self.channels or len(set(self.channels)) != len(self.channels) or not set(self.channels) <= valid:
            raise ValueError("Invalid intervention channels")
        if any(type(t) is not int or t % sim['time_bin_ms'] for t in (self.start_ms, self.end_ms)):
            raise ValueError("Intervention boundaries must align with bins")
        if not sim['request_start_ms'] < self.start_ms < self.end_ms < sim['request_end_ms']:
            raise ValueError("Intervention must be inside scheduled request")
        if not math.isfinite(self.extra_db) or not 0 <= self.extra_db <= 120:
            raise ValueError("Extra attenuation must be finite and in [0,120] dB")


class LossController:
    """Apply additional optical path loss to new transmissions; do not reset memories,
    schedules, RNG state, or photons already in flight. Sham events use zero extra dB.
    """
    def __init__(self, timeline, channels, extra_db):
        self.timeline = timeline
        self.channels = tuple(channels)
        self.extra_db = float(extra_db)
        self.original = [(c.attenuation, c.loss) for c in self.channels]
        self.events = []
        for c in self.channels:
            if c.distance <= 0 or not math.isfinite(c.attenuation) or not 0 <= c.loss <= 1:
                raise ValueError("Invalid channel state")
            if not math.isclose(c.loss, 1-10**(-c.distance*c.attenuation/10), abs_tol=1e-12):
                raise ValueError("Channel loss does not match SeQUeNCe 1.3.1 formula")

    def _change(self, phase):
        if (phase == 'apply' and self.events) or (phase == 'restore' and len(self.events) != 1):
            raise RuntimeError("Unexpected intervention order")
        changes = []
        for c, (attenuation, loss) in zip(self.channels, self.original):
            before = float(c.loss)
            if phase == 'restore' or self.extra_db == 0:
                c.attenuation, c.loss = attenuation, loss
            else:
                c.attenuation = attenuation + self.extra_db / c.distance
                c.loss = 1 - 10**(-c.distance*c.attenuation/10)
            changes.append(dict(channel=c.name, before_loss=before, after_loss=float(c.loss), attenuation_db_per_m=float(c.attenuation)))
        self.events.append(dict(phase=phase, time_ps=int(self.timeline.now()), changes=changes))

    def apply(self):
        self._change('apply')

    def restore(self):
        self._change('restore')

    def verify(self, intervention):
        if [(r['phase'], r['time_ps']) for r in self.events] != [('apply', intervention.start_ms*PS_PER_MS), ('restore', intervention.end_ms*PS_PER_MS)]:
            raise AssertionError("Intervention event time or count differs")
        for c, original in zip(self.channels, self.original):
            if (c.attenuation, c.loss) != original:
                raise AssertionError("Channel was not restored")


def run_dynamic_pilot(config: dict, intervention: OpticalIntervention | None = None) -> tuple[pd.DataFrame, dict]:
    """Return actual in-run snapshots and reproducibility metadata."""
    _check_config(config)
    if intervention is not None:
        intervention.validate(config["simulation"])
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
    quantum_channels = {}
    for router, middle in ((r1, m1), (r2, m1), (r2, m2), (r3, m2)):
        channel = QuantumChannel(
            f"qc_{router.name}_{middle.name}", tl,
            float(sim["quantum_attenuation_db_per_m"]), qc_length_m
        )
        channel.set_ends(router, middle.name)
        quantum_channels[channel.name] = channel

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

    controller = None
    if intervention is not None:
        controller = LossController(tl, [quantum_channels[name] for name in intervention.channels], intervention.extra_db)
        tl.schedule(Event(intervention.start_ms * PS_PER_MS, Process(controller, "apply", []), priority=-1))
        tl.schedule(Event(intervention.end_ms * PS_PER_MS, Process(controller, "restore", []), priority=-1))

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
    if controller is not None:
        controller.verify(intervention)
    metadata["intervention_events"] = controller.events if controller else []
    metadata["intervention"] = (dict(start_ms=intervention.start_ms, end_ms=intervention.end_ms, channels=list(intervention.channels), extra_db=intervention.extra_db) if intervention else None)
    return df, metadata
