"""V16-B1: competing reservation pilot, based on the verified three-router runner."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from importlib.metadata import version
from time import perf_counter
import random
import numpy as np
import pandas as pd
from .trace_export import TraceProbe, validate_trace
from .sequence_runner import configure_memory_lifetime, _check_config
from .v16_optical_pilot import PS_PER_MS, METERS_PER_KM

@dataclass(frozen=True)
class Workload:
    memories: int = 0
    submit_ms: int = 85
    start_ms: int = 105
    end_ms: int = 155

    def validate(self, sim):
        if type(self.memories) is not int or not 0 <= self.memories <= min(sim['memory_sizes']['r2'],sim['memory_sizes']['r3']):
            raise ValueError('Invalid competing memory request')
        times = (self.submit_ms,self.start_ms,self.end_ms)
        if any(type(t) is not int or t % sim['time_bin_ms'] for t in times):
            raise ValueError('Workload times must align with observation bins')
        if not sim['request_start_ms'] < self.submit_ms < self.start_ms < self.end_ms < sim['request_end_ms']:
            raise ValueError('Competing request must be inside primary request')
        if (self.start_ms-self.submit_ms) <= 4*sim['classical_delay_ms']:
            raise ValueError('Insufficient reservation setup time')

class WorkloadController:
    def __init__(self, timeline, app, workload, fidelity):
        self.timeline, self.app, self.workload, self.fidelity = timeline, app, workload, fidelity
        self.events=[]
        self.status='not_submitted'

    def submit(self):
        w=self.workload
        if self.events or self.timeline.now()!=w.submit_ms*PS_PER_MS:
            raise ValueError('Unexpected submission event')
        self.status='pending' if w.memories else 'sham'
        self.events.append(dict(kind='submit' if w.memories else 'sham',time_ps=int(self.timeline.now())))
        if w.memories:
            self.app.start('r3',w.start_ms*PS_PER_MS,w.end_ms*PS_PER_MS,w.memories,self.fidelity)

    def record_result(self, reservation, result):
        w=self.workload
        if self.status!='pending' or (reservation.initiator,reservation.responder,reservation.start_time,reservation.end_time,reservation.memory_size)!=('r2','r3',w.start_ms*PS_PER_MS,w.end_ms*PS_PER_MS,w.memories):
            raise ValueError('Unexpected reservation response')
        self.status='approved' if result else 'rejected'
        self.events.append(dict(kind=self.status,time_ps=int(self.timeline.now())))

    def verify(self):
        w=self.workload
        if not self.events or self.events[0]['time_ps']!=w.submit_ms*PS_PER_MS:
            raise ValueError('Missing submission')
        if not w.memories:
            if self.status!='sham' or len(self.events)!=1 or self.app.memory_counter!=0:raise ValueError('Invalid sham')
        elif self.status not in ('approved','rejected') or len(self.events)!=2 or not w.submit_ms*PS_PER_MS <= self.events[1]['time_ps'] < w.start_ms*PS_PER_MS:
            raise ValueError('Missing or late reservation response')
        if self.status=='rejected' and self.app.memory_counter:raise ValueError('Rejected reservation delivered pairs')

class WorkloadProbe(TraceProbe):
    def __init__(self,*args,controller,**kwargs):
        super().__init__(*args,**kwargs)
        self.controller=controller
        self.last_competing=0

    def capture(self,bin_index,end_ps):
        super().capture(bin_index,end_ps)
        count=int(self.controller.app.memory_counter)
        if count<self.last_competing:raise ValueError('Competing counter decreased')
        self.rows[-1].update(competing_cumulative_pairs=count,competing_new_pairs=count-self.last_competing,
                             competing_status=self.controller.status)
        self.last_competing=count


def validate_workload_trace(df, sim, workload, status):
    validate_trace(df,sim['duration_ms']//sim['time_bin_ms'])
    c=df.competing_new_pairs
    if (c<0).any() or not df.competing_cumulative_pairs.diff().fillna(df.competing_cumulative_pairs).eq(c).all():raise ValueError('Competing count mismatch')
    if c[df.time_bin_end_ps<=workload.start_ms*PS_PER_MS].any():raise ValueError('Competing deliveries before service')
    if status in ('sham','rejected') and c.any():raise ValueError('Unexpected competing deliveries')
    if status not in ('approved','rejected','sham') or df.competing_status.iloc[-1]!=status:raise ValueError('Invalid final status')


def run_workload(config: dict, workload: Workload):
    """Run real reservation traffic; primary and competing counters remain separate."""
    _check_config(config)
    workload.validate(config["simulation"])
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
    class ObservedRequestApp(RequestApp):
        def get_reservation_result(self, reservation, result):
            super().get_reservation_result(reservation, result)
            controller.record_result(reservation, result)

    competitor_app = ObservedRequestApp(r2)
    controller = WorkloadController(tl, competitor_app, workload, float(sim['request_fidelity']))
    tl.init()
    initiator_app.start(
        "r3", int(sim["request_start_ms"] * PS_PER_MS),
        int(sim["request_end_ms"] * PS_PER_MS),
        int(sim["request_memory_size"]), float(sim["request_fidelity"])
    )

    probe = WorkloadProbe(tl, routers, initiator_app, run_id=run_id, seed=seed,
                          controller=controller)
    tl.schedule(Event(workload.submit_ms*PS_PER_MS, Process(controller, 'submit', []), priority=-1))
    bin_ps = int(sim["time_bin_ms"] * PS_PER_MS)
    number_of_bins = int(sim["duration_ms"] // sim["time_bin_ms"])
    for i in range(1, number_of_bins + 1):
        end_ps = i * bin_ps
        # SeQUeNCe does not execute events at stop_time, so sample at end - 1 ps.
        # Infinity priority lets ordinary events at that timestamp execute first.
        tl.schedule(Event(end_ps - 1, Process(probe, "capture", [i, end_ps])))

    start=perf_counter()
    tl.run()
    elapsed=perf_counter()-start
    controller.verify()
    df=pd.DataFrame(probe.rows)
    validate_workload_trace(df,sim,workload,controller.status)
    if int(df.new_delivered_pairs.sum())!=initiator_app.memory_counter or int(df.competing_new_pairs.sum())!=competitor_app.memory_counter:
        raise ValueError('Delivery totals mismatch')
    return df,dict(run_id=run_id,seed=seed,config=config,workload=asdict(workload),simulator_version=version('sequence'),
                   primary_approved=bool(initiator_app.reservation_result),competing_status=controller.status,
                   competing_events=controller.events,primary_pairs=int(initiator_app.memory_counter),
                   competing_pairs=int(competitor_app.memory_counter),events_executed=int(tl.run_counter),wall_seconds=elapsed)
