"""Additive variable-size router graph adapter for SeQUeNCe 1.3.1."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from importlib.metadata import version
from time import perf_counter
import random
import math
import numpy as np
import pandas as pd
from .sequence_runner import _check_config, configure_memory_lifetime
from .trace_export import TraceProbe, validate_trace
from .v16_optical_pilot import LossController, PS_PER_MS

@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple[tuple[int,int], ...]
    source: int = 1
    destination: int = 3

    def routes(self):
        if type(self.n) is not int or not 3<=self.n<=12 or not (1<=self.source<=self.n and 1<=self.destination<=self.n) or self.source==self.destination:
            raise ValueError('Invalid graph size or endpoints')
        adj={i:[] for i in range(1,self.n+1)}
        seen=set()
        for a,b in self.edges:
            if not (type(a) is int and type(b) is int and 1<=a<b<=self.n) or (a,b) in seen:
                raise ValueError('Edges must be unique canonical undirected pairs')
            seen.add((a,b));adj[a].append(b);adj[b].append(a)
        routes={}
        for src in adj:
            paths={src:(src,)};queue=deque([src])
            while queue:
                u=queue.popleft()
                for v in sorted(adj[u]):
                    if v not in paths:paths[v]=paths[u]+(v,);queue.append(v)
            if len(paths)!=self.n:raise ValueError('Disconnected graph')
            routes[src]={d:p[1] for d,p in paths.items() if d!=src}
        return routes

    def path(self):
        routes=self.routes();p=[self.source]
        while p[-1]!=self.destination:
            p.append(routes[p[-1]][self.destination])
            if len(p)>self.n:raise ValueError('Routing loop')
        return tuple(p)

    def metadata(self):
        return dict(router_count=self.n,router_names=[f'r{i}' for i in range(1,self.n+1)],edges=[dict(a=f'r{a}',b=f'r{b}',bsm=f'm{k}') for k,(a,b) in enumerate(self.edges,1)],source=f'r{self.source}',destination=f'r{self.destination}',static_path=[f'r{i}' for i in self.path()],forwarding={f'r{s}':{f'r{d}':f'r{h}' for d,h in r.items()} for s,r in self.routes().items()})

@dataclass(frozen=True)
class Fault:
    start_ms:int=105
    end_ms:int=155
    extra_db:float=0.

    def validate(self,sim):
        if any(type(t) is not int or t%sim['time_bin_ms'] for t in (self.start_ms,self.end_ms)) or not sim['request_start_ms']<self.start_ms<self.end_ms<sim['request_end_ms'] or not math.isfinite(self.extra_db) or not 0<=self.extra_db<=120:
            raise ValueError('Invalid optical intervention')

def fault_edge(graph):
    p=graph.path();return tuple(sorted(p[-2:]))

def check_config(config,graph,fault):
    _check_config(config);sim=config['simulation'];path=graph.path();names={f'r{i}' for i in range(1,graph.n+1)}
    if set(sim['memory_sizes'])!=names or any(type(v) is not int or v<=0 for v in sim['memory_sizes'].values()):raise ValueError('Memory inventory differs from graph')
    m=sim['request_memory_size']
    if type(m) is not int or any(sim['memory_sizes'][f'r{i}']<m*(2 if i in path[1:-1] else 1) for i in path):raise ValueError('Insufficient path reservation capacity')
    for k in ('coherence_time_s','classical_delay_ms','quantum_link_length_km'):
        if not math.isfinite(sim[k]) or sim[k]<=0:raise ValueError('Invalid '+k)
    if not math.isfinite(sim['quantum_attenuation_db_per_m']) or sim['quantum_attenuation_db_per_m']<0:raise ValueError('Invalid attenuation')
    if fault is not None:fault.validate(sim)

def validate_graph_trace(df,config,graph):
    sim=config['simulation'];bins=sim['duration_ms']//sim['time_bin_ms'];validate_trace(df,bins)
    end=np.arange(1,bins+1,dtype=np.int64)*sim['time_bin_ms']*PS_PER_MS
    if not np.array_equal(df.time_bin_end_ps,end) or not np.array_equal(df.observed_at_ps,end-1) or not np.array_equal(df.time_bin_start_ps,end-sim['time_bin_ms']*PS_PER_MS):raise ValueError('Unexpected observation grid')
    expected={f'r{i}' for i in range(1,graph.n+1)}
    actual={c.removesuffix('_total_memories') for c in df if c.endswith('_total_memories')}
    if actual!=expected:raise ValueError('Router trace inventory mismatch')
    for name in expected:
        cols=[f'{name}_{s}_memories' for s in ('raw','occupied','entangled','purified')];a=df[cols].to_numpy();total=df[f'{name}_total_memories'].to_numpy()
        if not np.isfinite(a).all() or not (a==np.floor(a)).all() or not (a.sum(1)==total).all() or not (total==sim['memory_sizes'][name]).all():raise ValueError('Invalid memory inventory '+name)
        if not np.allclose(df[f'{name}_nonraw_fraction'],(total-a[:,0])/total,rtol=0,atol=1e-12):raise ValueError('Invalid fraction '+name)
    y=df.new_delivered_pairs.to_numpy()
    if not np.isfinite(y).all() or not (y==np.floor(y)).all():raise ValueError('Invalid delivery counter')
    if not df.seed.eq(int(config['random_seed'])).all() or not df.run_id.eq(f"{config['experiment_name']}_seed{config['random_seed']}").all():raise ValueError('Trace identity mismatch')
    if not df.request_approved_so_far.isin([True,False]).all():raise ValueError('Invalid approval')
    return df

def run_graph(config,graph:Graph,fault:Fault|None=None):
    check_config(config,graph,fault)
    from sequence.kernel.timeline import Timeline
    from sequence.kernel.event import Event
    from sequence.kernel.process import Process
    from sequence.topology.node import QuantumRouter, BSMNode
    from sequence.components.optical_channel import QuantumChannel, ClassicalChannel
    from sequence.app.request_app import RequestApp
    if version('sequence')!='1.3.1':raise ValueError('SeQUeNCe version differs')
    seed=int(config['random_seed']);sim=config['simulation'];run_id=f"{config['experiment_name']}_seed{seed}"
    random.seed(seed);np.random.seed(seed)
    tl=Timeline(sim['duration_ms']*PS_PER_MS)
    routers={f'r{i}':QuantumRouter(f'r{i}',tl,sim['memory_sizes'][f'r{i}']) for i in range(1,graph.n+1)}
    # Preserve original three-router construction and RNG ordering.
    mids=[BSMNode(f'm{k}',tl,[f'r{a}',f'r{b}']) for k,(a,b) in enumerate(graph.edges,1)]
    for (a,b),mid in zip(graph.edges,mids):
        routers[f'r{a}'].add_bsm_node(mid.name,f'r{b}');routers[f'r{b}'].add_bsm_node(mid.name,f'r{a}')
    nodes=[*routers.values(),*mids]
    for i,node in enumerate(nodes):node.set_seed(seed+i)
    for router in routers.values():
        array=router.get_components_by_type('MemoryArray')[0];configure_memory_lifetime(array,float(sim['coherence_time_s']));array.update_memory_params('raw_fidelity',float(sim['raw_fidelity']))
    delay=int(round(sim['classical_delay_ms']*PS_PER_MS))
    for src in nodes:
        for dst in nodes:
            if src is not dst:
                c=ClassicalChannel(f'cc_{src.name}_{dst.name}',tl,1000,delay=delay);c.set_ends(src,dst.name)
    edge_channels={}
    for (a,b),mid in zip(graph.edges,mids):
        channels=[]
        for i in (a,b):
            r=routers[f'r{i}'];c=QuantumChannel(f'qc_{r.name}_{mid.name}',tl,float(sim['quantum_attenuation_db_per_m']),int(sim['quantum_link_length_km']*1000));c.set_ends(r,mid.name);channels.append(c)
        edge_channels[(a,b)]=channels
    for src,rules in graph.routes().items():
        for dest,hop in sorted(rules.items()):routers[f'r{src}'].network_manager.routing_protocol.update_forwarding_rule(f'r{dest}',f'r{hop}')
    app=RequestApp(routers[f'r{graph.source}']);RequestApp(routers[f'r{graph.destination}']);tl.init()
    app.start(f'r{graph.destination}',sim['request_start_ms']*PS_PER_MS,sim['request_end_ms']*PS_PER_MS,sim['request_memory_size'],float(sim['request_fidelity']))
    probe=TraceProbe(tl,routers,app,run_id,seed);bin_ps=sim['time_bin_ms']*PS_PER_MS
    for i in range(1,sim['duration_ms']//sim['time_bin_ms']+1):tl.schedule(Event(i*bin_ps-1,Process(probe,'capture',[i,i*bin_ps])))
    control=None
    if fault is not None:
        control=LossController(tl,edge_channels[fault_edge(graph)],fault.extra_db)
        tl.schedule(Event(fault.start_ms*PS_PER_MS,Process(control,'apply',[]),priority=-1));tl.schedule(Event(fault.end_ms*PS_PER_MS,Process(control,'restore',[]),priority=-1))
    start=perf_counter();tl.run();elapsed=perf_counter()-start
    t=validate_graph_trace(pd.DataFrame(probe.rows),config,graph)
    if control:control.verify(fault)
    if int(t.new_delivered_pairs.sum())!=int(app.memory_counter):raise ValueError('Delivery total differs')
    return t,dict(run_id=run_id,seed=seed,config=config,graph=graph.metadata(),simulator_version=version('sequence'),total_delivered_pairs=int(app.memory_counter),request_approved=bool(t.request_approved_so_far.any()),wall_seconds=elapsed,events_executed=int(tl.run_counter),fault=None if fault is None else dict(start_ms=fault.start_ms,end_ms=fault.end_ms,extra_db=fault.extra_db,edge=list(fault_edge(graph))),intervention_events=control.events if control else [])
