from pathlib import Path
import sys
import copy
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_topology_pilot as R
from simshift_q.simulation.v16_topology_pilot import Graph,Fault,check_config,validate_graph_trace,fault_edge
ROOT=Path(__file__).resolve().parents[1]

def fixture(c,g,f=None):
    rows=[];total=0
    for i in range(1,51):
        start=(i-1)*5;end=i*5;y=3 if 20<=start<230 else 0
        if f and f.extra_db and 105<=start<155:y=0
        total+=y
        r=dict(run_id=f"{c['experiment_name']}_seed{c['random_seed']}",seed=c['random_seed'],bin_index=i,time_bin_start_ps=start*10**9,time_bin_end_ps=end*10**9,observed_at_ps=end*10**9-1,new_delivered_pairs=y,cumulative_delivered_pairs=total,request_approved_so_far=True)
        for n,m in c['simulation']['memory_sizes'].items():
            r.update({f'{n}_raw_memories':m,f'{n}_occupied_memories':0,f'{n}_entangled_memories':0,f'{n}_purified_memories':0,f'{n}_total_memories':m,f'{n}_nonraw_fraction':0.})
        rows.append(r)
    events=[];fault=None
    if f:
        e=fault_edge(g);k=g.edges.index(e)+1;orig=1-10**(-.01/10);new=1-10**(-(.01+f.extra_db)/10)
        for phase,t,b,a,att in [('apply',f.start_ms,orig,new,(.01+f.extra_db)/1000),('restore',f.end_ms,new,orig,.01/1000)]:
            events.append(dict(phase=phase,time_ps=t*10**9,changes=[dict(channel=f'qc_r{i}_m{k}',before_loss=b,after_loss=a,attenuation_db_per_m=att) for i in e]))
        fault=dict(start_ms=f.start_ms,end_ms=f.end_ms,extra_db=f.extra_db,edge=list(e))
    return pd.DataFrame(rows),dict(config=c,graph=g.metadata(),simulator_version='1.3.1',total_delivered_pairs=total,request_approved=True,fault=fault,intervention_events=events)

def test_paths_and_forwarding():
    assert R.GRAPHS['chain5'].path()==(1,2,3,4,5)
    d=R.GRAPHS['diamond4'];assert d.path()==(1,2,4);assert fault_edge(d)==(2,4)
    assert len(d.metadata()['edges'])==4
    for g in R.GRAPHS.values():
        rules=g.routes()
        for src,rs in rules.items():
            for dst in rs:
                p=[src]
                while p[-1]!=dst:
                    h=rules[p[-1]][dst];assert tuple(sorted((p[-1],h))) in g.edges;assert h not in p;p.append(h)

def test_invalid_graphs():
    for g in [Graph(4,((1,2),(2,3)),1,4),Graph(3,((1,2),(1,2),(2,3))),Graph(3,((2,1),(2,3))),Graph(3,((1,2),(2,3)),1,1)]:
        with pytest.raises(ValueError):g.routes()

def test_capacity_and_fault():
    c=R.config(ROOT,'chain5',92001,'sham');g=R.GRAPHS['chain5'];check_config(c,g,Fault())
    c['simulation']['memory_sizes']['r4']=8
    with pytest.raises(ValueError):check_config(c,g,Fault())
    c['simulation']['memory_sizes']['r4']=16
    with pytest.raises(ValueError):check_config(c,g,Fault(start_ms=106))

def test_trace_validation_extra_router():
    c=R.config(ROOT,'chain5',92001,'sham');g=R.GRAPHS['chain5'];t,m=fixture(c,g,Fault());validate_graph_trace(t,c,g)
    for col,val in [('r5_total_memories',9),('r4_nonraw_fraction',.8),('observed_at_ps',0),('new_delivered_pairs',.5)]:
        a=t.copy();a[col]=a[col].astype(float);a.loc[10,col]=val
        with pytest.raises((ValueError,AssertionError)):validate_graph_trace(a,c,g)

def test_event_and_prefix():
    g=R.GRAPHS['diamond4'];c=R.config(ROOT,'diamond4',92001,'severe_20db');f=Fault(extra_db=20);t,m=fixture(c,g,f);R.check_run(t,m,c,g,f)
    bad=copy.deepcopy(m);bad['intervention_events'][0]['changes'][0]['channel']='wrong'
    with pytest.raises(ValueError):R.check_run(t,bad,c,g,f)
    a,_=fixture(c,g,Fault());R.compare_prefix(a,t);t.loc[10,'r1_raw_memories']-=1
    with pytest.raises(AssertionError):R.compare_prefix(a,t)

def test_smoke_archive(tmp_path,monkeypatch):
    (tmp_path/'configs').mkdir();(tmp_path/'configs/pilot.yaml').write_bytes((ROOT/'configs/pilot.yaml').read_bytes())
    monkeypatch.setattr(R,'audit',lambda root:{'role':R.ROLE});monkeypatch.setattr(R,'run_graph',fixture);monkeypatch.setattr(R,'run_three_node_pilot',lambda c:fixture(c,R.GRAPHS['chain3']))
    R.run(tmp_path,True);R.verify(tmp_path,True)
    with pytest.raises(FileExistsError):R.run(tmp_path,True)
    (R.dest(tmp_path,True)/'REPORT.md').write_text('changed')
    with pytest.raises(ValueError):R.verify(tmp_path,True)
