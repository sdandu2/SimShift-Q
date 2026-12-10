"""V16-D1 variable-size topology feasibility, development only."""
from __future__ import annotations
import argparse,copy,json,shutil,tempfile,math
from pathlib import Path
import pandas as pd
from run_v16_optical_pilot import audit as optical_audit, config_for, sha,json_write,phase_summary,compare_prefix
from simshift_q.simulation.sequence_runner import run_three_node_pilot
from simshift_q.simulation.v16_topology_pilot import Graph,Fault,run_graph,validate_graph_trace,fault_edge
ROOT=Path(__file__).resolve().parents[1]
ROLE='V16D1_TOPOLOGY_FEASIBILITY_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_topology_pilot.py','src/simshift_q/simulation/v16_topology_pilot.py','docs/V16D1_TOPOLOGY_PILOT.md','tests/test_v16_topology_pilot.py')
GRAPHS={'chain3':Graph(3,((1,2),(2,3)),1,3),'chain4':Graph(4,((1,2),(2,3),(3,4)),1,4),'chain5':Graph(5,((1,2),(2,3),(3,4),(4,5)),1,5),'diamond4':Graph(4,((1,2),(1,3),(2,4),(3,4)),1,4)}
SEEDS=(92001,92002,92003);CASES={'sham':0.,'severe_20db':20.}

def audit(root):
    import run_v16_startup as C2
    old=optical_audit(root);_,_,_,_,meta=C2.audit(root);q=C2.B.R.verified(root/C2.OUT)
    if q.get('smoke') is not False or q.get('train_origins')!=C2.MIX.tolist() or any(q.get(k)!=v for k,v in meta.items()):raise ValueError('C2 provenance mismatch')
    pins={'scripts/run_v16_startup.py':'a9a2eb0a64d92996fb3067bc70db734a6ed255f9a9078497e6044da758eb2e2e','docs/V16C2_STARTUP.md':'afb1c38ef582a0d6cd29ef3bb1432abe907f8a7617e8ba1ef182c5cab1ae3031','src/simshift_q/simulation/v16_optical_pilot.py':'c27b73b910212891c3f38061c09b8f7dcc38f0ed09311d55e455f2c6597d700d'}
    for rel,h in pins.items():
        if sha(root/rel)!=h:raise ValueError('Upstream source mismatch '+rel)
    return dict(role=ROLE,reference_lock_sha256=old['reference_lock_sha256'],c2_provenance_sha256=sha(root/C2.OUT/'provenance.json'),simulator_version=old['simulator_version'],source_sha256={r:sha(root/r) for r in (*SOURCES,*pins)})

def config(root,topology,seed,case):
    g=GRAPHS[topology];c=config_for(root,seed);c['experiment_name']=f'v16d1_{topology}_{case}';s=c['simulation'];s.update(topology=topology,memory_sizes={f'r{i}':8 if i in (g.source,g.destination) else 16 for i in range(1,g.n+1)},audit_expirations=False)
    return c

def dest(root,smoke):return root/'results/benchmarks'/('v16_topology_pilot_smoke' if smoke else 'v16_topology_pilot_development')
def plan(root,meta,smoke):
    seeds=SEEDS[:1] if smoke else SEEDS
    return dict(**meta,smoke=smoke,seeds=list(seeds),cases=CASES,graphs={k:g.metadata() for k,g in GRAPHS.items()},configs=[config(root,k,s,c) for k in GRAPHS for s in seeds for c in CASES])

def check_run(t,m,c,g,f):
    validate_graph_trace(t,c,g)
    if m['config']!=c or m['graph']!=g.metadata() or m['simulator_version']!='1.3.1' or m['total_delivered_pairs']!=int(t.new_delivered_pairs.sum()) or m['request_approved']!=bool(t.request_approved_so_far.any()):raise ValueError('Metadata mismatch')
    if m['fault']!=dict(start_ms=f.start_ms,end_ms=f.end_ms,extra_db=f.extra_db,edge=list(fault_edge(g))):raise ValueError('Fault identity mismatch')
    events=m['intervention_events'];expected=[('apply',f.start_ms*10**9),('restore',f.end_ms*10**9)]
    if [(e['phase'],e['time_ps']) for e in events]!=expected:raise ValueError('Fault timing mismatch')
    k=g.edges.index(fault_edge(g))+1;names={f'qc_r{i}_m{k}' for i in fault_edge(g)}
    if any(len(e['changes'])!=2 or {v['channel'] for v in e['changes']}!=names for e in events):raise ValueError('Fault channel mismatch')
    sim=c['simulation'];length=int(sim['quantum_link_length_km']*1000);att=sim['quantum_attenuation_db_per_m'];orig=1-10**(-length*att/10);changed=1-10**(-(length*att+f.extra_db)/10)
    for a in events[0]['changes']:
        b=next(v for v in events[1]['changes'] if v['channel']==a['channel'])
        if not all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in [(a['before_loss'],orig),(a['after_loss'],changed),(a['attenuation_db_per_m'],att+f.extra_db/length),(b['attenuation_db_per_m'],att)]):raise ValueError('Configured optical loss differs')
        if not 0<=a['before_loss']<=a['after_loss']<=1 or a['after_loss']!=b['before_loss'] or a['before_loss']!=b['after_loss'] or (f.extra_db==0 and a['before_loss']!=a['after_loss']):raise ValueError('Fault loss mismatch')

def verify(root,smoke=False):
    d=dest(root,smoke);m=audit(root);p=json.loads((d/'provenance.json').read_text());seeds=SEEDS[:1] if smoke else SEEDS
    expected={'plan.json','phase_metrics.csv','REPORT.md'}|{f'traces/{g}_{s}_{c}.{ext}' for g in GRAPHS for s in seeds for c in CASES for ext in ('csv','json')}
    if any(p.get(k)!=v for k,v in m.items()) or p.get('smoke') is not smoke or p.get('runs')!=len(seeds)*len(GRAPHS)*len(CASES):raise ValueError('Provenance mismatch')
    if set(p['output_sha256'])!=expected or {x.relative_to(d).as_posix() for x in d.rglob('*') if x.is_file()}-{'provenance.json'}!=expected:raise ValueError('Inventory mismatch')
    for rel,h in p['output_sha256'].items():
        if sha(d/rel)!=h:raise ValueError('Output changed: '+rel)
    if json.loads((d/'plan.json').read_text())!=plan(root,m,smoke):raise ValueError('Plan mismatch')
    print(f'V16-D1 VERIFIED: {p["runs"]} runs; {len(expected)} files; development only')

def run(root,smoke=False):
    m=audit(root);d=dest(root,smoke);seeds=SEEDS[:1] if smoke else SEEDS
    if d.exists():raise FileExistsError(d)
    d.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16d1_',dir=d.parent))
    try:
        (tmp/'traces').mkdir();json_write(tmp/'plan.json',plan(root,m,smoke));rows=[]
        if smoke:
            c=config(root,'chain3',seeds[0],'sham');a,_=run_three_node_pilot(copy.deepcopy(c));b,_=run_graph(copy.deepcopy(c),GRAPHS['chain3']);pd.testing.assert_frame_equal(a,b,check_exact=True);print('Original three-router no-event replay passed')
        for name,g in GRAPHS.items():
            for seed in seeds:
                for case,db in CASES.items():
                    c=config(root,name,seed,case);f=Fault(extra_db=db);t,info=run_graph(c,g,f);check_run(t,info,c,g,f);stats=phase_summary(t)
                    if case=='sham':control=t;baseline=stats
                    else:compare_prefix(control,t)
                    for phase,v in stats.items():rows.append(dict(topology=name,routers=g.n,hops=len(g.path())-1,seed=seed,case=case,approved=info['request_approved'],phase=phase,**v,paired_mean_change=v['mean_pairs']-baseline[phase]['mean_pairs']))
                    stem=f'{name}_{seed}_{case}';t.to_csv(tmp/'traces'/f'{stem}.csv',index=False,lineterminator='\n');json_write(tmp/'traces'/f'{stem}.json',info)
                    print(name,seed,case,'approved',info['request_approved'],'phase pairs',[(k,v['pairs']) for k,v in stats.items()],flush=True)
        table=pd.DataFrame(rows);table.to_csv(tmp/'phase_metrics.csv',index=False,lineterminator='\n');summary=table.groupby(['topology','routers','hops','case','phase'],sort=False)[['mean_pairs','zero_bin_fraction','paired_mean_change']].mean().reset_index();admission=table.drop_duplicates(['topology','seed','case'])[['topology','seed','case','approved']]
        report='# V16-D1 — variable topology feasibility, DEVELOPMENT ONLY\n\nSingle end-to-end request, deterministic shortest-hop static routing, uniform arm length and all-to-all classical delay. No automatic rerouting, competing requests, fitting or held-out evaluation. All rejected/zero-throughput runs retained. Diamond uses one path; off-path resources are not a backup policy. Three matched seeds; size and route length vary together for chains. Descriptive only.\n\nAdmission:\n'+admission.to_string(index=False)+'\n\nPhase means (pairs/5 ms):\n'+summary.to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());
        if audit(root)!=m:raise ValueError('Upstream changed')
        json_write(tmp/'provenance.json',dict(**m,smoke=smoke,runs=len(seeds)*len(GRAPHS)*len(CASES),output_sha256={x.relative_to(tmp).as_posix():sha(x) for x in tmp.rglob('*') if x.is_file()}))
        if d.exists():raise FileExistsError(d)
        tmp.rename(d);print(report);print('Saved:',d)
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','pilot','verify']);a=p.parse_args()
    if a.stage=='audit':print(json.dumps(audit(ROOT),indent=2))
    elif a.stage=='verify':verify(ROOT)
    else:run(ROOT,a.stage=='smoke');verify(ROOT,a.stage=='smoke')
if __name__=='__main__':main()
