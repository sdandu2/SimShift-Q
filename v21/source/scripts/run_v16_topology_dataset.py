"""V16-D2: sealed multi-topology development dataset; resumable by family."""
from __future__ import annotations
import argparse, copy, itertools, json, random, shutil, tempfile
from pathlib import Path
import pandas as pd
import run_v16_topology_pilot as D1
from run_v16_optical_pilot import config_for, compare_prefix, sha, json_write, PS_PER_MS
from simshift_q.simulation.v16_topology_pilot import Graph, Fault, run_graph, check_config, fault_edge
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('data/v16_topology_development')
SMOKE=Path('data/v16_topology_smoke')
ROLE='V16D2_MULTI_TOPOLOGY_DEVELOPMENT_ONLY'
SCRIPT='scripts/run_v16_topology_dataset.py'
DOC='docs/V16D2_TOPOLOGY_DATASET.md'
TEST='tests/test_v16_topology_dataset.py'
CASES={'sham':0.,'moderate_3db':3.,'intermediate_8db':8.,'severe_20db':20.}
GRAPHS={**D1.GRAPHS,'ring5':Graph(5,((1,2),(1,5),(2,3),(3,4),(4,5)),1,3)}
SEEN=('chain3','chain4','diamond4')
NOVEL=('chain5','ring5')
PINS={'scripts/run_v16_topology_pilot.py':'121f636f027b8a71fac1758b1ceaa59c6b7a7e23f9ab7dea8e278c8722e7d9f4','src/simshift_q/simulation/v16_topology_pilot.py':'8cf8c813fd9191c97db39ca45f0ffcb952abca19a0863ddef4f6762f563200de','docs/V16D1_TOPOLOGY_PILOT.md':'cf36ad29110ab841c01d8e7502bf44e9a6656dc1a97bf24739eb6cf81a4805ee','tests/test_v16_topology_pilot.py':'4832dcb782fabf0a9711682cdb0551d2f8a0305f72dcb93c7ac129360ecec394'}

def families():
    rng=random.Random(31)
    def pool(length,delay,coherence):
        p=list(itertools.product(length,delay,coherence,(4,6,8)))
        rng.shuffle(p);return p
    normal=pool((.5,.75,1.),(.05,.1,.15),(.01,.02,.04,.08))
    shifted=pool((1.5,2.),(.25,.3),(.006,.02,.06))
    out=[];inrange=[]
    def add(name,cohort,physical_id,params,start,duration):
        i=len(out);length,delay,coherence,memory=params
        out.append(dict(family=f'g{i:03d}',physical_id=physical_id,topology=name,cohort=cohort,link_km=length,delay_ms=delay,coherence_s=coherence,request_memory=memory,start_ms=start,end_ms=start+duration,seeds=[100000+100*i+20*j for j in range(3)]))
    # Unique physical configurations across the three seen-topology cohorts.
    for cohort,n,p,offset in [('train',8,normal,0),('validation_in_range',4,normal,24),('validation_physical_shift',4,shifted,0)]:
        for j,name in enumerate(SEEN):
            for k in range(n):
                idx=offset+j*n+k;params=p[idx];start=rng.choice((85,105,125));duration=rng.choice((30,40,50))
                pid=('shift' if cohort=='validation_physical_shift' else 'normal')+f'_{idx:03d}'
                add(name,cohort,pid,params,start,duration)
                if cohort=='validation_in_range':inrange.append((pid,params,start,duration))
    # Match eight in-range physical settings across both unseen graph types.
    matched=rng.sample(inrange,8)
    for name in NOVEL:
        for pid,params,start,duration in matched:add(name,'validation_topology_shift',pid,params,start,duration)
    return out

def audit(root):
    for rel,h in PINS.items():
        if sha(root/rel)!=h:raise ValueError('D1 source mismatch '+rel)
    D1.verify(root)
    p=D1.dest(root,False)/'provenance.json';m=read(p)
    if m['c2_provenance_sha256']!='d075978ef9cafb21222dd6ffeae3b8913bb89f77a266bd684ef39b143a81b23d':raise ValueError('C2 provenance mismatch')
    return dict(role=ROLE,reference_lock_sha256=m['reference_lock_sha256'],simulator_version=m['simulator_version'],pilot_provenance_sha256=sha(p),source_sha256={**PINS,**{r:sha(root/r) for r in (SCRIPT,DOC,TEST)}})

def config(root,f,seed,case):
    g=GRAPHS[f['topology']];cfg=config_for(root,seed);cfg['experiment_name']=f'v16d2_{f["family"]}_{case}'
    m=f['request_memory'];cfg['simulation'].update(topology=f['topology'],memory_sizes={f'r{i}':max(8,m) if i in (g.source,g.destination) else max(16,2*m) for i in range(1,g.n+1)},audit_expirations=False,classical_delay_ms=f['delay_ms'],coherence_time_s=f['coherence_s'],request_memory_size=m,quantum_link_length_km=f['link_km'])
    check_config(cfg,g,Fault(f['start_ms'],f['end_ms'],CASES[case]));return cfg

def make_plan(root,meta,smoke=False):
    fs=families()
    if smoke:fs=[next(f for f in fs if f['topology']==name) for name in (*SEEN,*NOVEL)]
    return dict(**meta,smoke=smoke,families=fs,cases=CASES,graphs={name:g.metadata() for name,g in GRAPHS.items()},configs=[config(root,f,s,c) for f in fs for s in f['seeds'] for c in CASES],observation_bin_ms=5,history_bins=16,horizon_bins=5,proposed_origins=[16,45],future_intervention_known=False)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def seal(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);plan=make_plan(root,audit(root),smoke)
    if dest.exists():raise FileExistsError(f'{dest} already exists; use generate or verify')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.v16d2_plan_',dir=dest.parent))
    try:
        json_write(tmp/'plan.json',plan);json_write(tmp/'lock.json',dict(role=ROLE,plan_sha256=sha(tmp/'plan.json')))
        (tmp/'families').mkdir();tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V16-D2 PLAN SEALED:',sha(dest/'plan.json'),'families:',len(plan['families']))


def load_plan(root,smoke):
    dest=root/(SMOKE if smoke else BASE);p=read(dest/'plan.json');lock=read(dest/'lock.json')
    if lock!=dict(role=ROLE,plan_sha256=sha(dest/'plan.json')) or p!=make_plan(root,audit(root),smoke):raise ValueError('Plan or provenance changed')
    return dest,p,lock['plan_sha256']


def stats(trace,f):
    phases={'pre':(f['start_ms']-25,f['start_ms']),'degradation':(f['start_ms'],f['end_ms']),'recovery':(f['end_ms'],f['end_ms']+50)}
    out={}
    for k,(a,b) in phases.items():
        y=trace.loc[(trace.time_bin_start_ps>=a*PS_PER_MS)&(trace.time_bin_end_ps<=b*PS_PER_MS),'new_delivered_pairs']
        if len(y)!=(b-a)//5:raise ValueError('Missing phase bins')
        out[k]=dict(mean_pairs=float(y.mean()),zero_bin_fraction=float(y.eq(0).mean()),pairs=int(y.sum()))
    return out


def check_family(path,f,plan_sha):
    p=read(path/'provenance.json');expected={'metrics.csv'}|{f'{s}_{c}.{ext}' for s in f['seeds'] for c in CASES for ext in ('csv','json')}
    if p['role']!=ROLE or p['plan_sha256']!=plan_sha or p['family']!=f or p['runs']!=12 or set(p['output_sha256'])!=expected:raise ValueError(f'Family provenance differs: {path}')
    if {x.name for x in path.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Unexpected family inventory')
    for rel,h in p['output_sha256'].items():
        if sha(path/rel)!=h:raise ValueError(f'Corrupted family output: {path/rel}')
    return p


def generate_family(root,dest,f,plan_sha,runner=run_graph):
    target=dest/'families'/f['family']
    if target.exists():check_family(target,f,plan_sha);return
    stage=Path(tempfile.mkdtemp(prefix='.v16d2_',dir=dest))
    try:
        rows=[]
        for seed in f['seeds']:
            for case,db in CASES.items():
                cfg=config(root,f,seed,case);g=GRAPHS[f['topology']];iv=Fault(f['start_ms'],f['end_ms'],db)
                trace,m=runner(copy.deepcopy(cfg),g,iv);D1.check_run(trace,m,cfg,g,iv)
                if m['seed']!=seed or m['run_id']!=trace.run_id.iloc[0]:raise ValueError('Run identity mismatch')
                st=stats(trace,f)
                if case=='sham':control=trace;control_st=st
                else:compare_prefix(control,trace,f['start_ms'])
                stem=f'{seed}_{case}';trace.to_csv(stage/f'{stem}.csv',index=False,lineterminator='\n');json_write(stage/f'{stem}.json',m)
                for phase,v in st.items():rows.append(dict(family=f['family'],physical_id=f['physical_id'],topology=f['topology'],routers=g.n,hops=len(g.path())-1,cohort=f['cohort'],seed=seed,case=case,phase=phase,**v,paired_mean_change=v['mean_pairs']-control_st[phase]['mean_pairs'],request_approved=bool(trace.request_approved_so_far.any()),sham_pre_pairs=control_st['pre']['pairs']))
        pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False,lineterminator='\n')
        json_write(stage/'provenance.json',dict(role=ROLE,plan_sha256=plan_sha,family=f,runs=12,output_sha256={p.name:sha(p) for p in stage.iterdir()}))
        check_family(stage,f,plan_sha)
        if target.exists():raise FileExistsError(target)
        stage.rename(target)
    finally:
        if stage.exists():shutil.rmtree(stage)


def finalize(dest,plan,plan_sha):
    if (dest/'complete.json').exists():return verify_complete(dest,plan,plan_sha)
    rows=[];ledger={}
    for f in plan['families']:
        d=dest/'families'/f['family'];check_family(d,f,plan_sha)
        ledger[f['family']]=sha(d/'provenance.json');rows.append(pd.read_csv(d/'metrics.csv'))
    table=pd.concat(rows,ignore_index=True)
    summary=table.groupby(['cohort','topology','routers','hops','case','phase'],sort=False)[['mean_pairs','zero_bin_fraction','paired_mean_change']].mean().reset_index()
    table.to_csv(dest/'phase_metrics.csv',index=False,lineterminator='\n')
    # Retain rejected/zero sham runs; report the count rather than cherry-pick.
    runs=table.drop_duplicates(['family','seed','case']);shams=runs[runs.case=='sham']
    report=('# V16-D2 — multi-topology development dataset\n\nStatic shortest-hop routing, single primary request, uniform optical arms, all-to-all classical delay. No model fitting or final held-out testing. All runs retained. Topology-shift physical settings overlap selected in-range validation settings, not training. Physical IDs must be grouped for pooled uncertainty. No automatic rerouting. Phase means equally weight runs.\n\n'+f'Runs: {len(runs)}; families: {len(ledger)}; rejected/unapproved runs: {int((~runs.request_approved).sum())}; sham runs with zero pre-phase deliveries: {int(shams.sham_pre_pairs.eq(0).sum())}.\n\n'+'Admission and zero sham counts by topology:\n'+runs.assign(unapproved=~runs.request_approved,zero_sham=(runs.case.eq('sham') & runs.sham_pre_pairs.eq(0))).groupby(['cohort','topology'])[['unapproved','zero_sham']].sum().to_string()+'\n\n'+summary.to_string(index=False)+'\n')
    (dest/'REPORT.md').write_bytes(report.encode());json_write(dest/'complete.json',dict(role=ROLE,plan_sha256=plan_sha,families=ledger,runs=len(runs),summary_sha256={n:sha(dest/n) for n in ('phase_metrics.csv','REPORT.md')}))
    print(report);verify_complete(dest,plan,plan_sha)


def verify_complete(dest,plan,plan_sha):
    p=read(dest/'complete.json');
    if {x.name for x in dest.iterdir()}!={'plan.json','lock.json','families','complete.json','phase_metrics.csv','REPORT.md'}:raise ValueError('Unexpected dataset inventory')
    fs=plan['families'];ids={f['family'] for f in fs}
    if p['role']!=ROLE or p['plan_sha256']!=plan_sha or p['runs']!=12*len(fs) or set(p['families'])!=ids or {d.name for d in (dest/'families').iterdir()}!=ids or set(p['summary_sha256'])!={'phase_metrics.csv','REPORT.md'}:raise ValueError('Completion inventory differs')
    for f in fs:
        d=dest/'families'/f['family'];check_family(d,f,plan_sha)
        if sha(d/'provenance.json')!=p['families'][f['family']]:raise ValueError('Family ledger differs')
    for rel,h in p['summary_sha256'].items():
        if sha(dest/rel)!=h:raise ValueError('Summary corrupted')
    print('V16-D2 VERIFIED:',p['runs'],'runs;',len(fs),'families; development only')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['plan','smoke','generate','verify']);parser.add_argument('--max-families',type=int);args=parser.parse_args()
    if args.max_families is not None and (args.stage!='generate' or args.max_families<1):parser.error('--max-families only for generate, positive integer')
    if args.stage=='plan':seal(ROOT);return
    smoke=args.stage=='smoke'
    if smoke and not (ROOT/SMOKE).exists():seal(ROOT,True)
    dest,p,h=load_plan(ROOT,smoke)
    if args.stage=='verify':verify_complete(dest,p,h);return
    if (dest/'complete.json').exists():verify_complete(dest,p,h);return
    done=0
    for f in p['families']:
        path=dest/'families'/f['family']
        if path.exists():check_family(path,f,h);continue
        if args.max_families is not None and done>=args.max_families:break
        generate_family(ROOT,dest,f,h);done+=1;print('Completed',f['family'],f['cohort'],flush=True)
    if all((dest/'families'/f['family']).exists() for f in p['families']):
        if load_plan(ROOT,smoke)[2]!=h:raise ValueError('Plan changed during generation')
        finalize(dest,p,h)
    else:print('Partial generation saved; rerun generate to resume.')

if __name__=='__main__':main()
