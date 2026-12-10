"""V17-A: prospective independent confirmation simulations. No fitting or scoring."""
from __future__ import annotations
import argparse, copy, itertools, random, shutil, tempfile
from collections import Counter
from pathlib import Path
import pandas as pd
import freeze_v16_reference as F
import run_v16_topology_dataset as D
from run_v16_optical_pilot import config_for, compare_prefix, sha, json_write
from simshift_q.simulation.v16_topology_pilot import Graph, Fault, run_graph, check_config
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('data/v17_confirmation'); SMOKE=Path('data/v17_confirmation_smoke')
ROLE='V17A_INDEPENDENT_CONFIRMATION_DATASET'
REFERENCE='13a787c269edcf3dd03eb46b2d960cb55d75b81376ad41785fdfd33aef07144f'
SOURCES=('scripts/run_v17_confirmation_dataset.py','docs/V17A_CONFIRMATION.md','tests/test_v17_confirmation_dataset.py')
CASES=D.CASES.copy(); SEEN=D.SEEN
NOVEL=('chain5','ring5','branch5','chorded_ring5')
GRAPHS={**D.GRAPHS,'branch5':Graph(5,((1,2),(2,3),(2,5),(3,4)),1,4),'chorded_ring5':Graph(5,((1,2),(1,5),(2,3),(2,4),(3,4),(4,5)),1,4)}
FIELDS=('link_km','delay_ms','coherence_s','request_memory')
COUNTS={'confirmation_topology_shift':80,'confirmation_in_range':12,'confirmation_physical_shift':12}
PRIMARY='confirmation_topology_shift'

def physical(f):return tuple(f[k] for k in FIELDS)

def families(smoke=False):
    rng=random.Random(17031);out=[]
    def add(name,cohort,pid,params,start,duration):
        i=len(out);base=300000 if smoke else 200000
        out.append(dict(family=('s' if smoke else 'h')+f'{i:03d}',physical_id=pid,topology=name,cohort=cohort,**dict(zip(FIELDS,params)),start_ms=start,end_ms=start+duration,seeds=[base+100*i+20*j for j in range(3)]))
    if smoke:
        for name in (*SEEN,*NOVEL):add(name,'smoke','smoke_000',(.65,.08,.025,6),105,40)
        return out
    # Prospective, stratified over four coherence values; distinct physical tuples.
    # Twenty matched settings, all four training-excluded graph types per setting.
    spare=[];j=0
    for coh in (.015,.03,.06,.07):
        pool=list(itertools.product((.6,.85,.95),(.06,.12,.14),(coh,),(4,6,8)))
        rng.shuffle(pool)
        for params in pool[:5]:
            start=rng.choice((85,105,125));duration=rng.choice((30,40,50))
            for name in NOVEL:add(name,PRIMARY,f'novel_{j:03d}',params,start,duration)
            j+=1
        spare.extend(pool[5:])
    rng.shuffle(spare)
    shifted=list(itertools.product((1.65,1.85,2.2),(.26,.32),(.008,.025,.065),(4,6,8)));rng.shuffle(shifted)
    for cohort,pool,prefix in [('confirmation_in_range',spare,'normal'),('confirmation_physical_shift',shifted,'shift')]:
        for i,params in enumerate(pool[:12]):add(SEEN[i//4],cohort,f'{prefix}_{i:03d}',params,rng.choice((85,105,125)),rng.choice((30,40,50)))
    return out

def validate_design(fs,development,smoke=False):
    if fs!=families(smoke):raise ValueError('Unexpected prospective design')
    if len({f['family'] for f in fs})!=len(fs):raise ValueError('Duplicate family')
    seeds=[s for f in fs for s in f['seeds']];old={s for f in development for s in f['seeds']}
    if len(set(seeds))!=len(seeds) or old.intersection(seeds):raise ValueError('Seed reuse')
    if {physical(f) for f in fs}&{physical(f) for f in development}:raise ValueError('D2 physical configuration reused')
    if smoke:return
    if Counter(f['cohort'] for f in fs)!=COUNTS:raise ValueError('Split inventory')
    groups={}
    for f in fs:groups.setdefault(f['physical_id'],[]).append(f)
    if len(groups)!=44 or len({physical(v[0]) for v in groups.values()})!=44:raise ValueError('Physical group inventory')
    for v in groups.values():
        if len({(physical(f),f['start_ms'],f['end_ms'],f['cohort']) for f in v})!=1:raise ValueError('Unmatched physical setting')
        if v[0]['cohort']==PRIMARY:
            if len(v)!=4 or {f['topology'] for f in v}!=set(NOVEL):raise ValueError('Unmatched novel topologies')
        elif len(v)!=1 or v[0]['topology'] not in SEEN:raise ValueError('Unexpected secondary setting')
    if {physical(f) for f in fs}&{physical(f) for f in families(True)}:raise ValueError('Smoke configuration overlap')
    if set(seeds)&{s for f in families(True) for s in f['seeds']}:raise ValueError('Smoke seed overlap')

def audit(root):
    lock_path=root/F.DEST/'lock.json'
    if sha(lock_path)!=REFERENCE:raise ValueError('V16 reference lock differs')
    lock=F.verify(root);snap=root/F.DEST/'snapshot'
    # Verify actual live imports/configs against the sealed snapshot, not merely copies.
    required={r:h for r,h in lock['files'].items() if r.startswith('src/simshift_q/') or r in ('configs/pilot.yaml','scripts/run_v16_optical_pilot.py','scripts/run_v16_topology_pilot.py','scripts/run_v16_topology_dataset.py','scripts/run_v16_graph_forecast.py','scripts/freeze_v16_reference.py')}
    for r,h in required.items():
        if sha(root/r)!=h:raise ValueError('Live frozen source differs: '+r)
    dev=F.read(snap/F.D2/'plan.json');validate_design(families(),dev['families']);validate_design(families(True),dev['families'],True)
    return dict(role=ROLE,reference_lock_sha256=REFERENCE,development_plan_sha256=F.PLAN,development_complete_sha256=F.COMPLETE,simulator_version=dev['simulator_version'],frozen_selection=lock['selection'],source_sha256={**required,**{r:sha(root/r) for r in SOURCES}})

def config(root,f,seed,case):
    g=GRAPHS[f['topology']];cfg=config_for(root,seed);cfg['experiment_name']=f'v17a_{f["family"]}_{case}'
    m=f['request_memory'];cfg['simulation'].update(topology=f['topology'],memory_sizes={f'r{i}':max(8,m) if i in (g.source,g.destination) else max(16,2*m) for i in range(1,g.n+1)},audit_expirations=False,classical_delay_ms=f['delay_ms'],coherence_time_s=f['coherence_s'],request_memory_size=m,quantum_link_length_km=f['link_km'])
    check_config(cfg,g,Fault(f['start_ms'],f['end_ms'],CASES[case]));return cfg

def make_plan(root,meta,smoke=False):
    fs=families(smoke)
    return dict(**meta,smoke=smoke,families=fs,cases=CASES,graphs={n:g.metadata() for n,g in GRAPHS.items()},configs=[config(root,f,s,c) for f in fs for s in f['seeds'] for c in CASES],observation_bin_ms=5,history_bins=16,horizon_bins=5,origins=[16,45],future_intervention_known=False,primary_cohort=PRIMARY,primary_topologies=list(NOVEL),never_previously_evaluated=['branch5','chorded_ring5'],primary_physical_groups=20,design_seed=17031,retain_all_runs=True,smoke_excluded=True,scoring_in_v17b_only=True,no_refit=True,no_threshold_retuning=True,secondary_subgroups=['each topology','previously examined training-excluded vs new topology types','in_range','physical_shift'],no_outcome_based_replacement=True)

def seal(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);p=make_plan(root,audit(root),smoke)
    if dest.exists():raise FileExistsError('Plan already exists; use generate or verify')
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v17a_plan_',dir=dest.parent))
    try:
        json_write(tmp/'plan.json',p);json_write(tmp/'lock.json',dict(role=ROLE,plan_sha256=sha(tmp/'plan.json')));(tmp/'families').mkdir()
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V17-A PLAN SEALED:',sha(dest/'plan.json'),'families:',len(p['families']))

def load_plan(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);p=F.read(dest/'plan.json');h=sha(dest/'plan.json')
    if F.read(dest/'lock.json')!=dict(role=ROLE,plan_sha256=h) or p!=make_plan(root,audit(root),smoke):raise ValueError('Plan or source provenance changed')
    return dest,p,h

def check_family(path,f,plan_sha):
    p=F.read(path/'provenance.json');expected={'metrics.csv'}|{f'{s}_{c}.{ext}' for s in f['seeds'] for c in CASES for ext in ('csv','json')}
    if p['role']!=ROLE or p['plan_sha256']!=plan_sha or p['family']!=f or p['runs']!=12 or set(p['output_sha256'])!=expected:raise ValueError(f'Family provenance differs: {path}')
    if {x.name for x in path.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Unexpected family inventory')
    for rel,h in p['output_sha256'].items():
        if sha(path/rel)!=h:raise ValueError(f'Corrupted family output: {path/rel}')
    return p


def generate_family(root,dest,f,plan_sha,runner=run_graph):
    target=dest/'families'/f['family']
    if target.exists():check_family(target,f,plan_sha);return
    stage=Path(tempfile.mkdtemp(prefix='.v17a_',dir=dest))
    try:
        rows=[]
        for seed in f['seeds']:
            for case,db in CASES.items():
                cfg=config(root,f,seed,case);g=GRAPHS[f['topology']];iv=Fault(f['start_ms'],f['end_ms'],db)
                trace,m=runner(copy.deepcopy(cfg),g,iv);D.D1.check_run(trace,m,cfg,g,iv)
                if m['seed']!=seed or m['run_id']!=trace.run_id.iloc[0]:raise ValueError('Run identity mismatch')
                st=D.stats(trace,f)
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


def finalize(dest,plan,h):
    if (dest/'complete.json').exists():return verify_complete(dest,plan,h)
    ledger={}
    for f in plan['families']:
        d=dest/'families'/f['family'];check_family(d,f,h);ledger[f['family']]=sha(d/'provenance.json')
    # Report inventory only, do not surface final outcome diagnostics before V17-B.
    text=('# V17-A — independent confirmation inventory\n\n'+f"Smoke: {plan['smoke']}\n\nRuns: {12*len(ledger)}; graph families: {len(ledger)}; physical settings: {len({f['physical_id'] for f in plan['families']})}.\n\n"+'All planned runs retained. No forecasts, model fitting or outcome-based selection. Per-family trace and metric files are sealed; do not inspect outcomes before frozen evaluation.\n')
    (dest/'REPORT.md').write_bytes(text.encode());json_write(dest/'complete.json',dict(role=ROLE,plan_sha256=h,smoke=plan['smoke'],families=ledger,runs=12*len(ledger),summary_sha256={'REPORT.md':sha(dest/'REPORT.md')}))
    return verify_complete(dest,plan,h)

def verify_complete(dest,plan,h):
    p=F.read(dest/'complete.json');fs=plan['families'];ids={f['family'] for f in fs}
    if set(x.name for x in dest.iterdir())!={'plan.json','lock.json','families','complete.json','REPORT.md'} or p['role']!=ROLE or p['plan_sha256']!=h or p['smoke']!=plan['smoke'] or p['runs']!=12*len(fs) or set(p['families'])!=ids or {d.name for d in (dest/'families').iterdir()}!=ids or p['summary_sha256']!={'REPORT.md':sha(dest/'REPORT.md')}:raise ValueError('Completion inventory differs')
    for f in fs:
        d=dest/'families'/f['family'];check_family(d,f,h)
        if sha(d/'provenance.json')!=p['families'][f['family']]:raise ValueError('Family ledger differs')
    print('V17-A VERIFIED:',p['runs'],'runs;',len(fs),'families; smoke:',plan['smoke'])
    print('Plan SHA256:',h,'Completion SHA256:',sha(dest/'complete.json'))
    return p

def generate(root,smoke=False,max_families=None,runner=run_graph):
    # Full plan must exist before smoke; smoke data never enter confirmation.
    load_plan(root,False)
    if smoke and not (root/SMOKE).exists():seal(root,True)
    if not smoke:
        sd,sp,sh=load_plan(root,True);verify_complete(sd,sp,sh)
    dest,p,h=load_plan(root,smoke)
    if (dest/'complete.json').exists():return verify_complete(dest,p,h)
    done=0
    for f in p['families']:
        path=dest/'families'/f['family']
        if path.exists():check_family(path,f,h);continue
        if max_families is not None and done>=max_families:break
        generate_family(root,dest,f,h,runner);done+=1;print('Completed',f['family'],f['cohort'],flush=True)
    if all((dest/'families'/f['family']).exists() for f in p['families']):
        if load_plan(root,smoke)[2]!=h:raise ValueError('Plan changed during generation')
        return finalize(dest,p,h)
    print('Partial generation saved; rerun generate to resume.')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('audit','plan','smoke','generate','verify'));parser.add_argument('--max-families',type=int);a=parser.parse_args()
    if a.max_families is not None and (a.stage!='generate' or a.max_families<1):parser.error('--max-families only for generate, positive integer')
    if a.stage=='audit':audit(ROOT);print('V17-A AUDIT PASSED');return
    if a.stage=='plan':seal(ROOT);return
    if a.stage=='verify':
        d,p,h=load_plan(ROOT);verify_complete(d,p,h);return
    generate(ROOT,a.stage=='smoke',a.max_families)
if __name__=='__main__':main()
