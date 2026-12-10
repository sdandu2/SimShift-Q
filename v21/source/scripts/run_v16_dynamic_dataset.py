"""V16-A2: sealed family-disjoint dynamic development dataset; resumable by family."""
from __future__ import annotations
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import shutil
import tempfile

import pandas as pd
from run_v16_optical_pilot import (audit as audit_pilot, verify as verify_pilot,
    config_for, compare_prefix, sha, json_write, PS_PER_MS)
from simshift_q.simulation.v16_optical_pilot import OpticalIntervention, run_dynamic_pilot
from simshift_q.simulation.trace_export import validate_trace

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('data/v16_dynamic_development')
SMOKE=Path('data/v16_dynamic_smoke')
PILOT=Path('results/benchmarks/v16_optical_pilot_development/provenance.json')
ROLE='V16A2_DYNAMIC_DEVELOPMENT_ONLY'
SCRIPT='scripts/run_v16_dynamic_dataset.py'
DOC='docs/V16A2_DYNAMIC_DATASET.md'
CASES={'sham':0.,'moderate_3db':3.,'intermediate_8db':8.,'severe_20db':20.}
SEGMENTS=(('qc_r1_m1','qc_r2_m1'),('qc_r2_m2','qc_r3_m2'))
PINS={'src/simshift_q/simulation/v16_optical_pilot.py':'c27b73b910212891c3f38061c09b8f7dcc38f0ed09311d55e455f2c6597d700d',
      'scripts/run_v16_optical_pilot.py':'f1d4d458bb8208df56474763b75a37d3452b4b02325ef2149be7e949227d0d2c',
      'docs/V16A1_OPTICAL_PILOT.md':'55d67f5006a9c4df83de175da9415a496a36f1b412e88415bff64f10e635366a'}


def families():
    """Unique base network/timing tuples; no random seed shared across families."""
    rng=random.Random(31)
    def pool(lengths,delays,coherences):
        p=list(itertools.product(lengths,delays,coherences,(4,6,8),(85,105,125),(30,40,50),(0,1)))
        rng.shuffle(p);return p
    # Identical factor ranges for train/in-range, disjoint physical tuples for shift.
    normal=pool((.75,1.,1.5),(.1,.15,.2),(.01,.02,.04))
    shift=pool((2.,2.5),(.25,.3),(.006,.01,.02))
    # Choose distinct physical tuples, not merely distinct intervention times.
    def unique(p,n,seen):
        out=[]
        for item in p:
            if item[:4] in seen:continue
            seen.add(item[:4]);out.append(item)
            if len(out)==n:return out
        raise ValueError('Insufficient distinct physical configurations')
    seen=set();a=unique(normal,40,seen);b=unique(shift,8,seen)
    out=[]
    for i,(cohort,item) in enumerate([( 'train',v) for v in a[:32]]+ [('validation_in_range',v) for v in a[32:]]+ [('validation_shift',v) for v in b]):
        length,delay,coherence,memory,start,duration,seg=item
        out.append(dict(family=f'f{i:03d}',cohort=cohort,link_km=length,delay_ms=delay,coherence_s=coherence,request_memory=memory,
                        start_ms=start,end_ms=start+duration,channels=list(SEGMENTS[seg]),seeds=[70000+30*i+5*j for j in range(3)]))
    return out


def audit(root):
    a=audit_pilot(root)
    if a['source_sha256']!=PINS:raise ValueError('V16-A1 source differs from reviewed pilot')
    verify_pilot(root)
    return dict(role=ROLE,reference_lock_sha256=a['reference_lock_sha256'],pilot_provenance_sha256=sha(root/PILOT),
                simulator_version=a['simulator_version'],source_sha256={**PINS,**{r:sha(root/r) for r in (SCRIPT,DOC)}})


def config(root,f,seed,case):
    cfg=config_for(root,seed);cfg['experiment_name']=f'v16a2_{f["family"]}_{case}'
    cfg['simulation'].update(classical_delay_ms=f['delay_ms'],coherence_time_s=f['coherence_s'],
                             request_memory_size=f['request_memory'],quantum_link_length_km=f['link_km'])
    return cfg


def make_plan(root,meta,smoke=False):
    fs=families()[:1] if smoke else families()
    return dict(**meta,smoke=smoke,families=fs,cases=CASES,configs=[config(root,f,s,c) for f in fs for s in f['seeds'] for c in CASES],
                observation_bin_ms=5,history_bins=16,horizon_bins=5,proposed_origins=[16,45],
                future_intervention_known=False)


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def seal(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);plan=make_plan(root,audit(root),smoke)
    if dest.exists():raise FileExistsError(f'{dest} already exists; use generate or verify')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.v16a2_plan_',dir=dest.parent))
    try:
        json_write(tmp/'plan.json',plan);json_write(tmp/'lock.json',dict(role=ROLE,plan_sha256=sha(tmp/'plan.json')))
        (tmp/'families').mkdir();tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V16-A2 PLAN SEALED:',sha(dest/'plan.json'),'families:',len(plan['families']))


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


def generate_family(root,dest,f,plan_sha,runner=run_dynamic_pilot):
    target=dest/'families'/f['family']
    if target.exists():check_family(target,f,plan_sha);return
    stage=Path(tempfile.mkdtemp(prefix='.v16a2_',dir=dest))
    try:
        rows=[]
        for seed in f['seeds']:
            for case,db in CASES.items():
                cfg=config(root,f,seed,case);iv=OpticalIntervention(start_ms=f['start_ms'],end_ms=f['end_ms'],channels=tuple(f['channels']),extra_db=db)
                trace,m=runner(copy.deepcopy(cfg),iv);validate_trace(trace,50)
                if m['config']!=cfg or m['seed']!=seed or m['simulator_version']!='1.3.1' or m['total_delivered_pairs']!=int(trace.new_delivered_pairs.sum()):raise ValueError('Run metadata mismatch')
                expected=[('apply',iv.start_ms*PS_PER_MS),('restore',iv.end_ms*PS_PER_MS)]
                if [(v['phase'],v['time_ps']) for v in m['intervention_events']]!=expected:raise ValueError('Intervention timestamps differ')
                st=stats(trace,f)
                if case=='sham':control=trace;control_st=st
                else:compare_prefix(control,trace,f['start_ms'])
                stem=f'{seed}_{case}';trace.to_csv(stage/f'{stem}.csv',index=False,lineterminator='\n');json_write(stage/f'{stem}.json',m)
                for phase,v in st.items():rows.append(dict(family=f['family'],cohort=f['cohort'],seed=seed,case=case,phase=phase,**v,paired_mean_change=v['mean_pairs']-control_st[phase]['mean_pairs'],request_approved=bool(trace.request_approved_so_far.any()),sham_pre_pairs=control_st['pre']['pairs']))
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
    summary=table.groupby(['cohort','case','phase'],sort=False)[['mean_pairs','zero_bin_fraction','paired_mean_change']].mean().reset_index()
    table.to_csv(dest/'phase_metrics.csv',index=False,lineterminator='\n')
    # Retain rejected/zero sham runs; report the count rather than cherry-pick.
    runs=table.drop_duplicates(['family','seed','case']);shams=runs[runs.case=='sham']
    report=('# V16-A2 — dynamic development dataset\n\nNo model fitting or held-out testing. All runs retained.\n\n'+f'Runs: {len(runs)}; families: {len(ledger)}; rejected/unapproved runs: {int((~runs.request_approved).sum())}; sham runs with zero pre-phase deliveries: {int(shams.sham_pre_pairs.eq(0).sum())}.\n\n'+summary.to_string(index=False)+'\n')
    (dest/'REPORT.md').write_bytes(report.encode());json_write(dest/'complete.json',dict(role=ROLE,plan_sha256=plan_sha,families=ledger,runs=len(runs),summary_sha256={n:sha(dest/n) for n in ('phase_metrics.csv','REPORT.md')}))
    print(report);verify_complete(dest,plan,plan_sha)


def verify_complete(dest,plan,plan_sha):
    p=read(dest/'complete.json');fs=plan['families'];ids={f['family'] for f in fs}
    if p['role']!=ROLE or p['plan_sha256']!=plan_sha or p['runs']!=12*len(fs) or set(p['families'])!=ids or {d.name for d in (dest/'families').iterdir()}!=ids or set(p['summary_sha256'])!={'phase_metrics.csv','REPORT.md'}:raise ValueError('Completion inventory differs')
    for f in fs:
        d=dest/'families'/f['family'];check_family(d,f,plan_sha)
        if sha(d/'provenance.json')!=p['families'][f['family']]:raise ValueError('Family ledger differs')
    for rel,h in p['summary_sha256'].items():
        if sha(dest/rel)!=h:raise ValueError('Summary corrupted')
    print('V16-A2 VERIFIED:',p['runs'],'runs;',len(fs),'families; development only')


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
