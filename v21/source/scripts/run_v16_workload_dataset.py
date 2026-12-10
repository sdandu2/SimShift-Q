"""V16-B2: sealed, resumable workload-only development dataset."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import shutil
import tempfile
import pandas as pd
import run_v16_dynamic_dataset as A
import run_v16_workload_pilot as B
from run_v16_optical_pilot import sha, json_write, PS_PER_MS
from simshift_q.simulation.v16_workload_pilot import Workload, run_workload, validate_workload_trace

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('data/v16_workload_development')
SMOKE=Path('data/v16_workload_smoke')
ROLE='V16B2_WORKLOAD_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_workload_dataset.py','docs/V16B2_WORKLOAD_DATASET.md')
PINS={'scripts/run_v16_workload_pilot.py':'c37d9250e1f70a7514d69783f2acf869baac2204a763d2f01a54e676bae3d46d',
      'src/simshift_q/simulation/v16_workload_pilot.py':'482657705baa1f069bfa057da2fcf99453c3ed2d9760eb0dd9d432328887983f',
      'docs/V16B1_WORKLOAD_PILOT.md':'058509fac0a8eb4f0389ef0339398dc96781af170821aa5cfb542e1e6bb88d3b'}
A2_PLAN='b989c6dd8826d8978967d60ea970a92187f12147406aefe949ddec22de5c68c6'
CASES=('sham','light','full_spare','overcapacity')
read=A.read

def families():
    out=[]
    for i,a in enumerate(A.families()):
        p=a['request_memory']; spare=(2,4,6)[i%3]
        out.append(dict(family=f'w{i:03d}',base_family=a['family'],cohort=a['cohort'],link_km=a['link_km'],delay_ms=a['delay_ms'],coherence_s=a['coherence_s'],request_memory=p,
                        memory_sizes={'r1':8,'r2':max(16,2*p+spare),'r3':p+spare},spare=spare,submit_ms=a['start_ms']-20,start_ms=a['start_ms'],end_ms=a['end_ms'],seeds=[90000+30*i+5*j for j in range(3)]))
    return out

def workload(f,case):
    spare=f['spare']; n={'sham':0,'light':spare//2,'full_spare':spare,'overcapacity':spare+1}[case]
    return Workload(n,f['submit_ms'],f['start_ms'],f['end_ms'])

def config(root,f,seed,case):
    c=B.config(root,seed,case);c['experiment_name']=f'v16b2_{f["family"]}_{case}'
    c['simulation'].update(classical_delay_ms=f['delay_ms'],coherence_time_s=f['coherence_s'],quantum_link_length_km=f['link_km'],request_memory_size=f['request_memory'],memory_sizes=dict(f['memory_sizes']))
    workload(f,case).validate(c['simulation']);return c

def audit(root):
    if {r:sha(root/r) for r in PINS}!=PINS:raise ValueError('B1 sources changed')
    B.verify(root)
    dest=root/A.BASE
    if sha(dest/'plan.json')!=A2_PLAN:raise ValueError('A2 plan changed')
    p=read(dest/'plan.json')
    if p['families']!=A.families():raise ValueError('A2 family assignment changed')
    return dict(role=ROLE,simulator_version='1.3.1',reference_lock_sha256=B.audit(root)['reference_lock_sha256'],
                a2_plan_sha256=A2_PLAN,a2_complete_sha256=sha(dest/'complete.json'),b1_provenance_sha256=sha(B.destination(root,False)/'provenance.json'),
                source_sha256={**PINS,**{r:sha(root/r) for r in (*SOURCES,A.SCRIPT)}})

def plan(root,meta,smoke=False):
    fs=families()[:1] if smoke else families()
    return dict(**meta,smoke=smoke,families=fs,cases=list(CASES),observation_bin_ms=5,configs=[config(root,f,s,c) for f in fs for s in f['seeds'] for c in CASES],
                future_competing_request_known=False,primary_schedule_known=True)

def seal(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);p=plan(root,audit(root),smoke)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16b2_plan_',dir=dest.parent))
    try:
        json_write(tmp/'plan.json',p);json_write(tmp/'lock.json',dict(role=ROLE,plan_sha256=sha(tmp/'plan.json')));(tmp/'families').mkdir();tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V16-B2 PLAN SEALED:',sha(dest/'plan.json'),'families:',len(p['families']))

def load(root,smoke=False):
    dest=root/(SMOKE if smoke else BASE);p=read(dest/'plan.json');h=sha(dest/'plan.json')
    if read(dest/'lock.json')!=dict(role=ROLE,plan_sha256=h) or p!=plan(root,audit(root),smoke):raise ValueError('Plan or provenance changed')
    return dest,p,h

def phases(f):
    a,b,c=(f[k] for k in ('submit_ms','start_ms','end_ms'))
    return {'pre_submission':(a-25,a),'reservation_setup':(a,b),'overlap':(b,c),'post_overlap':(c,c+50)}

def stats(t,f):
    out={}
    for name,(a,b) in phases(f).items():
        d=t[(t.time_bin_start_ps>=a*PS_PER_MS)&(t.time_bin_end_ps<=b*PS_PER_MS)]
        if len(d)!=(b-a)//5:raise ValueError('Missing phase bins')
        x,y=d.new_delivered_pairs,d.competing_new_pairs
        out[name]=dict(primary_mean=float(x.mean()),competing_mean=float(y.mean()),total_mean=float((x+y).mean()),primary_zero_fraction=float(x.eq(0).mean()),competing_zero_fraction=float(y.eq(0).mean()))
    return out

def prefix(a,b,f):
    def part(x):return x.loc[x.time_bin_end_ps<=f['submit_ms']*PS_PER_MS].drop(columns=['run_id',*B.EXTRA]).reset_index(drop=True)
    pd.testing.assert_frame_equal(part(a),part(b),check_exact=True)

def validate(t,m,c,w):
    validate_workload_trace(t,c['simulation'],w,m['competing_status'])
    from dataclasses import asdict
    if m['config']!=c or m['workload']!=asdict(w) or m['seed']!=c['random_seed'] or m['simulator_version']!='1.3.1':raise ValueError('Run metadata mismatch')
    if m['primary_pairs']!=int(t.new_delivered_pairs.sum()) or m['competing_pairs']!=int(t.competing_new_pairs.sum()):raise ValueError('Delivery totals mismatch')
    ev=m['competing_events'];status=m['competing_status'];start=w.submit_ms*PS_PER_MS
    if not ev or ev[0]!=dict(kind='submit' if w.memories else 'sham',time_ps=start):raise ValueError('Submission mismatch')
    if w.memories:
        if len(ev)!=2 or status not in ('approved','rejected') or ev[1]['kind']!=status or not start<=ev[1]['time_ps']<w.start_ms*PS_PER_MS:raise ValueError('Admission response mismatch')
        return (ev[1]['time_ps']-start)/PS_PER_MS
    if len(ev)!=1 or status!='sham':raise ValueError('Sham response mismatch')
    return None

def check_family(path,f,h):
    p=read(path/'provenance.json');expected={'metrics.csv'}|{f'{s}_{c}.{e}' for s in f['seeds'] for c in CASES for e in ('csv','json')}
    if p['role']!=ROLE or p['plan_sha256']!=h or p['family']!=f or p['runs']!=12 or set(p['output_sha256'])!=expected or {x.name for x in path.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Family inventory/provenance mismatch')
    for rel,digest in p['output_sha256'].items():
        if sha(path/rel)!=digest:raise ValueError('Corrupted family output: '+rel)
    return p

def generate_family(root,dest,f,h,runner=run_workload):
    target=dest/'families'/f['family']
    if target.exists():check_family(target,f,h);return
    stage=Path(tempfile.mkdtemp(prefix='.v16b2_',dir=dest))
    try:
        rows=[]
        for s in f['seeds']:
            for case in CASES:
                c=config(root,f,s,case);w=workload(f,case);t,m=runner(copy.deepcopy(c),w);delay=validate(t,m,c,w);st=stats(t,f)
                if case=='sham':control=t;baseline=st
                else:prefix(control,t,f)
                stem=f'{s}_{case}';t.to_csv(stage/f'{stem}.csv',index=False,lineterminator='\n');json_write(stage/f'{stem}.json',m)
                for phase,v in st.items():rows.append(dict(family=f['family'],base_family=f['base_family'],cohort=f['cohort'],seed=s,case=case,phase=phase,requested_competing_memories=w.memories,spare=f['spare'],primary_approved=m['primary_approved'],competing_status=m['competing_status'],response_ms=delay,**v,paired_primary_change=v['primary_mean']-baseline[phase]['primary_mean'],paired_total_change=v['total_mean']-baseline[phase]['total_mean']))
        pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False,lineterminator='\n');json_write(stage/'provenance.json',dict(role=ROLE,plan_sha256=h,family=f,runs=12,output_sha256={p.name:sha(p) for p in stage.iterdir()}));check_family(stage,f,h)
        if target.exists():raise FileExistsError(target)
        stage.rename(target)
    finally:
        if stage.exists():shutil.rmtree(stage)

def verify_complete(dest,p,h):
    m=read(dest/'complete.json');ids={f['family'] for f in p['families']}
    if m['role']!=ROLE or m['plan_sha256']!=h or m['runs']!=12*len(ids) or set(m['families'])!=ids or {d.name for d in (dest/'families').iterdir()}!=ids or set(m['summary_sha256'])!={'phase_metrics.csv','admission.csv','REPORT.md'}:raise ValueError('Completion inventory mismatch')
    for f in p['families']:
        d=dest/'families'/f['family'];check_family(d,f,h)
        if sha(d/'provenance.json')!=m['families'][f['family']]:raise ValueError('Family digest changed')
    for rel,v in m['summary_sha256'].items():
        if sha(dest/rel)!=v:raise ValueError('Summary corrupted')
    print('V16-B2 VERIFIED:',m['runs'],'runs;',len(ids),'families; development only')

def finalize(dest,p,h):
    if (dest/'complete.json').exists():return verify_complete(dest,p,h)
    rows=[];ledger={}
    for f in p['families']:
        d=dest/'families'/f['family'];check_family(d,f,h);ledger[f['family']]=sha(d/'provenance.json');rows.append(pd.read_csv(d/'metrics.csv'))
    t=pd.concat(rows,ignore_index=True);runs=t.drop_duplicates(['family','seed','case']);ad=runs.groupby(['cohort','case','primary_approved','competing_status'],dropna=False).size().rename('runs').reset_index()
    cols=['primary_mean','competing_mean','total_mean','primary_zero_fraction','paired_primary_change','paired_total_change']
    summary=t.groupby(['cohort','case','phase'],sort=False)[cols].mean().reset_index()
    # Paired changes are unconditional on admission; retain rejected requests.
    t.to_csv(dest/'phase_metrics.csv',index=False,lineterminator='\n');ad.to_csv(dest/'admission.csv',index=False,lineterminator='\n')
    response=runs[runs.case!='sham'].groupby(['cohort','case','competing_status']).response_ms.agg(['count','mean','max']).reset_index()
    report=f'# V16-B2 — workload-only development dataset\n\nRuns: {len(runs)}; families: {len(ledger)}. All admission outcomes retained. Same physical family assignments as A2; fresh seeds, varied capacities. No optical interventions, fitting or held-out evaluation. Total service counts are not hop-weighted; reservation response time is not delivery latency or queueing delay. Phase means equally weight runs.\n\nAdmission outcomes:\n'+ad.to_string(index=False)+'\n\nReservation response (ms):\n'+response.to_string(index=False)+'\n\nPhase means (pairs per bin):\n'+summary.to_string(index=False)+'\n'
    (dest/'REPORT.md').write_bytes(report.encode());json_write(dest/'complete.json',dict(role=ROLE,plan_sha256=h,families=ledger,runs=len(runs),summary_sha256={n:sha(dest/n) for n in ('phase_metrics.csv','admission.csv','REPORT.md')}));print(report);verify_complete(dest,p,h)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['plan','smoke','generate','verify']);parser.add_argument('--max-families',type=int);a=parser.parse_args()
    if a.max_families is not None and (a.stage!='generate' or a.max_families<1):parser.error('--max-families only for generate, positive integer')
    if a.stage=='plan':seal(ROOT);return
    smoke=a.stage=='smoke'
    if smoke and not (ROOT/SMOKE).exists():seal(ROOT,True)
    dest,p,h=load(ROOT,smoke)
    if a.stage=='verify' or (dest/'complete.json').exists():verify_complete(dest,p,h);return
    done=0
    for f in p['families']:
        path=dest/'families'/f['family']
        if path.exists():check_family(path,f,h);continue
        if a.max_families is not None and done>=a.max_families:break
        generate_family(ROOT,dest,f,h);done+=1;print('Completed',f['family'],f['cohort'],flush=True)
    if all((dest/'families'/f['family']).exists() for f in p['families']):
        if load(ROOT,smoke)[2]!=h:raise ValueError('Plan changed during generation')
        finalize(dest,p,h)
    else:print('Partial generation saved; rerun generate to resume.')
if __name__=='__main__':main()
