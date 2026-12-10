"""V16-B1 matched competing reservation feasibility pilot (development only)."""
from __future__ import annotations
import argparse, copy, json, tempfile, shutil
from pathlib import Path
import pandas as pd
from run_v16_optical_pilot import config_for, sha, json_write
from simshift_q.simulation.sequence_runner import run_three_node_pilot
from simshift_q.simulation.v16_workload_pilot import Workload, run_workload, validate_workload_trace, PS_PER_MS

ROOT=Path(__file__).resolve().parents[1]
ROLE='V16B1_WORKLOAD_FEASIBILITY_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_workload_pilot.py','src/simshift_q/simulation/v16_workload_pilot.py','docs/V16B1_WORKLOAD_PILOT.md')
SEEDS=(82001,82002,82003)
CASES={'sham':0,'competing_2':2,'competing_4':4,'overcapacity_5':5}
PHASES={'pre_submission':(60,85),'reservation_setup':(85,105),'overlap':(105,155),'post_overlap':(155,205)}
EXTRA=['competing_cumulative_pairs','competing_new_pairs','competing_status']

def audit(root):
    import run_v16_dynamic_adaptation as A
    import review_v16_adaptation as R
    _,_,meta=A.audit(root)
    a4=root/R.SOURCE; a5=root/R.OUT
    p=R.verified(a4);q=R.verified(a5)
    if any(p.get(k)!=v for k,v in meta.items()) or p.get('smoke') is not False or p.get('validation_windows')!=5760:raise ValueError('A4 provenance differs')
    if q.get('role')!='V16A5_DEVELOPMENT_ONLY' or q.get('a4_provenance_sha256')!=sha(a4/'provenance.json') or q.get('script_sha256')!=sha(root/'scripts/review_v16_adaptation.py'):raise ValueError('A5 provenance differs')
    return dict(role=ROLE,reference_lock_sha256=meta['reference_lock_sha256'],a4_provenance_sha256=sha(a4/'provenance.json'),a5_provenance_sha256=sha(a5/'provenance.json'),source_sha256={r:sha(root/r) for r in SOURCES},simulator_version='1.3.1')

def config(root,seed,case):
    c=config_for(root,seed);c['experiment_name']=f'v16b1_{case}';c['simulation'].update(request_memory_size=4,audit_expirations=False)
    return c

def compare_prefix(a,b):
    def prefix(x):return x.loc[x.time_bin_end_ps<=85*PS_PER_MS].drop(columns=['run_id',*EXTRA]).reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix(a),prefix(b),check_exact=True)

def metrics(trace):
    rows={}
    for phase,(a,b) in PHASES.items():
        t=trace[(trace.time_bin_start_ps>=a*PS_PER_MS)&(trace.time_bin_end_ps<=b*PS_PER_MS)]
        if len(t)!=(b-a)//5:raise ValueError('Missing bins')
        rows[phase]=dict(primary_mean=float(t.new_delivered_pairs.mean()),competing_mean=float(t.competing_new_pairs.mean()),total_mean=float((t.new_delivered_pairs+t.competing_new_pairs).mean()),primary_zero_fraction=float(t.new_delivered_pairs.eq(0).mean()))
    return rows

def summarize(rows):
    return pd.DataFrame(rows).groupby(['case','competing_status','phase'],sort=False)[['primary_mean','competing_mean','total_mean','primary_zero_fraction','paired_primary_change']].mean().reset_index()

def destination(root,smoke):return root/'results/benchmarks'/('v16_workload_pilot_smoke' if smoke else 'v16_workload_pilot_development')

def verify(root,smoke=False):
    dest=destination(root,smoke);p=json.loads((dest/'provenance.json').read_text());m=audit(root)
    seeds=SEEDS[:1] if smoke else SEEDS
    if any(p.get(k)!=v for k,v in m.items()) or p.get('smoke')!=smoke or p.get('runs')!=len(seeds)*len(CASES):raise ValueError('Provenance mismatch')
    expected={'plan.json','phase_metrics.csv','REPORT.md'}|{f'traces/{s}_{c}.{ext}' for s in seeds for c in CASES for ext in ('csv','json')}
    ledger=p['output_sha256'];actual={f.relative_to(dest).as_posix() for f in dest.rglob('*') if f.is_file()}-{'provenance.json'}
    if set(ledger)!=expected or actual!=expected:raise ValueError('Inventory mismatch')
    for rel,h in ledger.items():
        if sha(dest/rel)!=h:raise ValueError('Output changed: '+rel)
    print(f'V16-B1 VERIFIED: {p["runs"]} runs; {len(ledger)} files; development only')

def run(root,smoke=False):
    m=audit(root);dest=destination(root,smoke);seeds=SEEDS[:1] if smoke else SEEDS
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v16b1_',dir=dest.parent))
    try:
        (stage/'traces').mkdir();json_write(stage/'plan.json',dict(**m,smoke=smoke,seeds=list(seeds),cases=CASES,phases=PHASES,configs=[config(root,s,c) for s in seeds for c in CASES]));rows=[]
        for seed in seeds:
            control=None;baseline=None
            for case,n in CASES.items():
                cfg=config(root,seed,case);w=Workload(n);t,info=run_workload(cfg,w)
                if info['simulator_version']!='1.3.1':raise ValueError('Simulator version differs')
                validate_workload_trace(t,cfg['simulation'],w,info['competing_status'])
                if case=='sham':
                    control=t;baseline=metrics(t)
                    if smoke:
                        old,_=run_three_node_pilot(copy.deepcopy(cfg));pd.testing.assert_frame_equal(old,t.drop(columns=EXTRA),check_exact=True);print('Original sham replay passed')
                else:compare_prefix(control,t)
                # No rejection or zero-throughput case is discarded. Admission is an outcome.
                for phase,v in metrics(t).items():rows.append(dict(seed=seed,case=case,requested_competing_memories=n,primary_approved=info['primary_approved'],competing_status=info['competing_status'],phase=phase,**v,paired_primary_change=v['primary_mean']-baseline[phase]['primary_mean']))
                stem=f'{seed}_{case}';t.to_csv(stage/'traces'/f'{stem}.csv',index=False,lineterminator='\n');json_write(stage/'traces'/f'{stem}.json',info)
                print(seed,case,info['competing_status'],'primary:',info['primary_pairs'],'competing:',info['competing_pairs'],flush=True)
        table=pd.DataFrame(rows);table.to_csv(stage/'phase_metrics.csv',index=False,lineterminator='\n');summary=summarize(rows)
        admission=table.drop_duplicates(['seed','case'])[['seed','case','primary_approved','competing_status']]
        report='# V16-B1 — competing reservation feasibility, development only\n\nNo optical intervention, fitting or forecasting. Matched seeds, one physical configuration. All admitted and rejected cases retained. Primary throughput and competing throughput are initiator counters, total is their sum (not hop-weighted). Competition does not necessarily reduce primary throughput. Pre-submission traces matched. Admission and service are distinct; phase aggregates do not establish queueing or event-level latency.\n\nAdmission outcomes:\n'+admission.to_string(index=False)+'\n\nPhase means (pairs per 5-ms bin):\n'+summary.to_string(index=False)+'\n'
        (stage/'REPORT.md').write_bytes(report.encode())
        if audit(root)!=m:raise ValueError('Upstream reference changed during pilot')
        ledger={f.relative_to(stage).as_posix():sha(f) for f in stage.rglob('*') if f.is_file()};json_write(stage/'provenance.json',dict(**m,smoke=smoke,runs=len(seeds)*len(CASES),output_sha256=ledger))
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest);print(report);print('Saved:',dest)
    finally:
        if stage.exists():shutil.rmtree(stage)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','pilot','verify']);a=p.parse_args()
    if a.stage=='audit':print(json.dumps(audit(ROOT),indent=2))
    elif a.stage=='verify':verify(ROOT)
    else:run(ROOT,a.stage=='smoke');verify(ROOT,a.stage=='smoke')
if __name__=='__main__':main()
