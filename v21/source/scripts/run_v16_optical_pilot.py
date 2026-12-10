"""V16-A1: paired optical attenuation feasibility experiment (development only)."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import runpy
import shutil
import tempfile

import pandas as pd
import yaml
from simshift_q.simulation.sequence_runner import run_three_node_pilot
from simshift_q.simulation.v16_optical_pilot import OpticalIntervention, run_dynamic_pilot, PS_PER_MS

ROOT=Path(__file__).resolve().parents[1]
REF=Path('results/benchmarks/v15_reference_frozen')
LOCK='309ee75f840e9a6522584d0abca071ca8215e77612c44025546d3c561a619627'
ROLE='V16A1_FEASIBILITY_DEVELOPMENT_ONLY'
SEEDS=(62001,62002,62003)
CASES={'sham':0.,'moderate_3db':3.,'severe_20db':20.,'near_blackout_120db':120.}
PHASES={'pre':(80,105),'degradation':(105,155),'recovery':(155,205)}
MODULE='src/simshift_q/simulation/v16_optical_pilot.py'
SCRIPT='scripts/run_v16_optical_pilot.py'
PROTOCOL='docs/V16A1_OPTICAL_PILOT.md'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def json_write(p,x):
    Path(p).write_bytes((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())


def audit(root):
    if sha(root/REF/'lock.json')!=LOCK:
        raise ValueError('V15 reference differs from reviewed lock')
    api=runpy.run_path(str(root/'scripts/freeze_v15_reference.py'))
    lock=api['verify'](root)
    if len(lock['files'])!=263:raise ValueError('Unexpected reference inventory')
    for rel in ('src/simshift_q/simulation/sequence_runner.py','src/simshift_q/simulation/trace_export.py','configs/pilot.yaml'):
        if sha(root/rel)!=lock['files'][rel]:raise ValueError(f'Live original differs: {rel}')
    if version('sequence')!='1.3.1':raise ValueError('Pilot is pinned to SeQUeNCe 1.3.1')
    return dict(role=ROLE,reference_lock_sha256=LOCK,source_sha256={r:sha(root/r) for r in (MODULE,SCRIPT,PROTOCOL)},simulator_version=version('sequence'))


def config_for(root,seed):
    cfg=yaml.safe_load((root/'configs/pilot.yaml').read_text(encoding='utf-8'))
    cfg.update(experiment_name='v16a1_optical',random_seed=seed)
    cfg['simulation'].update(duration_ms=250,time_bin_ms=5,request_start_ms=20,request_end_ms=230,
                             classical_delay_ms=.1,coherence_time_s=.01,request_memory_size=6,
                             quantum_link_length_km=1.,audit_expirations=True)
    return cfg


def compare_prefix(a,b,end_ms=105):
    def part(df):return df.loc[df.time_bin_end_ps<=end_ms*PS_PER_MS].drop(columns=['run_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(part(a),part(b),check_exact=True)


def phase_summary(df):
    rows={}
    for phase,(start,end) in PHASES.items():
        d=df[(df.time_bin_start_ps>=start*PS_PER_MS)&(df.time_bin_end_ps<=end*PS_PER_MS)]
        if len(d)!=(end-start)//5:raise ValueError('Missing phase bins')
        y=d.new_delivered_pairs
        rows[phase]=dict(bins=len(d),pairs=int(y.sum()),mean_pairs=float(y.mean()),zero_bin_fraction=float(y.eq(0).mean()))
    return rows


def run(root,smoke):
    meta=audit(root); seeds=SEEDS[:1] if smoke else SEEDS
    dest=root/'results/benchmarks'/('v16_optical_pilot_smoke' if smoke else 'v16_optical_pilot_development')
    if dest.exists():raise FileExistsError(f'{dest} exists; use verify or preserve separately')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v16a1_',dir=dest.parent))
    try:
        (stage/'traces').mkdir(); plan=dict(**meta,smoke=smoke,seeds=list(seeds),cases=CASES,phases_ms=PHASES,
            configs=[config_for(root,s) for s in seeds],intervention=dict(start_ms=105,end_ms=155,channels=list(OpticalIntervention().channels)))
        json_write(stage/'plan.json',plan); rows=[]
        # Verify the additive adapter has not changed the baseline in the no-event case.
        if smoke:
            cfg=config_for(root,seeds[0]);a,_=run_three_node_pilot(copy.deepcopy(cfg)); b,_=run_dynamic_pilot(copy.deepcopy(cfg))
            pd.testing.assert_frame_equal(a,b,check_exact=True)
            print('Original no-event trace replay passed')
        for seed in seeds:
            control=None;control_stats=None
            for case,db in CASES.items():
                cfg=config_for(root,seed);cfg['experiment_name']+=f'_{case}'
                trace,m=run_dynamic_pilot(cfg,OpticalIntervention(extra_db=db))
                if not trace.request_approved_so_far.any():raise ValueError(f'Request rejected: {seed}/{case}')
                stats=phase_summary(trace)
                if case=='sham':
                    control=trace;control_stats=stats
                    if not stats['pre']['pairs']:raise ValueError(f'No pre-fault throughput for {seed}; inspect design before expansion')
                else:compare_prefix(control,trace)
                if m['total_delivered_pairs']!=int(trace.new_delivered_pairs.sum()):raise ValueError('Delivery totals differ')
                stem=f'{seed}_{case}';trace.to_csv(stage/'traces'/f'{stem}.csv',index=False,lineterminator='\n');json_write(stage/'traces'/f'{stem}.json',m)
                for phase,vals in stats.items():
                    rows.append(dict(seed=seed,case=case,extra_db_per_arm=db,phase=phase,**vals,
                        paired_mean_change=vals['mean_pairs']-control_stats[phase]['mean_pairs']))
                print(f'{seed} {case}: pre={stats["pre"]["pairs"]} degradation={stats["degradation"]["pairs"]} recovery={stats["recovery"]["pairs"]}',flush=True)
        table=pd.DataFrame(rows);table.to_csv(stage/'phase_metrics.csv',index=False,lineterminator='\n')
        summary=table.groupby(['case','phase'],sort=False)[['mean_pairs','zero_bin_fraction','paired_mean_change']].mean().reset_index()
        (stage/'REPORT.md').write_bytes(('# V16-A1 — optical intervention feasibility, development only\n\nThree-router matched sham controls; descriptive, no model fitting or forecasting. Near-blackout is 120 dB additional loss per affected optical arm, not forced delivery zeros.\n\n'+summary.to_string(index=False)+'\n').encode())
        if audit(root)!=meta:raise ValueError('Source or V15 reference changed during run')
        ledger={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
        json_write(stage/'provenance.json',dict(**meta,smoke=smoke,output_sha256=ledger,runs=len(seeds)*len(CASES)))
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
        print(summary.to_string(index=False));print('Saved:',dest)
    finally:
        if stage.exists():shutil.rmtree(stage)


def verify(root,smoke=False):
    meta=audit(root);dest=root/'results/benchmarks'/('v16_optical_pilot_smoke' if smoke else 'v16_optical_pilot_development')
    p=json.loads((dest/'provenance.json').read_text(encoding='utf-8'))
    if any(p[k]!=v for k,v in meta.items()) or p['smoke']!=smoke or p['runs']!=(4 if smoke else 12):raise ValueError('Pilot provenance differs')
    ledger=p['output_sha256'];actual={x.relative_to(dest).as_posix() for x in dest.rglob('*') if x.is_file()}-{'provenance.json'}
    if actual!=set(ledger) or not ledger:raise ValueError('Pilot inventory differs')
    for rel,h in ledger.items():
        if sha(dest/rel)!=h:raise ValueError(f'Pilot output hash differs: {rel}')
    print('V16-A1 VERIFIED:',p['runs'],'runs;',len(ledger),'files; development only')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','pilot','verify']);a=p.parse_args()
    if a.stage=='audit':
        print(json.dumps(audit(ROOT),indent=2));print('V16-A1 audit passed; no simulations')
    elif a.stage=='verify':verify(ROOT)
    else:run(ROOT,a.stage=='smoke')
if __name__=='__main__':main()
