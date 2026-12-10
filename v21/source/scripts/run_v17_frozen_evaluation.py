"""V17-B: one-shot independent evaluation of the sealed V16 reference. Never fits."""
from __future__ import annotations
import argparse, shutil, tempfile, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.exceptions import InconsistentVersionWarning
import run_v17_confirmation_dataset as A
import run_v16_graph_forecast as E
import freeze_v16_reference as F
ROOT=A.ROOT
OUT=Path('results/benchmarks/v17_frozen_confirmation')
ROLE='V17B_INDEPENDENT_FROZEN_CONFIRMATION'
PLAN='1997552b4e9c8a43d9d49f6ef0e83832dcdb51db727bf414408992153476c002'
COMPLETE='1e1ae30cbe4ee327a8791a5103356493b0b8191db49077c357c2b5724646b41f'
SMOKE_PLAN='be28041f188dddee771910054b581d3f7808d45db1e3dbe9322796983328039b'
SMOKE_COMPLETE='5afbb47bf657865f329279355f1db62d5f697f57649aca45540a63287b38ab5a'
SOURCES=('scripts/run_v17_frozen_evaluation.py','docs/V17B_FROZEN_EVALUATION.md','tests/test_v17_frozen_evaluation.py')
SEEDS=F.SEEDS; MODES=F.MODES
BASE=('last_value','rolling_16','zero','histgb_pooled')
PRIMARY='adjacency_free_guarded'
POINTS=BASE+tuple(m+s for m in MODES for s in ('','_median','_anchored','_guarded'))
QUANTS=('rolling_16',*MODES); RISKS=(*MODES,'histgb_pooled','train_prevalence')
GROUP=['cohort','topology','physical_id','family','run_id']

def audit(root,smoke=False):
    dest,plan,h=A.load_plan(root,smoke);A.verify_complete(dest,plan,h)
    ch=F.sha(dest/'complete.json')
    if (h,ch)!=((SMOKE_PLAN,SMOKE_COMPLETE) if smoke else (PLAN,COMPLETE)):raise ValueError('Independent dataset hashes differ')
    lock=F.verify(root);snap=root/F.DEST/'snapshot'
    if F.sha(root/F.DEST/'lock.json')!=A.REFERENCE or lock['selection']!=F.SELECTION:raise ValueError('Frozen reference mismatch')
    for r in ('scripts/run_v16_graph_forecast.py','scripts/run_v16_topology_dataset.py','scripts/run_v16_topology_pilot.py','scripts/run_v16_optical_pilot.py'):
        if F.sha(root/r)!=lock['files'][r]:raise ValueError('Frozen live source differs '+r)
    meta=dict(role=ROLE,smoke=smoke,reference_lock_sha256=A.REFERENCE,plan_sha256=h,complete_sha256=ch,selection=lock['selection'],risk_thresholds=lock['risk_thresholds'],source_sha256={r:F.sha(root/r) for r in SOURCES},training_seeds=list(SEEDS))
    return dest,plan,snap,meta

def collect(root,dest,plan):
    arrays=[[] for _ in range(6)];rows=[]
    for f in plan['families']:
        g=A.GRAPHS[f['topology']];folder=dest/'families'/f['family']
        for seed in f['seeds']:
            first=None
            for case,db in A.CASES.items():
                stem=f'{seed}_{case}';t=pd.read_csv(folder/f'{stem}.csv');m=F.read(folder/f'{stem}.json');c=A.config(root,f,seed,case)
                A.D.D1.check_run(t,m,c,g,A.Fault(f['start_ms'],f['end_ms'],db))
                if m['seed']!=seed or not t.run_id.eq(m['run_id']).all():raise ValueError('Run identity differs')
                v=E.windows(t,c,g)
                if first is None:first=v
                else:
                    pre=E.ORIGINS*5<=f['start_ms']
                    if any(not np.array_equal(a[pre],b[pre]) for a,b in zip(v[:5],first[:5])):raise ValueError('Pre-event features differ')
                for a,b in zip(arrays,v):a.append(b)
                for o in E.ORIGINS:
                    time=int(o)*5;end=time+25;start=f['start_ms'];stop=f['end_ms']
                    phase='onset_boundary' if time<=start<end else 'recovery_boundary' if time<=stop<end else 'pre' if end<=start else 'degraded' if time>start and end<=stop else 'recovered'
                    rows.append({k:f[k] for k in ('family','physical_id','topology','cohort')}|dict(seed=seed,case=case,run_id=m['run_id'],origin=int(o),phase=phase))
    info=pd.DataFrame(rows);d=tuple(np.concatenate(a) for a in arrays)+(info,)
    expected={'smoke':2520} if plan['smoke'] else {'confirmation_topology_shift':28800,'confirmation_in_range':4320,'confirmation_physical_shift':4320}
    if info.cohort.value_counts().to_dict()!=expected or info.run_id.nunique()!=len(plan['families'])*12 or info.duplicated(['run_id','origin']).any():raise ValueError('Window inventory differs')
    if not plan['smoke'] and not info[info.cohort.eq(A.PRIMARY)].groupby('physical_id').topology.agg(lambda t:set(t)==set(A.NOVEL)).all():raise ValueError('Primary matching differs')
    return d

def load_model(snap,seed,name):
    stage=F.STAGES['e1' if seed==31 else 'e2'][0];path=snap/F.BASE/stage/(f'{name}.pt' if seed==31 else f'{seed}_{name}.pt')
    ck=torch.load(path,map_location='cpu',weights_only=True);graph=name=='graph_transformer'
    if ck['graph']!=graph or (seed!=31 and ck.get('training_seed')!=seed):raise ValueError('Checkpoint identity')
    model=E.GraphTemporal(graph);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
    if sum(p.numel() for p in model.parameters())!=25957:raise ValueError('Parameter inventory')
    return model

def policies(median,last,rolling,history_mean):
    anchor=.5*(median+last);return anchor,np.where(history_mean[:,None]<=1.,rolling,anchor)

def classical(snap,d):
    stage=snap/F.BASE/F.STAGES['e1'][0]
    with warnings.catch_warnings():
        warnings.simplefilter('error',InconsistentVersionWarning)
        trees=joblib.load(stage/'histgb.joblib')
    prevalence=F.read(stage/'provenance.json')['training_prevalence'];x=E.flat(d)
    if len(trees['point'])!=5:raise ValueError('Tree inventory')
    point=np.stack([np.maximum(0,m.predict(x)) for m in trees['point']],axis=1)*d[4][...,0]
    risk=trees['risk'].predict_proba(x)[:,1] if trees['risk'] is not None else np.full(len(x),prevalence)
    return point,risk,np.full(len(x),prevalence)

def forecast(snap,d,seed,base,rollq,tree):
    points={**base,'histgb_pooled':tree[0]};quant={'rolling_16':rollq};risk={'histgb_pooled':tree[1],'train_prevalence':tree[2]}
    hist=(d[3][...,0]*E.SCALE).mean(1)
    for name in MODES:
        p,q,r=E.predict(load_model(snap,seed,name),d);E.validate(p,q,r,d)
        points[name]=p;points[name+'_median']=q[...,1];points[name+'_anchored'],points[name+'_guarded']=policies(q[...,1],base['last_value'],base['rolling_16'],hist)
        quant[name]=q;risk[name]=r
    return points,quant,risk

def strata(frame):
    for cohort,c in frame.groupby('cohort',sort=True):
        yield cohort,'all',c
        for t,x in c.groupby('topology',sort=True):yield cohort,t,x
        if cohort==A.PRIMARY:
            yield cohort,'previously_examined',c[c.topology.isin(('chain5','ring5'))]
            yield cohort,'entirely_new',c[c.topology.isin(('branch5','chorded_ring5'))]

def physical_table(frame,metrics,seed,kind):
    # Run means then family means then physical means. No weighting by overlapping windows.
    r=frame.groupby(['model',*GROUP],sort=True)[metrics].mean().reset_index()
    f=r.groupby(['model',*GROUP[:-1]],sort=True)[metrics].mean().reset_index();out=[]
    for cohort,label,t in strata(f):
        p=t.groupby(['model','physical_id'],sort=True)[metrics].mean().reset_index()
        p['cohort']=cohort;p['topology']=label;p['training_seed']=seed;p['kind']=kind
        out.append(p.melt(id_vars=['model','physical_id','cohort','topology','training_seed','kind'],value_vars=metrics,var_name='metric',value_name='value'))
    return pd.concat(out,ignore_index=True)

def bootstrap(g):
    g=np.asarray(g,float)
    if not len(g) or not np.isfinite(g).all():raise ValueError('Invalid paired settings')
    rng=np.random.default_rng(F.SELECTION['bootstrap_seed']);draw=g[rng.integers(len(g),size=(F.SELECTION['bootstrap_draws'],len(g)))].mean(1);lo,hi=np.quantile(draw,[.025,.975]);return dict(gain=float(g.mean()),ci_low=float(lo),ci_high=float(hi),physical_groups=len(g),wins=int((g>0).sum()))

def summaries(physical,smoke=False):
    keys=['kind','cohort','topology','metric','model','physical_id'];counts=physical.groupby(keys).training_seed.agg(lambda s:len(s)==3 and set(s)==set(SEEDS))
    if not counts.all():raise ValueError('Incomplete seed pairing')
    avg=physical.groupby(keys,sort=True).value.mean().reset_index();avg['training_seed']='mean_over_seeds'
    both=pd.concat([physical.assign(training_seed=physical.training_seed.astype(str)),avg],ignore_index=True)
    groups=['training_seed','kind','cohort','topology','metric'];summ=[];pairs=[]
    for tag,t in both.groupby(groups,sort=True):
        w=t.pivot(index='physical_id',columns='model',values='value');desc=dict(zip(groups,tag))
        expected_models=POINTS if desc['kind'].startswith('point') else QUANTS if desc['kind']=='quantile_active' else RISKS
        if w.isna().any().any() or set(w)!=set(expected_models):raise ValueError('Incomplete paired physical settings or models')
        for name in w:summ.append(dict(**desc,model=name,mean=float(w[name].mean()),physical_groups=len(w)))
        if desc['metric'] in ('bias','covered','width'):continue
        if desc['kind'].startswith('point'):
            comparisons=[(r,PRIMARY) for r in POINTS if r!=PRIMARY]+[('adjacency_free','graph_transformer')]
        elif desc['kind']=='quantile_active':comparisons=[('rolling_16',m) for m in MODES]+[('adjacency_free','graph_transformer')]
        else:comparisons=[(r,'graph_transformer') for r in RISKS if r!='graph_transformer']
        for ref,cand in comparisons:
            if ref in w and cand in w:pairs.append(dict(**desc,reference=ref,candidate=cand,**bootstrap(w[ref]-w[cand])))
    return pd.DataFrame(summ),pd.DataFrame(pairs),avg

def primary_result(pairs,summary,smoke):
    if smoke:return dict(status='SMOKE_ONLY_NO_CONFIRMATION_DECISION')
    f=pairs[(pairs.training_seed=='mean_over_seeds')&(pairs.kind=='point_active')&(pairs.cohort==A.PRIMARY)&(pairs.topology=='all')&(pairs.metric=='ae')&(pairs.reference=='last_value')&(pairs.candidate==PRIMARY)]
    if len(f)!=1 or int(f.iloc[0].physical_groups)!=20:raise ValueError('Primary endpoint inventory')
    v=f.iloc[0];s=summary[(summary.training_seed=='mean_over_seeds')&(summary.kind=='point_active')&(summary.cohort==A.PRIMARY)&(summary.topology=='all')&(summary.metric=='ae')].set_index('model')['mean'];baseline=float(s['last_value']);candidate=float(s[PRIMARY])
    if not np.isclose(baseline-candidate,v.gain,rtol=0,atol=1e-10):raise ValueError('Primary loss mismatch')
    return dict(status='CRITERION_MET' if v.ci_low>0 else 'CRITERION_NOT_MET',baseline_mae=baseline,candidate_mae=candidate,relative_gain_pct=100*float(v.gain)/baseline if baseline else None,gain=float(v.gain),ci_low=float(v.ci_low),ci_high=float(v.ci_high),physical_groups=20,wins=int(v.wins))

def risk_metrics(frame,seed,thresholds):
    rows=[]
    for name,t in frame[frame.eligible].groupby('model'):
        policies={'fixed_0p5':.5} if name not in MODES else {p:thresholds[f'{seed}/{name}/{p}'] for p in ('fixed_0p5','inrange_fpr_0.01','inrange_fpr_0.05')}
        for cohort,topo,c in strata(t):
            y=c.zero.to_numpy(bool);r=c.probability.to_numpy(float);pos=y.sum();neg=(~y).sum()
            for label,threshold in policies.items():
                alert=r>=threshold;tp=int((alert&y).sum());fp=int((alert&~y).sum());fn=int(pos)-tp;tn=int(neg)-fp
                rows.append(dict(training_seed=seed,cohort=cohort,topology=topo,model=name,policy=label,threshold=threshold,windows=len(y),positives=int(pos),tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=tp/pos if pos else np.nan,fpr=fp/neg if neg else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,ap=average_precision_score(y,r) if pos else np.nan,auroc=roc_auc_score(y,r) if pos and neg else np.nan,brier=float(c.brier.mean()),log_loss=float(c.log_loss.mean())))
    return pd.DataFrame(rows)

def output(root,smoke):return root/Path(str(OUT)+('_smoke' if smoke else ''))

def verify_archive(dest,meta):
    p=F.read(dest/'provenance.json');expected={f'{seed}_{kind}.csv.gz' for seed in SEEDS for kind in ('point','quantile','risk')}|{'physical_seed_losses.csv','physical_mean_losses.csv','summary.csv','paired.csv','risk_operating_points.csv','primary.json','REPORT.md'}
    if any(p.get(k)!=v for k,v in meta.items()) or set(p['output_sha256'])!=expected or {x.name for x in dest.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Confirmation output inventory/provenance')
    for r,h in p['output_sha256'].items():
        if F.sha(dest/r)!=h:raise ValueError('Confirmation output corruption '+r)
    return F.read(dest/'primary.json')

def evaluate(root,dest,plan,snap,meta):
    smoke=meta['smoke'];out=output(root,smoke)
    if out.exists():raise FileExistsError('Evaluation already exists; use verify')
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v17b_',dir=out.parent))
    try:
        d=collect(root,dest,plan);base,rollq=E.baselines(d);tree=classical(snap,d);phys=[];risk=[]
        for seed in SEEDS:
            points,quant,risks=forecast(snap,d,seed,base,rollq,tree);p,q,r=E.ledgers(d,points,quant,risks)
            for k,t in [('point',p),('quantile',q),('risk',r)]:
                t.to_csv(tmp/f'{seed}_{k}.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','compresslevel':3,'mtime':0})
            for kind,t,metrics in [('point_all',p,['ae','bias']),('point_active',p[p.active],['ae','bias']),('quantile_active',q[q.active],['interval_score','pinball','covered','width']),('risk_eligible',r[r.eligible],['brier','log_loss'])]:phys.append(physical_table(t,metrics,seed,kind))
            risk.append(risk_metrics(r,seed,meta['risk_thresholds']));del p,q,r,points,quant,risks
            print('Frozen seed evaluated:',seed,flush=True)
        physical=pd.concat(phys,ignore_index=True);s,p,avg=summaries(physical,smoke);r=pd.concat(risk,ignore_index=True);decision=primary_result(p,s,smoke)
        for name,t in [('physical_seed_losses',physical),('physical_mean_losses',avg),('summary',s),('paired',p),('risk_operating_points',r)]:t.to_csv(tmp/(name+'.csv'),index=False,lineterminator='\n')
        F.write(tmp/'primary.json',decision)
        report='# V17-B — '+('SMOKE ONLY' if smoke else 'independent frozen confirmation')+'\n\nNo fitting, threshold selection, outcome-based filtering, or ensemble. Equal run/family/physical weighting, seed losses averaged before paired bootstrap. Primary only: guarded adjacency-free vs persistence, active-step MAE, full topology-shift cohort. All secondary intervals descriptive, unadjusted. Risk metrics pooled within seed; thresholds frozen on V16. Smoke excluded.\n\n'+json.dumps(decision,indent=2)+'\n\n'
        report+=s[(s.training_seed=='mean_over_seeds')&(s.topology=='all')].to_string(index=False)+'\n\n'+p[(p.training_seed=='mean_over_seeds')&(p.topology=='all')].to_string(index=False)+'\n\n'+r[r.topology=='all'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());F.write(tmp/'provenance.json',dict(**meta,output_sha256={x.name:F.sha(x) for x in tmp.iterdir()}));verify_archive(tmp,meta)
        # Recheck sealed input and source hashes immediately before publishing.
        if audit(root,smoke)[3]!=meta:raise ValueError('Input changed during evaluation')
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);print(json.dumps(decision,indent=2));print('Saved:',out)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return decision

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('audit','smoke','evaluate','verify'));args=p.parse_args();smoke=args.stage=='smoke'
    d,plan,snap,meta=audit(ROOT,smoke)
    if args.stage=='audit':print(json.dumps(meta,indent=2));return
    if args.stage in ('smoke','evaluate'):
        if not smoke:
            _,_,_,sm=audit(ROOT,True);verify_archive(output(ROOT,True),sm)
        torch.set_num_threads(4)
        with threadpool_limits(limits=4):evaluate(ROOT,d,plan,snap,meta)
    print(json.dumps(verify_archive(output(ROOT,smoke),meta),indent=2));print('V17-B VERIFIED — '+('SMOKE ONLY' if smoke else 'INDEPENDENT CONFIRMATION'))
if __name__=='__main__':main()
