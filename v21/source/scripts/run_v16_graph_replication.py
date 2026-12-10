"""V16-E2: matched-seed replication and fixed history anchoring, development only."""
from __future__ import annotations
import argparse, copy, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from threadpoolctl import threadpool_limits
import run_v16_graph_forecast as E
D=E.D
ROOT=E.ROOT
OUT=Path('results/benchmarks/v16_graph_replication_development')
ROLE='V16E2_GRAPH_REPLICATION_DEVELOPMENT_ONLY'
SEEDS=(31,43,73)
E1_PROVENANCE='cd072001e4d7fa2ee1a20ee26ecc2529ca6aaa9f84159301c5f93e02b6fe93bc'
MODES={'graph_transformer':True,'adjacency_free':False}
PINS={'scripts/run_v16_graph_forecast.py':'8f53fc4117fb65078a5ebe19c24ae05da284adb1cab8657e572f15955cde5db9','docs/V16E1_GRAPH_FORECAST.md':'25dddca0d60f10b57d702ff4513bef087bfefc8c4f6d5ee26ddf726fab17f0b9','tests/test_v16_graph_forecast.py':'6eabf4516e73b457972c04a674902cb263f3ca44acd1e7a65936f787c0e7b6a1'}
SOURCES=('scripts/run_v16_graph_replication.py','docs/V16E2_GRAPH_REPLICATION.md','tests/test_v16_graph_replication.py')
KEY=['cohort','topology','physical_id','family','run_id','seed','case','origin','phase']


def audit(root):
    for rel,h in PINS.items():
        if D.sha(root/rel)!=h:raise ValueError('E1 source mismatch '+rel)
    dest,plan,meta=E.audit(root);archive=E.output(root,False);p=E.verify_archive(archive,meta,False)
    if D.sha(archive/'provenance.json')!=E1_PROVENANCE:raise ValueError('E1 provenance differs from reviewed full archive')
    if p['parameters']!={k:25957 for k in MODES} or p['best_epochs']!={'graph_transformer':14,'adjacency_free':16}:raise ValueError('Unexpected E1 full-run checkpoints')
    return dest,plan,archive,dict(role=ROLE,plan_sha256=meta['plan_sha256'],complete_sha256=meta['complete_sha256'],reference_lock_sha256=meta['reference_lock_sha256'],e1_provenance_sha256=D.sha(archive/'provenance.json'),source_sha256={**PINS,**{r:D.sha(root/r) for r in SOURCES}},training_seeds=list(SEEDS))


def fit(train,sel,graph,seed,quick):
    # Identical E1 optimizer, architecture, objective, loader, and selection; only seed changes.
    E.check_split(train,sel);torch.manual_seed(seed);m=E.GraphTemporal(graph);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    loader=DataLoader(TensorDataset(*E.tensors(train)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));curve=[];best=float('inf');state=None;be=0
    for e in range(1,(2 if quick else 30)+1):
        m.train();total=0
        for x,a,mask,h,s,y in loader:
            opt.zero_grad();l=E.loss(m(x,a,mask,h,s),y,s)
            if not torch.isfinite(l):raise ValueError('Nonfinite loss')
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=float(l.detach())*len(x)
        p,_,_=E.predict(m,sel);active=sel[4][...,0]>.5;v=float(np.abs(p-sel[5])[active].mean());curve.append(dict(epoch=e,fit_loss=total/len(train[0]),selection_active_mae=v));print('seed',seed,'graph' if graph else 'adjacency_free','epoch',e,'fit',round(curve[-1]['fit_loss'],6),'in-range MAE',round(v,6),flush=True)
        if v<best:best=v;be=e;state=copy.deepcopy(m.state_dict())
        elif e-be>=7:break
    m.load_state_dict(state);return m,curve,be


def read_model(path,graph):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['graph']!=graph:raise ValueError('Checkpoint architecture mismatch')
    m=E.GraphTemporal(graph);m.load_state_dict(ck['state_dict']);return m,ck['best_epoch']


def replay_check(expected,actual,keys,fields):
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():raise ValueError('Duplicate replay keys')
    a=expected.set_index(keys).sort_index();b=actual.set_index(keys).sort_index()
    if not a.index.equals(b.index):raise ValueError('Replay keys differ')
    for col in ('actual','active','eligible','zero'):
        if col in a and col in b and not np.array_equal(a[col],b[col]):raise ValueError('Replay truth differs '+col)
    errors={}
    for col in fields:
        av=a[col].to_numpy(float);bv=b[col].to_numpy(float)
        if not np.isfinite(av).all() or not np.isfinite(bv).all():raise ValueError('Nonfinite replay')
        err=float(np.max(np.abs(av-bv)));errors[col]=err
        if err>(2e-5 if col=='probability' else 2e-4):raise ValueError(f'Replay mismatch {col}: {err}')
    return errors


def replay(archive,val):
    points={};qs={};risks={};models={};epochs={}
    for name,graph in MODES.items():
        m,be=read_model(archive/(name+'.pt'),graph);p,q,r=E.predict(m,val);E.validate(p,q,r,val);points[name]=p;points[name+'_median']=q[...,1];qs[name]=q;risks[name]=r;models[name]=m;epochs[name]=be
    pl,ql,rl=E.ledgers(val,points,qs,risks);checks={}
    for name,frame,keys,fields in [('point',pl,KEY+['step','model'],['predicted']),('quantile',ql,KEY+['step','model'],['q10','q50','q90']),('risk',rl,KEY+['model'],['probability'])]:
        old=pd.read_csv(archive/(name+'_predictions.csv'));old=old[old.model.isin(frame.model.unique())];checks[name]=replay_check(old,frame,keys,fields)
    print('E1 NEURAL REPLAY VERIFIED:',checks,flush=True)
    return models,epochs,checks


def anchor(q50,persistence):
    # Fixed 50:50 mixture; no fitting, tuning, or topology-dependent selection.
    return .5*q50+.5*persistence


def ledgers(val,models,seed):
    points,rollq=E.baselines(val);qs={'rolling_16':rollq};risks={}
    for name,m in models.items():
        p,q,r=E.predict(m,val);E.validate(p,q,r,val);points[name]=p;points[name+'_median']=q[...,1];points[name+'_anchored']=anchor(q[...,1],points['last_value']);qs[name]=q;risks[name]=r
    p,q,r=E.ledgers(val,points,qs,risks);recent=(val[3][...,0]*E.SCALE).mean(1)
    bands=np.where(recent<=1,'0_to_1',np.where(recent<=5,'gt1_to_5','gt5'))
    lookup=val[-1][['run_id','origin']].assign(history_band=bands).set_index(['run_id','origin']).history_band
    for t in (p,q,r):
        t['training_seed']=seed;t['history_band']=lookup.reindex(pd.MultiIndex.from_frame(t[['run_id','origin']])).to_numpy()
        if t.history_band.isna().any():raise ValueError('Missing history-band key')
    return p,q,r


def physical_scores(frame,metrics,history=False):
    # Every training seed is evaluated on the same simulations. Aggregate them only after
    # matching physical IDs; bootstrap physical settings, never training seeds or windows.
    keys=['training_seed','cohort','topology','physical_id','family','run_id','model']+(['history_band'] if history else [])
    a=frame.groupby(keys,observed=True)[metrics].mean().reset_index();b=a.groupby([k for k in keys if k!='run_id'],observed=True)[metrics].mean().reset_index()
    group=[k for k in keys if k not in ('run_id','family')]
    p=b.groupby(group,observed=True)[metrics].mean().reset_index()
    if not history:
        # Pool equal-weight graph families within physical ID; topology-shift shares 8 settings.
        alltop=b.groupby([k for k in group if k!='topology'],observed=True)[metrics].mean().reset_index();alltop['topology']='all';p=pd.concat([p,alltop],ignore_index=True)
    return p


def aggregate(frame,metrics,comparisons,seeds=SEEDS,history=False):
    p=physical_scores(frame,metrics,history);keys=['cohort','topology']+(['history_band'] if history else []);summ=[];paired=[]
    # Require identical training-seed inventory in each physical/model stratum.
    if not p.groupby(keys+['physical_id','model']).training_seed.agg(lambda s:set(s)==set(seeds)).all():raise ValueError('Unmatched seed inventory')
    avg=p.groupby(keys+['physical_id','model'],observed=True)[metrics].mean().reset_index();avg['training_seed']='mean_over_seeds'
    p['training_seed']=p.training_seed.astype(str);p=pd.concat([p,avg],ignore_index=True)
    for group,t in p.groupby(['training_seed']+keys):
        tag=dict(zip(['training_seed']+keys,group))
        for metric in metrics:
            wide=t.pivot(index='physical_id',columns='model',values=metric)
            if wide.isna().any().any():raise ValueError('Unmatched physical groups')
            for name in wide:summ.append(dict(**tag,metric=metric,model=name,mean=wide[name].mean(),physical_groups=len(wide)))
            for ref,cand in comparisons:
                if metric in ('bias','covered','width') or ref not in wide or cand not in wide:continue
                g=(wide[ref]-wide[cand]).to_numpy();rng=np.random.default_rng(31);lo,hi=np.quantile(g[rng.integers(len(g),size=(20000,len(g)))].mean(1),[.025,.975]);paired.append(dict(**tag,metric=metric,reference=ref,candidate=cand,gain=g.mean(),ci_low=lo,ci_high=hi,physical_groups=len(g),wins=int((g>0).sum())))
    return pd.DataFrame(summ),pd.DataFrame(paired)


POINT_PAIRS=[('adjacency_free','graph_transformer'),('adjacency_free_median','graph_transformer_median'),('adjacency_free_anchored','graph_transformer_anchored')]+[(ref,name+suf) for name in MODES for suf in ('','_median','_anchored') for ref in ('last_value','rolling_16','zero')]+[(name+'_median',name+'_anchored') for name in MODES]
OTHER_PAIRS=[('adjacency_free','graph_transformer'),('rolling_16','graph_transformer'),('rolling_16','adjacency_free')]


def review(pl,ql,rl,seeds=SEEDS):
    tables={'point_predictions':pl,'quantile_predictions':ql,'risk_predictions':rl};active=pl[pl.active];q=ql[ql.active];r=rl[rl.eligible]
    for label,frame,metrics,pairs,history in [('point_active',active,['ae','bias'],POINT_PAIRS,False),('point_history',active,['ae','bias'],POINT_PAIRS,True),('quantile_active',q,['interval_score','pinball','covered','width'],OTHER_PAIRS,False),('risk_eligible',r,['brier','log_loss'],OTHER_PAIRS,False)]:
        s,p=aggregate(frame,metrics,pairs,seeds,history);tables[label+'_summary']=s;tables[label+'_paired']=p
    tables['risk_pooled']=pd.concat([E.risk_pooled(t).assign(training_seed=seed) for seed,t in r.groupby('training_seed')],ignore_index=True)
    return tables


def output(root,quick):return root/Path(str(OUT)+('_smoke' if quick else ''))


def save(root,meta,quick,tables,models,curves,epochs,checks,recheck=True):
    dest=output(root,quick)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16e2_',dir=dest.parent))
    try:
        for k,t in tables.items():t.to_csv(tmp/(k+'.csv'),index=False,lineterminator='\n')
        for (seed,name),m in models.items():
            torch.save(dict(state_dict=m.state_dict(),graph=m.graph,best_epoch=epochs[f'{seed}_{name}'],training_seed=seed),tmp/f'{seed}_{name}.pt');pd.DataFrame(curves[(seed,name)]).to_csv(tmp/f'{seed}_{name}_curve.csv',index=False,lineterminator='\n')
        report='# V16-E2 — matched-seed graph replication, DEVELOPMENT ONLY\n\n'+f'Smoke: {quick}. Seed31 is the full E1 checkpoint, seeds43/73 use identical E1 training; smoke new seeds only train 2 epochs. No tuning on shifted data. Fixed 50:50 median/persistence anchor, not a trained residual model. Means across seeds are means of losses, not ensemble forecasts. Paired bootstrap 20,000 physical-setting resamples, seed31, after averaging seed-specific losses; same reused development settings, not independent training-seed inference. Risk pooled per training seed, not duplicated across seeds. History bands based on the observable 16-bin mean; subgroup composition can vary by physical setting. All point/quantile metrics active, risk eligible.\n\nBest epochs: {epochs}\nReplay: {checks}\n'
        for k in ('point_active_summary','point_active_paired','point_history_summary','quantile_active_summary','quantile_active_paired','risk_eligible_summary','risk_pooled'):
            t=tables[k]
            if k=='point_active_summary':t=t[(t.topology.eq('all'))|((t.training_seed.eq('mean_over_seeds'))&t.cohort.eq('validation_topology_shift'))]
            elif k=='point_active_paired':t=t[t.metric.eq('ae')&((t.reference.eq('adjacency_free')&t.candidate.eq('graph_transformer'))|((t.training_seed.eq('mean_over_seeds'))&t.topology.eq('all')))]
            elif k=='point_history_summary':t=t[t.training_seed.eq('mean_over_seeds')&t.cohort.eq('validation_topology_shift')&t.model.isin(['graph_transformer','adjacency_free','graph_transformer_median','adjacency_free_median','graph_transformer_anchored','adjacency_free_anchored','last_value','rolling_16'])]
            elif k=='risk_pooled':t=t[t.topology.eq('all')]
            else:t=t[t.training_seed.eq('mean_over_seeds')&((t.topology.eq('all'))|t.cohort.eq('validation_topology_shift'))]
            report+='\n'+k+':\n'+t.to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode())
        if recheck and audit(root)[3]!=meta:raise ValueError('Upstream changed')
        D.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,best_epochs=epochs,replay_max_errors=checks,output_sha256={x.name:D.sha(x) for x in tmp.iterdir()}));verify_archive(tmp,meta,quick)
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def verify_archive(dest,meta,quick):
    p=D.read(dest/'provenance.json');expected={'REPORT.md','point_predictions.csv','quantile_predictions.csv','risk_predictions.csv','risk_pooled.csv'}|{k+'_'+s+'.csv' for k in ('point_active','point_history','quantile_active','risk_eligible') for s in ('summary','paired')}|{f'{seed}_{name}{suffix}' for seed in (43,73) for name in MODES for suffix in ('.pt','_curve.csv')}
    if any(p.get(k)!=v for k,v in meta.items()) or p.get('smoke') is not quick or set(p['output_sha256'])!=expected or {x.name for x in dest.iterdir()}!=expected|{'provenance.json'}:raise ValueError('Archive inventory differs')
    for rel,h in p['output_sha256'].items():
        if D.sha(dest/rel)!=h:raise ValueError('Archive corruption '+rel)
    return p


def run(root,quick,dest,plan,archive,meta):
    if output(root,quick).exists():raise FileExistsError(output(root,quick))
    data=E.collect(root,dest,plan);i=data[-1];train=E.subset(data,i.cohort.eq('train'));sel=E.subset(data,i.cohort.eq('validation_in_range'));val=E.subset(data,i.cohort.ne('train'));E.check_split(train,val,False)
    seed31,ep,checks=replay(archive,val);epochs={f'31_{k}':v for k,v in ep.items()};models={};curves={};pieces=[ledgers(val,seed31,31)]
    for seed in SEEDS[1:]:
        pair={}
        for name,graph in MODES.items():
            model,curve,be=fit(train,sel,graph,seed,quick);pair[name]=model;models[(seed,name)]=model;curves[(seed,name)]=curve;epochs[f'{seed}_{name}']=be
        pieces.append(ledgers(val,pair,seed))
    tables=review(*(pd.concat([v[j] for v in pieces],ignore_index=True) for j in range(3)));save(root,meta,quick,tables,models,curves,epochs,checks)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);args=p.parse_args();dest,plan,archive,meta=audit(ROOT)
    if args.stage=='audit':print(json.dumps(meta,indent=2));return
    if args.stage=='verify':verify_archive(output(ROOT,False),meta,False);print('V16-E2 VERIFIED — DEVELOPMENT ONLY');return
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):run(ROOT,args.stage=='smoke',dest,plan,archive,meta)
    print('V16-E2 VERIFIED — DEVELOPMENT ONLY')
if __name__=='__main__':main()
