"""V16-C2: matched-budget startup-inclusive H4 training, development only."""
from __future__ import annotations
import argparse, copy, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from threadpoolctl import threadpool_limits
import joblib
import run_v16_history_budget as C
ROOT=C.ROOT; DS=C.DS; B=C.B; T=C.T
OUT=Path('results/benchmarks/v16_startup_development')
ROLE='V16C2_STARTUP_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_startup.py','docs/V16C2_STARTUP.md')
EARLY=np.arange(4,16); LATE=np.linspace(16,45,18,dtype=int); MIX=np.r_[EARLY,LATE]
KEY=['domain','cohort','family','seed','case','run_id','origin','band','step']
MODELS=('persistence','median','median_coldstart','late_transformer','late_histgb','mixed_transformer','mixed_histgb','origin_prior')

def audit(root):
    ad,ap,wd,wp,meta=C.audit(root);q=B.R.verified(root/C.OUT)
    if q.get('smoke') is not False or any(q.get(k)!=v for k,v in meta.items()) or q.get('history_bins')!=[4,8,16] or q.get('train_origin_bins')!=[16,45] or q.get('selection_origin_bins')!=[16,45]:raise ValueError('C1 archive mismatch')
    return ad,ap,wd,wp,dict(role=ROLE,c1_provenance_sha256=DS.sha(root/C.OUT/'provenance.json'),reference_lock_sha256=meta['reference_lock_sha256'],source_sha256={r:DS.sha(root/r) for r in (*SOURCES,*C.SOURCES)})

def early_train(root,ad,ap,wd,wp,sc):
    arrays=[[] for _ in range(4)];rows=[]
    for domain,dest,plan,cases in [('optical',ad,ap,DS.CASES),('workload',wd,wp,B.W.CASES)]:
        for f in plan['families']:
            if f['cohort']!='train':continue
            family=f.get('base_family',f['family'])
            for seed in f['seeds']:
                for case in cases:
                    folder=dest/'families'/f['family'];stem=f'{seed}_{case}';t=pd.read_csv(folder/f'{stem}.csv');m=DS.read(folder/f'{stem}.json');T.validate_trace(t,50)
                    cfg=(B.W.config if domain=='workload' else DS.config)(root,f,seed,case)
                    if m['config']!=cfg or m['seed']!=seed or not t.run_id.eq(m['run_id']).all() or not t.seed.eq(seed).all() or not np.array_equal(t.time_bin_end_ps,np.arange(1,51)*5*DS.PS_PER_MS):raise ValueError('Trace identity/timing mismatch')
                    if domain=='workload':B.W.validate(t,m,cfg,B.W.workload(f,case))
                    sim=cfg['simulation'];v=C.windows(t,sc,EARLY,sim['request_start_ms'],sim['request_end_ms'])
                    for a,x in zip(arrays,v):a.append(x)
                    for o in EARLY:rows.append(dict(domain=domain,cohort='train',family=family,seed=seed,case=case,run_id=m['run_id'],origin=int(o),band='20_35ms' if o<8 else '40_75ms'))
    i=pd.DataFrame(rows);d=tuple(map(np.concatenate,arrays))+(i,)
    if len(i)!=768*12 or i.run_id.nunique()!=768 or i.duplicated(['run_id','origin']).any():raise ValueError('Early training inventory')
    # All early optical origins precede the fault, but workload submissions may occur before 80 ms.
    for (dom,fam,seed,o),g in i.groupby(['domain','family','seed','origin']):
        f=(ap if dom=='optical' else wp)['families'][int(fam[1:])];boundary=f['start_ms'] if dom=='optical' else f['submit_ms']
        if o*5<=boundary:
            j=g.index.to_numpy()
            if len(j)!=4 or any(not np.array_equal(d[k][j],np.repeat(d[k][j[:1]],4,axis=0)) for k in (0,1,2)):raise ValueError('Paired early inputs differ')
    return C.subset(d,np.ones(len(i),bool),4)

def mixed_train(late,early):
    if set(late[-1].cohort)!={'train'} or set(early[-1].cohort)!={'train'} or set(late[-1].run_id)!=set(early[-1].run_id):raise ValueError('Training cohort mismatch')
    for d,orig in [(late,np.arange(16,46)),(early,EARLY)]:
        if d[0].shape[1:]!=(4,4) or not all(np.array_equal(np.sort(g.origin),orig) for _,g in d[-1].groupby('run_id')):raise ValueError('Training origin mismatch')
    keep=late[-1].origin.isin(LATE).to_numpy();i=pd.concat([early[-1],late[-1][keep]],ignore_index=True);rank={r:j for j,r in enumerate(late[-1].run_id.unique())};order=i.assign(_rank=i.run_id.map(rank)).sort_values(['_rank','origin']).index.to_numpy()
    out=tuple(np.concatenate([early[k],late[k][keep]])[order] for k in range(4))+(i.iloc[order].reset_index(drop=True),)
    if len(out[-1])!=len(late[-1]) or not all(np.array_equal(g.origin,MIX) for _,g in out[-1].groupby('run_id')):raise ValueError('Unmatched training budget')
    return out

def fit(train,sel,scale,quick):
    if set(train[-1].cohort)!={'train'} or set(sel[-1].cohort)!={'validation_in_range'} or set(train[-1].family)&set(sel[-1].family) or min(train[-1].origin)<4 or min(sel[-1].origin)<16:raise ValueError('Training/selection leakage')
    torch.manual_seed(C.SEED);m=C.HistoryTransformer(scale);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    def tensors(d):return tuple(torch.from_numpy(d[k]) for k in (0,1,3))
    loader=DataLoader(TensorDataset(*tensors(train)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(C.SEED));vt=tensors(sel);curve=[];best=float('inf');be=0;state=None
    for e in range(1,(2 if quick else 30)+1):
        m.train();tot=0.;n=0
        for x,s,y in loader:
            opt.zero_grad();l=((m(x,s)-y)/scale).square().mean()
            if not torch.isfinite(l):raise ValueError('Nonfinite loss')
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();tot+=float(l.detach())*len(x);n+=len(x)
        m.eval();v=0.
        with torch.inference_mode():
            for j in range(0,len(vt[0]),128):
                x,s,y=(a[j:j+128] for a in vt);v+=float((m(x,s)-y).abs().sum())
        v/=vt[2].numel();curve.append(dict(epoch=e,train_scaled_mse=tot/n,in_range_mae=v));print('startup mixed epoch',e,'in-range MAE',round(v,6),flush=True)
        if v<best-1e-7:best=v;be=e;state=copy.deepcopy(m.state_dict())
        if e-be>=7:break
    if state is None:raise ValueError('No checkpoint')
    m.load_state_dict(state);return m,pd.DataFrame(curve),be

def origin_prior(train,val):
    # One pooled training-only median per elapsed simulation origin and horizon; no domain labels.
    if set(train[-1].cohort)!={'train'}:raise ValueError('Prior leakage')
    active=train[1][:,:,0]>.5;fallback=float(np.median(train[3][active]));p=np.zeros_like(val[3]);rows=[]
    for o in np.unique(val[-1].origin):
        for j in range(5):
            use=(train[-1].origin.to_numpy()==o)&active[:,j];v=float(np.median(train[3][use,j])) if use.any() else fallback
            p[val[-1].origin.to_numpy()==o,j]=v;rows.append(dict(origin=int(o),step=j+1,n=int(use.sum()),median=v))
    return p*(val[1][:,:,0]>.5),pd.DataFrame(rows)

def archived(root,val,scale):
    folder=root/C.OUT;old=pd.read_csv(folder/'predictions.csv');old=old[old.history_bins==4].copy();i=C.ledger(val,{'persistence':val[2][:,-1:]*(val[1][:,:,0]>.5)},4) # key and truth template; persistence uses no fitting
    idx=pd.MultiIndex.from_frame(i[KEY]);out={}
    if set(old.model)!={'transformer','histgb','persistence','median','median_coldstart'} or len(old)!=5*len(i):raise ValueError('C1 ledger inventory')
    for name in old.model.unique():
        a=old[old.model==name].set_index(KEY)
        if a.index.has_duplicates or len(a)!=len(idx) or not a.index.difference(idx).empty:raise ValueError('C1 ledger keys')
        a=a.reindex(idx)
        if not np.array_equal(a.actual,i.actual) or not np.array_equal(a.active,i.active):raise ValueError('C1 truth mismatch')
        out[{'transformer':'late_transformer','histgb':'late_histgb'}.get(name,name)]=a.predicted.to_numpy().reshape(-1,5)
    m=C.HistoryTransformer(scale);m.load_state_dict(torch.load(folder/'transformer_h4.pt',map_location='cpu',weights_only=True));p=C.predict(m,val);delta=float(np.max(np.abs(p-out['late_transformer'])))
    if delta>3e-5:raise ValueError('C1 transformer replay mismatch')
    trees=joblib.load(folder/'histgb_h4.joblib');x=C.flat(val);p=np.stack([np.maximum(t.predict(x),0)*(val[1][:,j,0]>.5) for j,t in enumerate(trees)],1);td=float(np.max(np.abs(p-out['late_histgb'])))
    if td>3e-5:raise ValueError('C1 tree replay mismatch')
    print('C1 H4 REPLAY VERIFIED:',delta,td);return out,dict(transformer=delta,histgb=td)

def summarize(full):
    keys=['domain','cohort','band','model'];summ=[];pairs=[]
    for stratum,df in [('all',full),('active',full[full.active])]:
        fam=df.groupby(keys+['family','run_id']).ae.mean().groupby(level=keys+['family']).mean();summ.append(fam.groupby(level=keys).agg(['mean','count']).reset_index().assign(stratum=stratum))
        for (dom,coh,band),g in fam.unstack('model').groupby(level=keys[:3]):
            for cand in ('mixed_transformer','mixed_histgb'):
                for ref in ('late_transformer','late_histgb','persistence','median','median_coldstart','origin_prior')+ (('mixed_histgb',) if cand=='mixed_transformer' else ()):
                    if g[[ref,cand]].isna().any().any():raise ValueError('Unpaired families')
                    v=(g[ref]-g[cand]).to_numpy();rng=np.random.default_rng(C.SEED);bs=v[rng.integers(0,len(v),(20000,len(v)))].mean(1);pairs.append(dict(domain=dom,cohort=coh,band=band,stratum=stratum,reference=ref,candidate=cand,gain=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),families=len(v),wins=int((v>0).sum())))
    return dict(point_summary=pd.concat(summ,ignore_index=True),paired=pd.DataFrame(pairs))

def save(root,meta,quick,full,res,curve,m,trees,prior,scale,best,replay):
    dest=root/Path(str(OUT)+('_smoke' if quick else ''));dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(prefix='.v16c2_',dir=dest.parent))
    try:
        for n,v in {**res,'predictions':full,'learning_curve':curve,'origin_prior':prior}.items():v.to_csv(tmp/f'{n}.csv',index=False,lineterminator='\n')
        torch.save(m.state_dict(),tmp/'mixed_transformer.pt');joblib.dump(trees,tmp/'mixed_histgb.joblib')
        report='# V16-C2 — matched-budget startup training, DEVELOPMENT ONLY\n\nSmoke: '+str(quick)+'. H4 only. Same 30 windows/run, 12 early + 18 late vs C1 30 late. Same late-only selection, architecture and optimizer. Earlier training changes origin distribution, not budget. Pooled origin prior uses elapsed time, extra known information not provided to learned models; missing origin/horizon falls back to global active median. No future intervention inputs. Separate domains, reused development, exploratory paired family intervals.\n\nActive-step MAE:\n'+res['point_summary'].query("stratum=='active'").to_string(index=False)+'\n\nShifted active paired comparisons:\n'+res['paired'].query("cohort=='validation_shift' and stratum=='active'").to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());DS.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,seed=C.SEED,history_bins=4,scale=scale,best_epoch=best,train_origins=MIX.tolist(),selection_origins=list(range(16,46)),replay_max_abs=replay,output_sha256={p.name:DS.sha(p) for p in tmp.iterdir()}))
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);a=p.parse_args();ad,ap,wd,wp,meta=audit(ROOT)
    if a.stage=='audit':print('V16-C2 AUDIT PASSED',meta);return
    if a.stage=='verify':
        q=B.R.verified(ROOT/OUT)
        if q.get('smoke') is not False or q.get('train_origins')!=MIX.tolist() or any(q.get(k)!=v for k,v in meta.items()):raise ValueError('C2 provenance mismatch')
        print('V16-C2 VERIFIED — DEVELOPMENT ONLY');return
    quick=a.stage=='smoke'
    if (ROOT/Path(str(OUT)+('_smoke' if quick else ''))).exists():raise FileExistsError('Output exists')
    sc=DS.read(ROOT/T.SNAP/T.A.REF/'development/scaler.json');scale=float(sc['target_std']);torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        d=C.collect(ROOT,ad,ap,wd,wp,sc);late,sel,val=C.split(d,4);early=early_train(ROOT,ad,ap,wd,wp,sc);tr=mixed_train(late,early);pred,replay=archived(ROOT,val,scale);m,curve,best=fit(tr,sel,scale,quick);tp,trees=C.tree(tr,val,quick);prior,pr=origin_prior(tr,val);pred.update(mixed_transformer=C.predict(m,val),mixed_histgb=tp,origin_prior=prior);full=C.ledger(val,pred,4);res=summarize(full)
    if audit(ROOT)[4]!=meta:raise ValueError('Upstream changed')
    save(ROOT,meta,quick,full,res,curve,m,trees,pr,scale,best,replay)
if __name__=='__main__':main()
