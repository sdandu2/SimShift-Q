"""V16-C1: matched strict observation budgets and early-origin extrapolation."""
from __future__ import annotations
import argparse, copy, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import joblib
import review_v16_joint_service as Review
B=Review.B; T=B.T; DS=T.DS; ROOT=B.ROOT
OUT=Path('results/benchmarks/v16_history_budget_development')
SOURCES=('scripts/run_v16_history_budget.py','docs/V16C1_HISTORY_BUDGET.md')
ROLE='V16C1_STRICT_HISTORY_DEVELOPMENT_ONLY'; HISTORIES=(4,8,16); ORIGINS=np.arange(4,46); SEED=31

def audit(root):
    ad,ap,wd,wp,up=Review.audit(root)
    q=B.R.verified(root/Review.OUT)
    if q.get('training') is not False or any(q.get(k)!=v for k,v in up.items()):raise ValueError('B4 provenance mismatch')
    return ad,ap,wd,wp,dict(role=ROLE,b4_provenance_sha256=DS.sha(root/Review.OUT/'provenance.json'),b3_provenance_sha256=up['b3_provenance_sha256'],reference_lock_sha256=up['reference_lock_sha256'],source_sha256={r:DS.sha(root/r) for r in (*SOURCES,*Review.SOURCES)})

def windows(trace,scaler,origins,start,end):
    origins=np.asarray(origins,dtype=int)
    if len(trace)!=50 or not np.array_equal(trace.bin_index,np.arange(1,51)) or not len(origins) or (origins<4).any() or (origins>45).any():raise ValueError('Invalid origins/trace')
    cols=list(T.HISTORY[:4]);ix=[scaler['input_columns'].index(c) for c in cols];mean=np.asarray(scaler['feature_mean'])[ix];std=np.asarray(scaler['feature_std'])[ix]
    v=trace[cols].to_numpy(float);raw=v[:,0]
    if scaler['fit_split']!='train' or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any() or not np.isfinite(v).all() or (raw<0).any() or not np.array_equal(raw,np.rint(raw)) or (v[:,1:]<0).any() or (v[:,1:]>1).any():raise ValueError('Invalid observations/scaler')
    normalized=((v-mean)/std).astype('f');x=np.zeros((len(origins),16,4),np.float32);r=np.zeros((len(origins),16),np.float32)
    for j,o in enumerate(origins):
        h=min(o,16);x[j,-h:]=normalized[o-h:o];r[j,-h:]=raw[o-h:o]
    y=np.stack([raw[o:o+5] for o in origins]).astype('f')
    idx=pd.DataFrame(dict(run_id='one',forecast_origin_bin=origins,first_target_bin=origins+1,last_target_bin=origins+5))
    s=T.make_future_schedule(idx,pd.DataFrame([dict(run_id='one',request_start_ms=start,request_end_ms=end)]),horizon=5,time_bin_ms=5.,duration_ms=250.)
    if (y[s[:,:,0]<.5]!=0).any():raise ValueError('Delivery outside primary schedule')
    return x,s,r,y

def collect(root,ad,ap,wd,wp,sc):
    arrays=[[] for _ in range(4)];rows=[]
    for domain,dest,plan,cases in [('optical',ad,ap,DS.CASES),('workload',wd,wp,B.W.CASES)]:
        for f in plan['families']:
            family=f.get('base_family',f['family']);origins=T.ORIGINS if f['cohort']=='train' else ORIGINS
            for seed in f['seeds']:
                for case in cases:
                    folder=dest/'families'/f['family'];stem=f'{seed}_{case}';t=pd.read_csv(folder/f'{stem}.csv');m=DS.read(folder/f'{stem}.json');T.validate_trace(t,50)
                    cfg=(B.W.config if domain=='workload' else DS.config)(root,f,seed,case)
                    if m['config']!=cfg or m['seed']!=seed or not t.run_id.eq(m['run_id']).all() or not t.seed.eq(seed).all():raise ValueError('Trace identity mismatch')
                    if domain=='workload':B.W.validate(t,m,cfg,B.W.workload(f,case))
                    if not np.array_equal(t.time_bin_end_ps,np.arange(1,51)*5*DS.PS_PER_MS):raise ValueError('Trace timing mismatch')
                    sim=cfg['simulation'];values=windows(t,sc,origins,sim['request_start_ms'],sim['request_end_ms'])
                    for a,v in zip(arrays,values):a.append(v)
                    for o in origins:rows.append(dict(domain=domain,cohort=f['cohort'],family=family,seed=seed,case=case,run_id=m['run_id'],origin=int(o),band='20_35ms' if o<8 else '40_75ms' if o<16 else '80_225ms'))
    info=pd.DataFrame(rows);d=tuple(map(np.concatenate,arrays))+(info,)
    if len(info)!=39168 or info.run_id.nunique()!=1152 or info.duplicated(['run_id','origin']).any():raise ValueError('Unexpected window inventory')
    for (domain,family,seed,o),z in info.groupby(['domain','family','seed','origin']):
        f=(ap if domain=='optical' else wp)['families'][int(family[1:])];boundary=f['start_ms'] if domain=='optical' else f['submit_ms']
        if o*5<=boundary:
            j=z.index.to_numpy()
            if len(j)!=4 or any(not np.array_equal(d[k][j],np.repeat(d[k][j[:1]],4,axis=0)) for k in (0,1,2)):raise ValueError('Paired pre-event inputs differ')
    return d

def subset(d,mask,h):
    if h not in HISTORIES:raise ValueError('Unsupported history')
    mask=np.asarray(mask,bool);info=d[-1].loc[mask].reset_index(drop=True)
    if info.empty or (info.origin<h).any():raise ValueError('Insufficient observations')
    return d[0][mask,-h:].copy(),d[1][mask],d[2][mask,-h:].copy(),d[3][mask],info

def split(d,h):
    i=d[-1];train=subset(d,i.cohort.eq('train')&(i.origin>=16),h);sel=subset(d,i.cohort.eq('validation_in_range')&(i.origin>=16),h);val=subset(d,i.cohort.ne('train')&(i.origin>=h),h)
    if len(train[-1])!=23040 or len(sel[-1])!=5760 or len(val[-1])!=384*(46-h) or set(train[-1].family)&set(val[-1].family):raise ValueError('Unexpected splits')
    return train,sel,val

class HistoryTransformer(nn.Module):
    def __init__(self,scale):
        super().__init__();self.scale=float(scale)
        self.embed=nn.Linear(4,32);self.recency=nn.Linear(1,32);self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True,norm_first=True,activation='gelu'),2,norm=nn.LayerNorm(32),enable_nested_tensor=False)
        self.query=nn.Linear(3,32);self.hpos=nn.Parameter(torch.randn(1,5,32)*.02);self.cross=nn.MultiheadAttention(32,4,dropout=.1,batch_first=True);self.norm=nn.LayerNorm(32);self.head=nn.Linear(32,1)
    def forward(self,x,s):
        if x.shape[1] not in HISTORIES:raise ValueError('Unexpected history length')
        lag=torch.arange(1-x.shape[1],1,device=x.device,dtype=x.dtype).reshape(1,-1,1)/16
        h=self.encoder(self.embed(x)+self.recency(lag));q=self.query(s)+self.hpos;z=self.norm(q+self.cross(q,h,h,need_weights=False)[0]);return F.softplus(self.head(z).squeeze(-1))*self.scale*(s[:,:,0]>.5)

def fit(train,sel,scale,quick):
    if set(train[-1].cohort)!={'train'} or set(sel[-1].cohort)!={'validation_in_range'} or set(train[-1].family)&set(sel[-1].family) or min(train[-1].origin)<16 or min(sel[-1].origin)<16:raise ValueError('Training/selection leakage')
    torch.manual_seed(SEED);m=HistoryTransformer(scale);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    def tensors(d):return tuple(torch.from_numpy(d[k]) for k in (0,1,3))
    loader=DataLoader(TensorDataset(*tensors(train)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED));vt=tensors(sel);curve=[];best=float('inf');be=0;state=None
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
        v/=vt[2].numel();curve.append(dict(epoch=e,train_scaled_mse=tot/n,in_range_mae=v));print('history',train[0].shape[1],'epoch',e,'in-range MAE',round(v,6),flush=True)
        if v<best-1e-7:best=v;be=e;state=copy.deepcopy(m.state_dict())
        if e-be>=7:break
    if state is None:raise ValueError('No checkpoint')
    m.load_state_dict(state);return m,pd.DataFrame(curve),be

def predict(m,d):
    m.eval()
    with torch.inference_mode():return np.concatenate([m(torch.from_numpy(d[0][j:j+128]),torch.from_numpy(d[1][j:j+128])).numpy() for j in range(0,len(d[0]),128)])

def flat(d):return np.concatenate([d[k].reshape(len(d[0]),-1) for k in (0,1)],1)
def tree(train,val,quick):
    tx,vx=flat(train),flat(val);pred=np.zeros_like(val[3]);models=[]
    for j in range(5):
        use=train[1][:,j,0]>.5;m=HistGradientBoostingRegressor(max_iter=2 if quick else 100,max_leaf_nodes=31,early_stopping=False,random_state=SEED).fit(tx[use],train[3][use,j]);models.append(m);pred[:,j]=np.maximum(m.predict(vx),0)*(val[1][:,j,0]>.5)
    return pred,models

def baselines(train,val):
    raw=val[2];active=val[1][:,:,0]>.5;prior=float(np.median(train[3][train[1][:,:,0]>.5]));med=np.median(raw,axis=1)
    return dict(persistence=raw[:,-1:]*active,median=med[:,None]*active,median_coldstart=np.where((raw==0).all(1),prior,med)[:,None]*active)

def ledger(d,preds,h):
    info=d[-1];n=len(info);active=d[1][:,:,0]>.5;y=d[3];base=info.loc[info.index.repeat(5)].reset_index(drop=True).assign(step=np.tile(np.arange(1,6),n),actual=y.ravel(),active=active.ravel(),history_bins=h)
    out=[]
    for name,p in preds.items():
        if p.shape!=y.shape or not np.isfinite(p).all() or (p<0).any() or (p[~active]!=0).any():raise ValueError('Invalid prediction')
        out.append(base.assign(model=name,predicted=p.ravel(),ae=np.abs(p-y).ravel()))
    return pd.concat(out,ignore_index=True)

def summarize(full):
    keys=['domain','cohort','band','history_bins','model'];summary=[];pairs=[]
    for stratum,df in [('all',full),('active',full[full.active])]:
        runs=df.groupby(keys+['family','run_id']).ae.mean();fam=runs.groupby(level=keys+['family']).mean();summary.append(fam.groupby(level=keys).agg(['mean','count']).reset_index().assign(stratum=stratum))
        def compare(g,ref,cand,meta):
            if g[[ref,cand]].isna().any().any():raise ValueError('Unpaired comparison')
            v=(g[ref]-g[cand]).to_numpy();rng=np.random.default_rng(SEED);bs=v[rng.integers(0,len(v),(20000,len(v)))].mean(1);pairs.append(dict(**meta,stratum=stratum,reference=str(ref),candidate=str(cand),gain=float(v.mean()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),families=len(v),wins=int((v>0).sum())))
        for (dom,c,band,h),g in fam.unstack('model').groupby(level=keys[:4]):
            for ref in ('histgb','median','median_coldstart','persistence'):compare(g,ref,'transformer',dict(domain=dom,cohort=c,band=band,history_bins=h,comparison='within_history'))
        # Bands have identical origins for every available history length. Do not compare unequal bands.
        f=fam.xs('transformer',level='model').unstack('history_bins')
        for (dom,c,band),g in f.groupby(level=keys[:3]):
            available=[h for h in HISTORIES if h in g and g[h].notna().all()]
            for h in available[:-1]:compare(g,h,available[-1],dict(domain=dom,cohort=c,band=band,history_bins=available[-1],comparison='history_length'))
    return dict(point_summary=pd.concat(summary,ignore_index=True),paired=pd.DataFrame(pairs))

def save(root,meta,quick,full,res,curves,models,trees,scale,best):
    dest=root/Path(str(OUT)+('_smoke' if quick else ''));dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(prefix='.v16c1_',dir=dest.parent))
    try:
        for n,v in {**res,'predictions':full,'learning_curves':pd.concat(curves,ignore_index=True)}.items():v.to_csv(tmp/f'{n}.csv',index=False,lineterminator='\n')
        for h,m in models.items():torch.save(m.state_dict(),tmp/f'transformer_h{h}.pt');joblib.dump(trees[h],tmp/f'histgb_h{h}.joblib')
        report='# V16-C1 — strict history budgets, DEVELOPMENT ONLY\n\nSmoke: '+str(quick)+'. Primary-only, separate optical/workload simulations. Identical training/selection origins 80–225 ms for all histories; early origins are extrapolation only, not used for selection. No rolling-mean feature or padding supplied to models. Known primary schedule only. Same architecture and training protocol, one seed. Equal run then family weights; exploratory family bootstrap (20,000 draws). Comparisons only within identical origin bands. No test or simulation.\n\nActive-step MAE:\n'+res['point_summary'].query("stratum=='active'").to_string(index=False)+'\n\nShifted paired comparisons:\n'+res['paired'].query("cohort=='validation_shift' and stratum=='active'").to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());DS.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,seed=SEED,history_bins=list(HISTORIES),scale=scale,best_epoch={str(k):v for k,v in best.items()},train_origin_bins=[16,45],selection_origin_bins=[16,45],parameters={str(k):sum(p.numel() for p in m.parameters()) for k,m in models.items()},protocol=dict(epochs=2 if quick else 30,patience=7,batch_size=64,learning_rate=.001,tree_iterations=2 if quick else 100,threads=4,device='cpu'),output_sha256={p.name:DS.sha(p) for p in tmp.iterdir()}))
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);a=p.parse_args();ad,ap,wd,wp,meta=audit(ROOT)
    if a.stage=='audit':print('V16-C1 AUDIT PASSED',meta);return
    if a.stage=='verify':
        q=B.R.verified(ROOT/OUT)
        if q.get('smoke') is not False or any(q.get(k)!=v for k,v in meta.items()):raise ValueError('C1 provenance mismatch')
        print('V16-C1 VERIFIED — DEVELOPMENT ONLY');return
    quick=a.stage=='smoke';dest=ROOT/Path(str(OUT)+('_smoke' if quick else ''))
    if dest.exists():raise FileExistsError(dest)
    sc=DS.read(ROOT/T.SNAP/T.A.REF/'development/scaler.json');scale=float(sc['target_std']);torch.set_num_threads(4);curves=[];models={};trees={};best={};led=[]
    with threadpool_limits(limits=4):
        d=collect(ROOT,ad,ap,wd,wp,sc)
        for h in HISTORIES:
            tr,se,va=split(d,h);m,c,be=fit(tr,se,scale,quick);tp,tm=tree(tr,va,quick);led.append(ledger(va,{**baselines(tr,va),'transformer':predict(m,va),'histgb':tp},h));curves.append(c.assign(history_bins=h));models[h]=m;trees[h]=tm;best[h]=be
    full=pd.concat(led,ignore_index=True);res=summarize(full)
    if audit(ROOT)[4]!=meta:raise ValueError('Upstream changed')
    save(ROOT,meta,quick,full,res,curves,models,trees,scale,best)
if __name__=='__main__':main()
