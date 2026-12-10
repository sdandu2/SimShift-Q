"""V16-B3: pooled optical/workload development, causal multi-service forecasting."""
from __future__ import annotations
import argparse, copy, tempfile, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import joblib
import run_v16_frozen_transfer as T
import run_v16_dynamic_adaptation as A4
import run_v16_workload_dataset as W
import review_v16_adaptation as R
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.transformer_temporal import SharedPatch

ROOT=T.ROOT; OUT=Path('results/benchmarks/v16_joint_service_development')
ROLE='V16B3_POOLED_SERVICE_DEVELOPMENT_ONLY'; SEED=31
SOURCES=('scripts/run_v16_joint_service.py','docs/V16B3_JOINT_SERVICE.md')
BPLAN='9292e74e9bfbed7674baa8522adc742395e431d0d347fe479c45b3ec6f928e49'
APROV='064b27d7c18aed89b4734b8951a75e1b182ddb735073c738c54de6e5377e36d1'

def audit(root):
    ad,ap,am=A4.audit(root);wd,wp,wh=W.load(root);W.verify_complete(wd,wp,wh)
    if wh!=BPLAN:raise ValueError('Unexpected B2 plan')
    p=R.verified(root/A4.OUT)
    if p.get('smoke') is not False or any(p.get(k)!=v for k,v in am.items()) or T.DS.sha(root/A4.OUT/'provenance.json')!=APROV:raise ValueError('A4 archive differs')
    af={f['family']:f['cohort'] for f in ap['families']}
    if {f['base_family']:f['cohort'] for f in wp['families']}!=af:raise ValueError('Unaligned physical family splits')
    return ad,ap,wd,wp,dict(role=ROLE,a4_provenance_sha256=APROV,a2_complete_sha256=am['complete_sha256'],b2_plan_sha256=wh,b2_complete_sha256=T.DS.sha(wd/'complete.json'),reference_lock_sha256=am['reference_lock_sha256'],source_sha256={r:T.DS.sha(root/r) for r in (*SOURCES,*A4.SOURCES,*W.SOURCES,'scripts/review_v16_adaptation.py')})

def request_features(origins,meta,scale):
    """Known only after the actual response; future oracle mask is for scoring only."""
    s=np.zeros((len(origins),5,4),np.float32); gate=np.ones((len(origins),5),bool); actual=np.zeros_like(gate)
    if 'workload' not in meta:return s,gate,actual
    w=meta['workload'];ev=meta['competing_events']; status=meta['competing_status']; ms=T.DS.PS_PER_MS
    for i,o in enumerate(origins):
        starts=(o+np.arange(5))*5
        if status=='approved':actual[i]=(starts>=w['start_ms'])&(starts<w['end_ms'])
        # At origin exactly on a submission/response, the last sample is earlier.
        if w['memories'] and ev[0]['time_ps']<o*5*ms:
            s[i,:,0]=1 # actual submission observed
            if ev[1]['time_ps']<o*5*ms:
                if ev[1]['kind']=='approved':
                    s[i,:,1]=1;s[i,:,2]=actual[i];s[i,:,3]=w['memories']/8
                    gate[i]=actual[i]
                elif ev[1]['kind']=='rejected':s[i,:,1]=-1;gate[i]=False
                else:raise ValueError('Bad reservation response')
    return s,gate,actual

def windows(trace,meta,scaler,origins=T.ORIGINS):
    sim=meta['config']['simulation'];x,s,r,y=T.inputs(trace,scaler,origins,sim['request_start_ms'],sim['request_end_ms']);scale=float(scaler['target_std'])
    comp=trace.competing_new_pairs.to_numpy(float) if 'competing_new_pairs' in trace else np.zeros(50)
    if not np.isfinite(comp).all() or (comp<0).any() or not np.array_equal(comp,np.rint(comp)):raise ValueError('Invalid competing counts')
    c=np.stack([comp[o-16:o] for o in origins]).astype(np.float32);cy=np.stack([comp[o:o+5] for o in origins]).astype(np.float32)
    req,g,actual=request_features(origins,meta,scale)
    # No dataset identity, fault severity, final admission, or future event timestamps as model inputs.
    x=np.concatenate((x,c[...,None]/scale),axis=2);f=np.concatenate((s,req),axis=2)
    mask=np.stack((s[...,0]>.5,g&(s[...,0]>.5)),axis=-1)
    return x,f,np.stack((r,c),-1),np.stack((y,cy),-1),mask,actual

def collect(root,ad,ap,wd,wp,scaler):
    arrays=[[] for _ in range(6)];rows=[]
    for domain,dest,plan,cases in [('optical',ad,ap,T.DS.CASES),('workload',wd,wp,W.CASES)]:
        for f in plan['families']:
            family=f.get('base_family',f['family'])
            for seed in f['seeds']:
                for case in cases:
                    folder=dest/'families'/f['family'];stem=f'{seed}_{case}';t=pd.read_csv(folder/f'{stem}.csv');m=T.DS.read(folder/f'{stem}.json')
                    T.validate_trace(t,50)
                    cfg=(W.config if domain=='workload' else T.DS.config)(root,f,seed,case)
                    if m['config']!=cfg or m['seed']!=seed or t.run_id.nunique()!=1 or t.run_id.iloc[0]!=m['run_id'] or not t.seed.eq(seed).all():raise ValueError('Trace identity mismatch')
                    if domain=='workload':W.validate(t,m,cfg,W.workload(f,case))
                    if not np.array_equal(t.time_bin_end_ps,np.arange(1,51)*5*T.DS.PS_PER_MS):raise ValueError('Trace timing mismatch')
                    values=windows(t,m,scaler)
                    for a,v in zip(arrays,values):a.append(v)
                    for o in T.ORIGINS:rows.append(dict(domain=domain,cohort=f['cohort'],family=family,seed=seed,case=case,run_id=m['run_id'],forecast_origin_bin=int(o)))
    info=pd.DataFrame(rows);d=tuple(map(np.concatenate,arrays))+(info,)
    if len(info)!=34560 or info.run_id.nunique()!=1152 or info.duplicated(['run_id','forecast_origin_bin']).any():raise ValueError('Inventory mismatch')
    if (d[3][~d[4]]!=0).any():raise ValueError('Target outside known feasible mask')
    for (domain,family,seed,o),z in info.groupby(['domain','family','seed','forecast_origin_bin']):
        plan=ap if domain=='optical' else wp;f=plan['families'][int(family[1:])];boundary=f['start_ms'] if domain=='optical' else f['submit_ms']
        if o*5<=boundary:
            j=z.index.to_numpy()
            for k in (0,1,2,4):
                if len(j)!=4 or not np.array_equal(d[k][j],np.repeat(d[k][j[:1]],4,axis=0)):raise ValueError('Pre-event input leakage')
    return d

def subset(d,cohorts):
    m=d[-1].cohort.isin(cohorts).to_numpy();return tuple(a[m] for a in d[:-1])+(d[-1].loc[m].reset_index(drop=True),)

def splits(d):
    t=subset(d,['train']);s=subset(d,['validation_in_range']);v=subset(d,['validation_in_range','validation_shift'])
    if set(t[-1].family)&set(v[-1].family) or (len(t[-1]),len(s[-1]),len(v[-1]))!=(23040,5760,11520):raise ValueError('Unexpected splits')
    return t,s,v

class ServiceTransformer(nn.Module):
    def __init__(self,scale):
        super().__init__();self.scale=scale
        self.embed=nn.Linear(6,32);self.pos=nn.Parameter(torch.randn(1,16,32)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True,norm_first=True,activation='gelu'),2,norm=nn.LayerNorm(32),enable_nested_tensor=False)
        self.query=nn.Linear(7,32);self.hpos=nn.Parameter(torch.randn(1,5,32)*.02);self.cross=nn.MultiheadAttention(32,4,dropout=.1,batch_first=True);self.norm=nn.LayerNorm(32)
        self.head=nn.Linear(32,2);self.risk=nn.Linear(32,1)
    def forward(self,x,s,mask):
        h=self.encoder(self.embed(x)+self.pos);q=self.query(s)+self.hpos;z=self.norm(q+self.cross(q,h,h,need_weights=False)[0]);return F.softplus(self.head(z))*self.scale*mask,self.risk(z.mean(1)).squeeze(-1)

def loss(model,x,s,y,mask):
    p,r=model(x,s,mask);eligible=mask[:,:,0].sum(1)>=2;zero=(y[:,:,0]*mask[:,:,0]).sum(1)==0
    point=((p-y)/model.scale).square().mean();risk=F.binary_cross_entropy_with_logits(r[eligible],zero[eligible].float()) if eligible.any() else r.sum()*0
    return point+.25*risk

def fit(train,sel,scale,quick):
    if set(train[-1].cohort)!={'train'} or set(sel[-1].cohort)!={'validation_in_range'} or set(train[-1].family)&set(sel[-1].family):raise ValueError('Training leakage')
    torch.manual_seed(SEED);m=ServiceTransformer(scale);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    def tensors(d):return tuple(torch.from_numpy(d[k]) for k in (0,1,3,4))
    loader=DataLoader(TensorDataset(*tensors(train)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED));vt=tensors(sel);curve=[];best=float('inf');state=None;be=0
    for e in range(1, (2 if quick else 30)+1):
        m.train();tr=[]
        for b in loader:
            opt.zero_grad();l=loss(m,*b)
            if not torch.isfinite(l):raise ValueError('Nonfinite loss')
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();tr.append(float(l.detach()))
        m.eval();vl=[]
        with torch.inference_mode():
            for j in range(0,len(vt[0]),128):vl.append(float(loss(m,*(a[j:j+128] for a in vt))))
        v=float(np.mean(vl));curve.append(dict(epoch=e,train_loss=np.mean(tr),in_range_loss=v));print('epoch',e,'fit',round(float(np.mean(tr)),6),'in-range',round(v,6),flush=True)
        if v<best-1e-7:best=v;be=e;state=copy.deepcopy(m.state_dict())
        if e-be>=7:break
    if state is None:raise ValueError('No checkpoint')
    m.load_state_dict(state);return m,pd.DataFrame(curve),be

def predict(m,d):
    p=[];r=[];m.eval()
    with torch.inference_mode():
        for j in range(0,len(d[0]),128):
            a,b=m(*(torch.from_numpy(d[k][j:j+128]) for k in (0,1,4)));p.append(a.numpy());r.append(b.sigmoid().numpy())
    return np.concatenate(p),np.concatenate(r)

def flat(d):return np.concatenate([d[k].reshape(len(d[0]),-1) for k in (0,1)],1)
def risk_labels(d):
    a=d[4][:,:,0];return a.sum(1)>=2,(d[3][:,:,0]*a).sum(1)==0

def trees(train,val,quick):
    tx,vx=flat(train),flat(val);p=np.zeros_like(val[3]);models=[];kw=dict(max_iter=2 if quick else 100,max_leaf_nodes=31,learning_rate=.1,early_stopping=False,random_state=SEED)
    for j in range(5):
        for k in range(2):
            use=train[4][:,j,k];m=HistGradientBoostingRegressor(**kw).fit(tx[use],train[3][use,j,k]);models.append(m);p[:,j,k]=np.maximum(m.predict(vx),0)*val[4][:,j,k]
    e,z=risk_labels(train);r=HistGradientBoostingClassifier(**kw).fit(tx[e],z[e]);return p,r.predict_proba(vx)[:,1],models,r,float(z[e].mean())

def baselines(d,train):
    result={name:np.broadcast_to(p[:,None,:],d[3].shape)*d[4] for name,p in [('last_value',d[2][:,-1,:]),('rolling_5',np.median(d[2][:,-5:,:],axis=1)),('rolling_16',np.median(d[2],axis=1))]}
    # Approved service cold-start rate learned from training only, per requested memory.
    known=train[1][:,:,5]>.5;mem=train[1][:,:,6]*8
    if not known.any():raise ValueError('No admitted training service')
    rate=float(train[3][:,:,1][known].sum()/mem[known].sum())
    p=result['rolling_5'].copy();active=d[1][:,:,5]>.5;mem=d[1][:,:,6]*8
    cold=(d[2][:,-5:,1].sum(1)==0)[:,None];p[:,:,1]=np.where(active&cold,rate*mem,p[:,:,1])*d[4][:,:,1]
    result['schedule_rate']=p;return result

def summarize(d,pred,risk):
    info=d[-1];y=d[3];actual=d[5];n=len(info);b=info.loc[info.index.repeat(5)].reset_index(drop=True).assign(horizon_step=np.tile(np.arange(1,6),n),primary_active=d[4][:,:,0].ravel(),competing_actual_active=actual.ravel(),competing_known_active=d[1][:,:,5].ravel()>0.5)
    rows=[]
    for model,p in pred.items():
        if p.shape!=y.shape or not np.isfinite(p).all() or (p<0).any() or (p[~d[4]]!=0).any():raise ValueError('Invalid predictions')
        for k,target in enumerate(('primary','competing','total')):
            a=y[:,:,k] if k<2 else y.sum(-1);v=p[:,:,k] if k<2 else p.sum(-1);rows.append(b.assign(model=model,target=target,actual=a.ravel(),predicted=v.ravel(),ae=np.abs(v-a).ravel()))
    ledger=pd.concat(rows,ignore_index=True);sums=[];pairs=[]
    for stratum,frame in [('all',ledger),('active_primary',ledger[ledger.primary_active]),('admitted_competing',ledger[ledger.competing_actual_active]),('known_competing',ledger[ledger.competing_known_active])]:
        if frame.empty:continue
        runs=frame.groupby(['domain','cohort','target','family','run_id','model']).ae.mean();fam=runs.groupby(level=[0,1,2,3,5]).mean();summ=fam.groupby(level=[0,1,2,4]).agg(['mean','count']).reset_index();sums.append(summ.assign(stratum=stratum))
        for (dom,coh,targ),g in fam.unstack('model').groupby(level=[0,1,2]):
            for ref in ('joint_histgb','last_value','rolling_5','rolling_16','schedule_rate'):
                v=(g[ref]-g['joint_transformer']).to_numpy();rng=np.random.default_rng(SEED);bs=v[rng.integers(0,len(v),(20000,len(v)))].mean(1);pairs.append(dict(stratum=stratum,domain=dom,cohort=coh,target=targ,reference=ref,gain=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),families=len(v),wins=int((v>0).sum())))
    e,z=risk_labels(d);rr=[];metrics=[]
    for model,p in risk.items():
        if p.shape!=(n,) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probabilities')
        rr.append(info.assign(model=model,eligible=e,zero=z,probability=p))
    rl=pd.concat(rr,ignore_index=True)
    for (dom,c,m),g in rl[rl.eligible].groupby(['domain','cohort','model']):
        z=g.zero.to_numpy(bool);p=g.probability.to_numpy();h=p>=.5;pc=np.clip(p,1e-7,1-1e-7);metrics.append(dict(domain=dom,cohort=c,model=m,windows=len(z),positives=int(z.sum()),brier=np.mean((p-z)**2),log_loss=np.mean(-z.astype(float)*np.log(pc)-(~z).astype(float)*np.log1p(-pc)),ap=average_precision_score(z,p) if z.any() else np.nan,auroc=roc_auc_score(z,p) if len(np.unique(z))==2 else np.nan,sensitivity=h[z].mean() if z.any() else np.nan,fpr=h[~z].mean() if (~z).any() else np.nan))
    return dict(predictions=ledger,point_summary=pd.concat(sums,ignore_index=True),paired=pd.DataFrame(pairs),risk_windows=rl,risk_summary=pd.DataFrame(metrics))

def check_a4_replay(base,archive):
    keys=['run_id','forecast_origin_bin','horizon_step'];a=base[base.domain=='optical'].set_index(keys);b=archive[archive.model=='dynamic_patch_warm'].set_index(keys)
    if a.index.has_duplicates or b.index.has_duplicates or len(a)!=len(b) or not a.index.difference(b.index).empty:raise ValueError('A4 replay keys differ')
    b=b.reindex(a.index)
    if not np.array_equal(a.actual,b.actual) or not np.allclose(a.predicted,b.predicted,atol=2e-4,rtol=0):raise ValueError('A4 replay mismatch')
    return float(np.max(np.abs(a.predicted-b.predicted)))

def save(root,meta,quick,results,model,curve,be,tree,rm,prior,scale):
    dest=root/Path(str(OUT)+('_smoke' if quick else ''));dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(prefix='.v16b3_',dir=dest.parent))
    try:
        for k,v in {**results,'learning_curves':curve}.items():v.to_csv(tmp/f'{k}.csv',index=False,lineterminator='\n')
        torch.save(model.state_dict(),tmp/'joint_transformer.pt');joblib.dump(tree,tmp/'joint_histgb.joblib');joblib.dump(rm,tmp/'joint_tree_risk.joblib')
        report='# V16-B3 — pooled service development only\n\nSmoke: '+str(quick)+'. Separate optical-only and workload-only simulations; no combined interventions. Known primary schedule; competing schedule only after observed approval. Total is sum of point forecasts, not hop-weighted. Risk is primary zero delivery across >=2 scheduled active bins. No calibrated alerts. Reused validation, exploratory family intervals.\n\nOverall MAE:\n'+results['point_summary'].query("stratum=='all'").to_string(index=False)+'\n\nCompeting admitted-step MAE:\n'+results['point_summary'].query("stratum=='admitted_competing' and target=='competing'").to_string(index=False)+'\n\nA4 primary-only comparator:\n'+results['a4_primary_comparison'].to_string(index=False)+'\n\nRisk:\n'+results['risk_summary'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());T.DS.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,seed=SEED,best_epoch=be,scale=scale,train_prevalence=prior,train_windows=23040,validation_windows=11520,software=dict(torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=__import__('sklearn').__version__),training_protocol=dict(epochs=2 if quick else 30,patience=7,batch_size=64,learning_rate=.001,weight_decay=.0001,risk_weight=.25,tree_iterations=2 if quick else 100,device='cpu',threads=4),parameters=sum(p.numel() for p in model.parameters()),output_sha256={p.name:T.DS.sha(p) for p in tmp.iterdir()}));
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);a=p.parse_args();ad,ap,wd,wp,meta=audit(ROOT)
    if a.stage=='audit':print('V16-B3 AUDIT PASSED',meta);return
    if a.stage=='verify':
        m=R.verified(ROOT/OUT)
        if m.get('smoke') is not False or any(m.get(k)!=v for k,v in meta.items()):raise ValueError('B3 provenance mismatch')
        print('V16-B3 VERIFIED — DEVELOPMENT ONLY');return
    quick=a.stage=='smoke';dest=ROOT/Path(str(OUT)+('_smoke' if quick else ''))
    if dest.exists():raise FileExistsError(dest)
    scaler=T.DS.read(ROOT/T.SNAP/T.A.REF/'development/scaler.json');scale=float(scaler['target_std']);torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        d=collect(ROOT,ad,ap,wd,wp,scaler);train,sel,val=splits(d);m,curve,be=fit(train,sel,scale,quick);p,r=predict(m,val);tp,tr,tm,rm,prior=trees(train,val,quick)
        pred={**baselines(val,train),'joint_transformer':p,'joint_histgb':tp};risk=dict(joint_transformer=r,joint_tree=tr,train_prevalence=np.full(len(r),prior))
        # A4 primary-only comparator on both domains; evaluate only primary, never pretend it predicts competing traffic.
        old=CountForecastHead(SharedPatch(),float(scaler['target_mean']),scale,True);old.load_state_dict(torch.load(ROOT/A4.OUT/'dynamic_patch_warm.pt',map_location='cpu',weights_only=True));old.eval();old_data=(val[0][:,:,:5].copy(),val[1][:,:,:3].copy(),None,val[3][:,:,0],val[-1],None)
        oldp=A4.predict(old,'point',old_data,scale)
        res=summarize(val,pred,risk);base=res['predictions'].query("model=='joint_transformer' and target=='primary'").copy();base['model']='a4_primary_only';base['predicted']=oldp.ravel();base['ae']=np.abs(base.predicted-base.actual);replay_error=check_a4_replay(base,pd.read_csv(ROOT/A4.OUT/'predictions.csv'));print('A4 PRIMARY REPLAY VERIFIED:',replay_error);res['predictions']=pd.concat([res['predictions'],base],ignore_index=True)
        res['a4_primary_comparison']=res['predictions'].query("target=='primary' and model in ['a4_primary_only','joint_transformer','joint_histgb']").groupby(['domain','cohort','model','family','run_id']).ae.mean().groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean().reset_index()
    if audit(ROOT)[4]!=meta:raise ValueError('Upstream changed during run')
    save(ROOT,dict(**meta,a4_primary_replay_max_abs_error=replay_error),quick,res,m,curve,be,tm,rm,prior,scale)
if __name__=='__main__':main()
