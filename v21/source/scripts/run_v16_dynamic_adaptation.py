"""V16-A4: dynamic development adaptation with frozen V15 normalization."""
from __future__ import annotations
import argparse, copy, shutil, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as nnf
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import joblib
import run_v16_frozen_transfer as T
from run_v16_frozen_transfer import DS, inputs, regime, ORIGINS, validate_trace
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.transformer_temporal import SharedPatch
from simshift_q.benchmarks.v15_hurdle import JointHurdle
from simshift_q.benchmarks.v15_quantiles import QuantilePatch, pinball, validate_quantiles
from simshift_q.benchmarks.v13_reliability import eligible_zero_target

ROOT=T.ROOT
OUT=Path('results/benchmarks/v16_dynamic_adaptation_development')
ROLE='V16A4_DYNAMIC_ADAPTATION_DEVELOPMENT_ONLY'
SOURCES=('scripts/run_v16_dynamic_adaptation.py','docs/V16A4_DYNAMIC_ADAPTATION.md',T.SCRIPT,T.DOC)
PIN='c7fb19d96460c266779ec53d2dc79370e959397d052dd6752150d6964426834e'
SEED=31

def collect(root,dest,plan,scaler,training=False):
    xx=[];ss=[];rr=[];yy=[];info=[];phys=[]
    for f in plan['families']:
        if (f['cohort']=='train') != training:continue
        for seed in f['seeds']:
            for case in DS.CASES:
                stem=f'{seed}_{case}';folder=dest/'families'/f['family'];trace=pd.read_csv(folder/f'{stem}.csv');meta=DS.read(folder/f'{stem}.json')
                validate_trace(trace,50)
                if meta['config']!=DS.config(root,f,seed,case) or meta['seed']!=seed or trace.seed.nunique()!=1 or int(trace.seed.iloc[0])!=seed or trace.run_id.nunique()!=1 or trace.run_id.iloc[0]!=meta['run_id']:raise ValueError('Trace identity mismatch')
                if not np.array_equal(trace.time_bin_start_ps,np.arange(50)*5*DS.PS_PER_MS) or not np.array_equal(trace.time_bin_end_ps,np.arange(1,51)*5*DS.PS_PER_MS):raise ValueError('Trace bin timing differs')
                sim=meta['config']['simulation'];h,s,r,y=inputs(trace,scaler,ORIGINS,sim['request_start_ms'],sim['request_end_ms'])
                xx.append(h);ss.append(s);rr.append(r);yy.append(y)
                for o in ORIGINS:
                    info.append(dict(cohort=f['cohort'],family=f['family'],seed=seed,case=case,run_id=meta['run_id'],forecast_origin_bin=int(o),regime=regime(o,f['start_ms'],f['end_ms'])))
                phys.extend([[f['delay_ms'],f['coherence_s'],f['request_memory'],f['link_km']]]*len(ORIGINS))
    i=pd.DataFrame(info);x,s,r,y=map(np.concatenate,(xx,ss,rr,yy))
    if len(i)!=(11520 if training else 5760) or i.duplicated(['run_id','forecast_origin_bin']).any() or i.family.nunique()!=(32 if training else 16) or i.run_id.nunique()!=(384 if training else 192):raise ValueError('Unexpected validation inventory')
    # Paired inputs must agree before and at the onset; no fault metadata is provided to a model.
    families={f['family']:f for f in plan['families']}
    for _,g in i.groupby(['family','seed','forecast_origin_bin']):
        j=g.index.to_numpy();f=families[g.family.iloc[0]]
        if int(g.forecast_origin_bin.iloc[0])*5<=f['start_ms'] and (not np.array_equal(x[j],np.repeat(x[j[:1]],4,axis=0)) or not np.array_equal(s[j],np.repeat(s[j[:1]],4,axis=0))):raise ValueError('Pre-event feature divergence')
    return x,s,r,y,i,np.asarray(phys,float)


def audit(root):
    dest,plan,m=T.audit(root)
    if m['complete_sha256']!=PIN:raise ValueError('Unexpected dynamic dataset completion hash')
    if m['source_sha256']!={T.SCRIPT:'15548ab807e4308eff36ef2e19c6d89b5936eaa39b59bfea4c7fb87e5328e14f',T.DOC:'4a79de08c4561cae57f144210d609aa58b58ead1d2b4e98e8a2174c7fa6c0588'}:raise ValueError('Unexpected reviewed A3 source')
    old=root/T.OUT;p=DS.read(old/'provenance.json')
    if any(p.get(k)!=v for k,v in m.items()) or p.get('windows')!=5760:raise ValueError('A3 provenance mismatch')
    if set(p['output_sha256'])|{'provenance.json'}!={f.name for f in old.iterdir()}:raise ValueError('A3 file inventory differs')
    for rel,h in p['output_sha256'].items():
        if Path(rel).name!=rel or DS.sha(old/rel)!=h:raise ValueError('A3 output changed: '+rel)
    return dest,plan,dict(role=ROLE,plan_sha256=m['plan_sha256'],complete_sha256=PIN,reference_lock_sha256=m['reference_lock_sha256'],transfer_provenance_sha256=DS.sha(old/'provenance.json'),source_sha256={r:DS.sha(root/r) for r in SOURCES})


def subset(data,mask):
    x,s,r,y,i,p=data
    return x[mask],s[mask],r[mask],y[mask],i.loc[mask].reset_index(drop=True),p[mask]


def check_splits(train,val):
    ti,vi=train[4],val[4]
    if set(ti.cohort)!={'train'} or set(vi.cohort)!={'validation_in_range','validation_shift'} or set(ti.family)&set(vi.family) or set(ti.run_id)&set(vi.run_id):raise ValueError('Family leakage or wrong cohort')
    return subset(val,vi.cohort.to_numpy()=='validation_in_range')


def loss_for(model,kind,x,s,y,scale):
    a=s[...,0]>.5
    if kind=='point':
        p=(model(x,s)*scale+model.target_mean).clamp_min(0)
        return ((p-y)[a]/scale).square().sum(),int(a.sum())
    if kind=='quantile':return pinball(model(x,s),y)[a].mean(-1).sum()/scale,int(a.sum())
    e=a.sum(1)>=2;z=(y*a).sum(1)==0
    return nnf.binary_cross_entropy_with_logits(model(x,s)[1][e],z[e].float(),reduction='sum'),int(e.sum())


def predict(model,kind,data,scale):
    x,s,_,_,_,_=data;rows=[];model.eval()
    with torch.inference_mode():
        for j in range(0,len(x),128):
            a,b=map(torch.from_numpy,(x[j:j+128],s[j:j+128]));p=model(a,b)
            if kind=='point':p=(p*scale+model.target_mean).clamp_min(0)*(b[...,0]>.5)
            elif kind=='risk':p=p[1].sigmoid()
            rows.append(p.cpu().numpy())
    result=np.concatenate(rows)
    if not np.isfinite(result).all():raise ValueError('Nonfinite prediction')
    if kind=='quantile':validate_quantiles(result,s)
    return result


def fit(model,kind,train,selection,scale,epochs=30,patience=7):
    # No shifted cohort passed to training or checkpoint selection.
    if set(train[4].cohort)!={'train'} or set(selection[4].cohort)!={'validation_in_range'} or set(train[4].family)&set(selection[4].family):raise ValueError('Invalid training partition')
    torch.manual_seed(SEED);model.cpu();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loader=DataLoader(TensorDataset(*(torch.from_numpy(train[k]) for k in (0,1,3))),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    sx,ss,_,sy,_,_=selection;best=float('inf');state=None;be=0;curve=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.;count=0
        for a,b,c in loader:
            opt.zero_grad(set_to_none=True);nloss,n=loss_for(model,kind,a,b,c,scale)
            if not n:continue
            loss=nloss/n
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(nloss.detach());count+=n
        model.eval();vtotal=0.;vn=0
        with torch.inference_mode():
            for j in range(0,len(sx),128):
                a,b,c=map(torch.from_numpy,(sx[j:j+128],ss[j:j+128],sy[j:j+128]));l,n=loss_for(model,kind,a,b,c,scale);vtotal+=float(l);vn+=n
        if not count or not vn:raise ValueError('No eligible steps')
        v=vtotal/vn
        if not np.isfinite(v):raise ValueError('Nonfinite selection loss')
        curve.append(dict(epoch=epoch,train_loss=total/count,in_range_loss=v))
        if v<best-1e-7:best=v;be=epoch;state=copy.deepcopy(model.state_dict())
        if epoch==1 or epoch%5==0:print(f'{kind} epoch {epoch} | fit {total/count:.6f} | in-range {v:.6f}',flush=True)
        if epoch-be>=patience:break
    if state is None:raise ValueError('No checkpoint')
    model.load_state_dict(state);return pd.DataFrame(curve),be


def flat(data):
    x,s=data[:2];return np.concatenate((x.reshape(len(x),-1),s.reshape(len(s),-1)),axis=1)


def fit_trees(train,val,quick=False):
    tx,vx=flat(train),flat(val);ts,ty=train[1],train[3];vs=val[1];pred=[];trees=[]
    for k in range(5):
        a=ts[:,k,0]>.5;m=HistGradientBoostingRegressor(max_iter=2 if quick else 100,max_leaf_nodes=31,learning_rate=.1,early_stopping=False,random_state=SEED)
        m.fit(tx[a],ty[a,k]);trees.append(m);pred.append(np.maximum(m.predict(vx),0)*(vs[:,k,0]>.5))
    e,z=eligible_zero_target(ty,ts);prior=float(z[e].mean())
    if len(np.unique(z[e]))!=2:raise ValueError('Risk training requires both classes')
    risk=HistGradientBoostingClassifier(max_iter=2 if quick else 100,max_leaf_nodes=31,learning_rate=.1,early_stopping=False,random_state=SEED).fit(tx[e],z[e])
    return np.stack(pred,1),risk.predict_proba(vx)[:,1],prior,trees,risk


def adapt(train,val,scaler,initial,quick=False):
    selection=check_splits(train,val);scale=float(scaler['target_std']);mean=float(scaler['target_mean']);pred={};quant={};risk={};models={};curves=[];records=[]
    for name,kind,warm in [('dynamic_patch_scratch','point',False),('dynamic_patch_warm','point',True),('dynamic_quantile_warm','quantile',True),('dynamic_risk_warm','risk',True)]:
        torch.manual_seed(SEED)
        model=CountForecastHead(SharedPatch(),mean,scale,True) if kind=='point' else QuantilePatch(scale) if kind=='quantile' else JointHurdle(mean,scale)
        if warm:model.load_state_dict(initial[kind],strict=True)
        print('Training',name,flush=True);start=time.perf_counter();curve,be=fit(model,kind,train,selection,scale,2 if quick else 30,2 if quick else 7)
        p=predict(model,kind,val,scale);models[name]=model;curves.append(curve.assign(model=name));records.append(dict(model=name,best_epoch=be,epochs=len(curve),seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters())))
        if kind=='point':pred[name]=p
        elif kind=='quantile':quant[name]=p;pred[name]=p[...,1]
        else:risk[name]=p
    pred['dynamic_histgb'],risk['dynamic_tree_risk'],prior,trees,rm=fit_trees(train,val,quick);risk['train_prevalence_risk']=np.full(len(val[0]),prior)
    return pred,quant,risk,models,trees,rm,prior,pd.concat(curves,ignore_index=True),pd.DataFrame(records)


def merge_reference(old,new,keys,fields,expected_models):
    # Validate every reference row against independently constructed targets and metadata.
    if set(old.model)!=set(expected_models):raise ValueError('Archived model inventory differs')
    b=new[new.model==new.model.iloc[0]].set_index(keys)
    if b.index.has_duplicates:raise ValueError('Duplicate current keys')
    for n,g in old.groupby('model'):
        a=g.set_index(keys)
        if a.index.has_duplicates or len(a)!=len(b) or not b.index.difference(a.index).empty:raise ValueError('Reference keys differ: '+n)
        a=a.reindex(b.index)
        for k in fields:
            if not np.array_equal(a[k],b[k]):raise ValueError('Reference truth/metadata differs: '+k)
    if set(old.model)&set(new.model):raise ValueError('Duplicate policy names')
    return pd.concat([old,new],ignore_index=True)


def combine(root,val,pred,quant,risk):
    _,s,_,y,i,_=val;p,q,r=T.ledgers(i,y,s,pred,quant,risk);base=['run_id','forecast_origin_bin'];fields=['cohort','family','seed','case','regime'];folder=root/T.OUT
    p=merge_reference(pd.read_csv(folder/'predictions.csv'),p,base+['horizon_step'],fields+['actual','scheduled_active'],T.POINTS)
    q=merge_reference(pd.read_csv(folder/'quantiles.csv'),q,base+['horizon_step'],fields+['actual','scheduled_active'],('rolling_history_quantile','patchtst_quantile'))
    r=merge_reference(pd.read_csv(folder/'risk_windows.csv'),r,base,fields+['eligible','zero'],T.RISKS)
    return p,q,r


def extra_risk(r):
    rows=[]
    for (cohort,model),g in r[r.eligible].groupby(['cohort','model']):
        z=g.zero.to_numpy(bool);p=g.probability.to_numpy(float);h=p>=.5;tp=(h&z).sum();fp=(h&~z).sum()
        rows.append(dict(cohort=cohort,model=model,prevalence=z.mean(),average_precision=average_precision_score(z,p) if z.any() else np.nan,auroc=roc_auc_score(z,p) if len(np.unique(z))==2 else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,sensitivity=tp/z.sum() if z.any() else np.nan,false_positive_rate=fp/(~z).sum() if (~z).any() else np.nan,predicted_positive=int(h.sum()),brier=g.brier.mean(),log_loss=g.log_loss.mean()))
    return pd.DataFrame(rows)


def adaptation_pairs(point,quant,risk):
    jobs=[(point,['ae'],'patchtst_shared',['dynamic_patch_scratch','dynamic_patch_warm']),
          (point,['ae'],'dynamic_patch_scratch',['dynamic_patch_warm']),
          (point,['ae'],'histgb_history_16',['dynamic_histgb']),
          (point,['ae'],'dynamic_histgb',['dynamic_patch_scratch','dynamic_patch_warm']),
          (point,['ae'],'last_value',['dynamic_patch_scratch','dynamic_patch_warm','dynamic_histgb']),
          (point,['ae'],'rolling_5_median',['dynamic_patch_scratch','dynamic_patch_warm','dynamic_histgb']),
          (quant[quant.scheduled_active>.5],['interval_score','pinball'],'patchtst_quantile',['dynamic_quantile_warm']),
          (risk[risk.eligible],['brier','log_loss'],'joint_transformer_risk',['dynamic_risk_warm','dynamic_tree_risk']),
          (risk[risk.eligible],['brier','log_loss'],'train_prevalence_risk',['dynamic_risk_warm','dynamic_tree_risk'])]
    rows=[]
    for f,metrics,ref,cands in jobs:
        if not set([ref,*cands]).issubset(set(f.model)):continue
        _,paired=T.family_summary(f[f.model.isin([ref,*cands])],metrics,ref);rows.append(paired)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def save(root,meta,quick,ledgers,summaries,result):
    dest=root/Path(str(OUT)+('_smoke' if quick else ''));dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(prefix='.v16a4_',dir=dest.parent))
    try:
        p,q,r=ledgers;_,_,_,models,trees,rm,prior,curves,records=result
        for n,df in [('predictions',p),('quantiles',q),('risk_windows',r),('learning_curves',curves),('training',records),*summaries.items()]:df.to_csv(tmp/f'{n}.csv',index=False,lineterminator='\n')
        for n,m in models.items():torch.save(m.state_dict(),tmp/f'{n}.pt')
        joblib.dump(trees,tmp/'dynamic_histgb.joblib');joblib.dump(rm,tmp/'dynamic_tree_risk.joblib')
        overall=lambda n:summaries[n].query("case=='all' and regime=='all'")
        report='# V16-A4 — dynamic adaptation, DEVELOPMENT ONLY\n\nSmoke: '+str(quick)+'. Train 32 families; in-range 8 for selection; shift 8 for evaluation only. Frozen V14 normalization; no intervention metadata in inputs. Risk outputs raw; threshold 0.5; AP pooled over overlapping eligible windows; not independent samples. Family comparisons exploratory.\n\nTraining prevalence: '+str(prior)+'\n\nOverall MAE:\n'+overall('point_summary').sort_values(['cohort','ae']).to_string(index=False)+'\n\nActive fault regime gains vs rolling 16-bin median:\n'+summaries['active_point_paired'].loc[lambda d: (d.case=='fault_only') & d.candidate.str.startswith('dynamic_')].to_string(index=False)+'\n\nInterval metrics:\n'+overall('interval_summary').to_string(index=False)+'\n\nRisk metrics:\n'+summaries['risk_extra'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());DS.json_write(tmp/'provenance.json',dict(**meta,smoke=quick,train_windows=11520,validation_windows=5760,seed=SEED,training_protocol=dict(epochs=2 if quick else 30,patience=2 if quick else 7,batch_size=64,learning_rate=.001,weight_decay=.0001,tree_iterations=2 if quick else 100,device='cpu',threads=4),software=dict(torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=__import__('sklearn').__version__),output_sha256={f.name:DS.sha(f) for f in tmp.iterdir()}))
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','smoke','train','verify']);a=p.parse_args();root=ROOT
    dest,plan,meta=audit(root)
    if a.stage=='audit':print('V16-A4 AUDIT PASSED',meta);return
    if a.stage=='verify':
        folder=root/OUT;m=DS.read(folder/'provenance.json')
        if any(m.get(k)!=v for k,v in meta.items()) or m.get('smoke') is not False or set(m['output_sha256'])|{'provenance.json'}!={f.name for f in folder.iterdir()}:raise ValueError('A4 provenance mismatch')
        for n,h in m['output_sha256'].items():
            if Path(n).name!=n or DS.sha(folder/n)!=h:raise ValueError('Changed output: '+n)
        print('V16-A4 VERIFIED — DEVELOPMENT ONLY');return
    quick=a.stage=='smoke';out=root/Path(str(OUT)+('_smoke' if quick else ''))
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        frozen=T.Frozen(root/T.SNAP);scaler=frozen.scaler;initial={k:copy.deepcopy(m.state_dict()) for k,m in [('point',frozen.direct),('quantile',frozen.quant),('risk',frozen.joint)]}
        train=collect(root,dest,plan,scaler,True);val=collect(root,dest,plan,scaler,False);check_splits(train,val)
        result=adapt(train,val,scaler,initial,quick);ledgers=combine(root,val,*result[:3]);summary=T.summarize(*ledgers);summary['risk_extra']=extra_risk(ledgers[2]);summary['adaptation_paired']=adaptation_pairs(*ledgers)
    if audit(root)[2]!=meta:raise ValueError('Upstream changed during run')
    save(root,meta,quick,ledgers,summary,result)

if __name__=='__main__':main()
