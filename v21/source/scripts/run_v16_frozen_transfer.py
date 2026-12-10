"""V16-A3: frozen V15 transfer to dynamic optical scenarios, development only."""
from __future__ import annotations
import argparse, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
import run_v16_dynamic_dataset as DS
from simshift_q.benchmarks import v15_foundations as F, v15_lightweight as A, v14_adaptive as D
from simshift_q.benchmarks.v13_reliability import predict_zero_risk, eligible_zero_target
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.lightweight_temporal import build_backbone
from simshift_q.evaluation.v2_experiment import make_future_schedule
from simshift_q.simulation.trace_export import validate_trace

ROOT=Path(__file__).resolve().parents[1]; OUT=Path('results/benchmarks/v16_frozen_transfer_development')
REF=Path('results/benchmarks/v15_reference_frozen'); SNAP=REF/'snapshot'
PLAN='b989c6dd8826d8978967d60ea970a92187f12147406aefe949ddec22de5c68c6'
ROLE='V16A3_FROZEN_TRANSFER_DEVELOPMENT_ONLY'; ORIGINS=np.arange(16,46); HISTORY=('new_delivered_pairs','r1_nonraw_fraction','r2_nonraw_fraction','r3_nonraw_fraction','recent_deliveries_mean_3')
SCRIPT='scripts/run_v16_frozen_transfer.py'; DOC='docs/V16A3_FROZEN_TRANSFER.md'
POINTS=('rolling_history_quantile','last_value','rolling_5_median','patchtst_shared','patchtst_external_hurdle','patchtst_quantile','tcn','histgb_history_16','hurdle_history')
RISKS=('joint_transformer_risk','history_risk','physics_risk')


def audit(root):
    dest,p,h=DS.load_plan(root,False)
    if h!=PLAN:raise ValueError('Unexpected V16-A2 plan')
    DS.verify_complete(dest,p,h)
    lock=DS.read(root/REF/'lock.json') # DS.load_plan already runs the pinned V15 verifier
    for rel,expected in lock['files'].items():
        if rel.startswith(('src/simshift_q/','configs/','scripts/')) and DS.sha(root/rel)!=expected:raise ValueError(f'Live frozen source differs: {rel}')
    return dest,p,dict(role=ROLE,training=False,plan_sha256=h,complete_sha256=DS.sha(dest/'complete.json'),reference_lock_sha256=DS.sha(root/REF/'lock.json'),source_sha256={r:DS.sha(root/r) for r in (SCRIPT,DOC)})


def inputs(trace,scaler,origins,start=20.,end=230.):
    """Only measured history and planned request interval. No intervention fields."""
    origins=np.asarray(origins,dtype=int)
    if len(trace)!=50 or not np.array_equal(trace.bin_index,np.arange(1,51)) or (origins<16).any() or (origins>45).any():raise ValueError('Invalid trace or origin')
    raw=trace.new_delivered_pairs.to_numpy(dtype=float)
    if not np.isfinite(raw).all() or (raw<0).any() or not np.array_equal(raw,np.rint(raw)):raise ValueError('Invalid deliveries')
    features=trace[list(HISTORY[:4])].copy()
    features[HISTORY[4]]=trace.new_delivered_pairs.rolling(3,min_periods=1).mean().astype(np.float32)
    ix=[scaler['input_columns'].index(c) for c in HISTORY]
    mean=np.asarray(scaler['feature_mean'])[ix];std=np.asarray(scaler['feature_std'])[ix]
    if scaler['fit_split']!='train' or not np.isfinite(std).all() or (std<=0).any():raise ValueError('Invalid frozen scaler')
    vals=((features.to_numpy(float)-mean)/std).astype(np.float32)
    if not np.isfinite(vals).all():raise ValueError('Invalid observations')
    h=np.stack([vals[o-16:o] for o in origins]);r=np.stack([raw[o-16:o] for o in origins]).astype(np.float32)
    y=np.stack([raw[o:o+5] for o in origins]).astype(np.float32)
    idx=pd.DataFrame(dict(run_id='one',forecast_origin_bin=origins,first_target_bin=origins+1,last_target_bin=origins+5))
    sched=make_future_schedule(idx,pd.DataFrame([dict(run_id='one',request_start_ms=start,request_end_ms=end)]),horizon=5,time_bin_ms=5.,duration_ms=250.)
    return h,sched,r,y


def regime(origin,start,end):
    t=origin*5
    # At exact event time, the last observation precedes the event.
    if t<=start<t+25:return 'onset_boundary'
    if t<=end<t+25:return 'recovery_boundary'
    if t+25<=start:return 'pre'
    if t>start and t+25<=end:return 'degraded'
    if t>end:return 'recovered'
    raise ValueError('Unexpected phase geometry')


def collect(root,dest,plan,scaler):
    xx=[];ss=[];rr=[];yy=[];info=[];phys=[]
    for f in plan['families']:
        if f['cohort']=='train':continue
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
    if len(i)!=5760 or i.duplicated(['run_id','forecast_origin_bin']).any() or i.family.nunique()!=16 or i.run_id.nunique()!=192:raise ValueError('Unexpected validation inventory')
    # Paired inputs must agree before and at the onset; no fault metadata is provided to a model.
    families={f['family']:f for f in plan['families']}
    for _,g in i.groupby(['family','seed','forecast_origin_bin']):
        j=g.index.to_numpy();f=families[g.family.iloc[0]]
        if int(g.forecast_origin_bin.iloc[0])*5<=f['start_ms'] and (not np.array_equal(x[j],np.repeat(x[j[:1]],4,axis=0)) or not np.array_equal(s[j],np.repeat(s[j[:1]],4,axis=0))):raise ValueError('Pre-event feature divergence')
    return x,s,r,y,i,np.asarray(phys,float)


class Frozen:
    def __init__(self,snap):
        self.snap=snap;dev=snap/A.REF/'development';self.scaler=DS.read(dev/'scaler.json');self.physics_scaler=DS.read(dev/'physics_scaler.json')
        scale=self.scaler;m=float(scale['target_mean']);d=float(scale['target_std']);H=F.H;Q=F.Q
        def load(model,path):
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True);return model.eval()
        self.direct=load(CountForecastHead(H.SharedPatch(),m,d,True),snap/F.B.OUT/'models/patchtst_shared.pt')
        self.conditional,self.joint=Q.M.load_models(self,snap/H.OUT)
        self.quant=load(Q.QuantilePatch(d),snap/Q.OUT/'quantile.pt')
        self.tcn=load(CountForecastHead(build_backbone('tcn'),m,d,True),snap/A.OUT/'models/tcn.pt')
        self.history_risk=joblib.load(dev/'models/risk_history.joblib');self.physics_risk=joblib.load(dev/'models/risk_physics.joblib')
        self.tree=joblib.load(dev/'models/expert_history.joblib');self.positive=joblib.load(dev/'models/expert_conditional_positive.joblib')

    def predict(self,x,s,r,physical):
        if x.shape!=(len(s),16,5) or s.shape!=(len(x),5,3) or r.shape!=(len(x),16) or physical.shape!=(len(x),4):raise ValueError('Input shapes differ')
        with torch.inference_mode():
            def chunks(model):
                return np.concatenate([model(torch.from_numpy(x[j:j+32]),torch.from_numpy(s[j:j+32])).numpy() for j in range(0,len(x),32)])
            def count(model):return F.B.physical_counts(chunks(model),self.scaler,s)
            direct=count(self.direct);cond=count(self.conditional);tcn=count(self.tcn);q=chunks(self.quant)
            jp=np.concatenate([self.joint(torch.from_numpy(x[j:j+32]),torch.from_numpy(s[j:j+32]))[1].sigmoid().numpy() for j in range(0,len(x),32)])
        h=np.concatenate((x.reshape(len(x),-1),s.reshape(len(s),-1)),axis=1).astype(np.float32)
        hp=predict_zero_risk(*self.history_risk,h)[1]
        delay,coh,mem,length=physical.T;ph=np.column_stack((np.log10(delay)-np.log10(1000*coh),np.log10(length/200)-np.log10(1000*coh),mem,length))
        pscale=self.physics_scaler;ph=((ph-pscale['mean'])/pscale['std']).astype(np.float32)
        pp=predict_zero_risk(*self.physics_risk,np.concatenate((s.reshape(len(s),-1),ph),axis=1))[1]
        ht=np.concatenate((h,np.zeros((len(h),4),np.float32)),axis=1);tree=D.predict_expert(self.tree,ht,self.scaler,s);pos=D.predict_expert(self.positive,ht,self.scaler,s)
        e=D.known_eligibility(s);rolling=F.rolling(r,s);active=s[...,0]>.5
        pred=dict(rolling_history_quantile=rolling[...,1],last_value=r[:,-1:]*active,rolling_5_median=np.median(r[:,-5:],axis=1)[:,None]*active,patchtst_shared=direct,patchtst_external_hurdle=D.hurdle(direct,cond,hp,e,s),patchtst_quantile=q[...,1],tcn=tcn,histgb_history_16=tree,hurdle_history=D.hurdle(tree,pos,hp,e,s))
        quant=dict(rolling_history_quantile=rolling,patchtst_quantile=q);risk=dict(joint_transformer_risk=jp,history_risk=hp,physics_risk=pp)
        for a in pred.values():
            if a.shape!=active.shape or not np.isfinite(a).all() or (a<0).any() or (a[~active]!=0).any():raise ValueError('Invalid point forecast')
        for a in quant.values():F.Q.validate_quantiles(a,s)
        for a in risk.values():
            if a.shape!=(len(x),) or not np.isfinite(a).all() or (a<0).any() or (a>1).any():raise ValueError('Invalid risk')
        return pred,quant,risk


def replay(root,model):
    # Rebuild the original V14 tensors with the unchanged historical pipeline.
    data,_,_=A.load_reference(root);x,s=F.B.inputs(data,'validation');raw=F.history(data);idx=data.indexes['validation'];man=data.manifests['validation'];snap=model.snap
    if len(idx)!=4224:raise ValueError('Original replay workload differs')
    # Check the new feature extraction on one actual original run from each cohort.
    for _,group in man.groupby('cohort'):
        row=group.iloc[0];mask=idx.run_id==row.run_id;tr=pd.read_csv(root/row.raw_csv)
        hx,hs,hr,_=inputs(tr,model.scaler,idx.loc[mask,'forecast_origin_bin'].to_numpy(),row.request_start_ms,row.request_end_ms)
        if not np.allclose(hx,x[mask],atol=2e-5,rtol=0) or not np.array_equal(hs,s[mask]) or not np.array_equal(hr,raw[mask]):raise ValueError('New feature builder differs on original data')
    physical=man.set_index('run_id').reindex(idx.run_id)[['classical_delay_ms','coherence_time_s','request_memory_size','quantum_link_length_km']].to_numpy(float)
    pred,q,risk=model.predict(x,s,raw,physical)
    order=pd.MultiIndex.from_arrays([np.repeat(idx.run_id.to_numpy(),5),np.repeat(idx.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(idx))],names=F.B.KEYS)
    ledger=pd.read_csv(snap/F.OUT/'predictions.csv');ql=pd.read_csv(snap/F.OUT/'quantiles.csv');errs={}
    def check(name,a,b,tol):
        if a.shape!=b.shape or not np.isfinite(b).all() or not np.allclose(a,b,atol=tol,rtol=0):raise ValueError(f'Frozen replay mismatch: {name}')
        errs[name]=float(np.max(np.abs(a-b)))
    for n,a in pred.items():
        if n=='rolling_5_median':continue # new no-fit baseline
        g=ledger[ledger.model==n].set_index(F.B.KEYS)
        if len(g)!=len(order) or g.index.has_duplicates or not order.difference(g.index).empty:raise ValueError('Point replay keys differ')
        check(n,a,g.reindex(order).predicted.to_numpy().reshape(-1,5),2e-4)
    for n,a in q.items():check(n+'_quantiles',a,F.aligned_q(data,ql,n),2e-4)
    led=pd.read_csv(snap/F.H.OUT/'risk_windows.csv')
    for n,variant in [('joint_transformer_risk','joint_raw'),('history_risk','history')]:
        g=F.H.align_risk(data,led[led.risk_variant==variant].assign(risk_variant='history'))
        check(n,risk[n],g.calibrated_probability.to_numpy(),2e-5)
    led=pd.read_csv(snap/A.REF/'development/risk_windows.csv');g=F.H.align_risk(data,led[led.risk_variant=='physics'].assign(risk_variant='history'))
    check('physics_risk',risk['physics_risk'],g.calibrated_probability.to_numpy(),2e-5)
    return errs


def ledgers(info,y,s,pred,qs,risk):
    n=len(info);base=info.loc[info.index.repeat(5)].reset_index(drop=True).assign(horizon_step=np.tile(np.arange(1,6),n),actual=y.ravel(),scheduled_active=s[...,0].ravel())
    point=pd.concat([base.assign(model=k,predicted=a.ravel(),ae=np.abs(a-y).ravel(),bias=(a-y).ravel()) for k,a in pred.items()],ignore_index=True)
    quant=[]
    for k,q in qs.items():
        lo,med,hi=q.transpose(2,0,1);err=y[...,None]-q;pin=np.maximum(err*np.array([.1,.5,.9]),err*np.array([-.9,-.5,-.1])).mean(-1)
        score=hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)
        quant.append(base.assign(model=k,q10=lo.ravel(),q50=med.ravel(),q90=hi.ravel(),covered=((y>=lo)&(y<=hi)).ravel(),width=(hi-lo).ravel(),interval_score=score.ravel(),pinball=pin.ravel()))
    eligible,zero=eligible_zero_target(y,s,min_active_bins=2);r=[]
    for k,a in risk.items():
        p=np.clip(a.astype(float),1e-7,1-1e-7);r.append(info.assign(model=k,eligible=eligible,zero=zero,probability=a,brier=(a-zero)**2,log_loss=-zero*np.log(p)-(1-zero)*np.log1p(-p)))
    return point,pd.concat(quant,ignore_index=True),pd.concat(r,ignore_index=True)


def family_summary(frame,metrics,reference):
    # Run average first, then family average; equal independent family weights.
    keys=['cohort','family','run_id']+[k for k in ('forecast_origin_bin','horizon_step') if k in frame]
    ref=frame[frame.model==reference].set_index(keys).index
    if ref.has_duplicates:raise ValueError('Unpaired duplicate reference keys')
    for name,g in frame.groupby('model'):
        ix=g.set_index(keys).index
        if ix.has_duplicates or len(ix)!=len(ref) or not ref.difference(ix).empty:raise ValueError(f'Unpaired model keys: {name}')
    rows=[];pairs=[]
    for cases in ('all','fault_only',*DS.CASES):
        g=frame if cases=='all' else frame[frame.case!='sham'] if cases=='fault_only' else frame[frame.case==cases]
        for phase in ('all','pre','onset_boundary','degraded','recovery_boundary','recovered'):
            z=g if phase=='all' else g[g.regime==phase]
            if z.empty:continue
            runs=z.groupby(['cohort','family','run_id','model'],as_index=False)[metrics].mean()
            fam=runs.groupby(['cohort','family','model'],as_index=False)[metrics].mean()
            for c,a in fam.groupby('cohort'):
                for name,b in a.groupby('model'):
                    rows.append(dict(cohort=c,case=cases,regime=phase,model=name,families=len(b),**b[metrics].mean().to_dict()))
                if cases not in ('all','fault_only'):continue
                for metric in metrics:
                    w=a.pivot(index='family',columns='model',values=metric)
                    if w.isna().any().any() or reference not in w:raise ValueError('Unpaired family scores')
                    for candidate in w.columns:
                        if candidate==reference:continue
                        v=(w[reference]-w[candidate]).to_numpy();rng=np.random.default_rng(31);draw=v[rng.integers(0,len(v),(20000,len(v)))].mean(1)
                        pairs.append(dict(cohort=c,case=cases,regime=phase,metric=metric,reference=reference,candidate=candidate,gain=v.mean(),ci_lower_95=np.quantile(draw,.025),ci_upper_95=np.quantile(draw,.975),families=len(v),wins=int((v>0).sum())))
    return pd.DataFrame(rows),pd.DataFrame(pairs)


def summarize(point,q,r):
    allp,pair=family_summary(point,['ae'],'rolling_history_quantile');active,apair=family_summary(point[point.scheduled_active>.5],['ae'],'rolling_history_quantile')
    interval,ipair=family_summary(q[q.scheduled_active>.5],['interval_score','pinball','covered','width'],'rolling_history_quantile')
    risk,rpair=family_summary(r[r.eligible],['brier','log_loss'],'history_risk')
    # Interval coverage and width are not ordered utility metrics; do not report gains for those.
    ipair=ipair[ipair.metric.isin(['interval_score','pinball'])]
    eligible=r[r.eligible];pool=[]
    for (c,m),g in eligible.groupby(['cohort','model']):
        z=g.zero.to_numpy(bool);p=g.probability.to_numpy()>=.5
        pool.append(dict(cohort=c,model=m,windows=len(g),zero_prevalence=z.mean(),sensitivity=p[z].mean() if z.any() else np.nan,false_positive_rate=p[~z].mean() if (~z).any() else np.nan,brier=g.brier.mean(),log_loss=g.log_loss.mean()))
    return dict(point_summary=allp,point_paired=pair,active_point_summary=active,active_point_paired=apair,interval_summary=interval,interval_paired=ipair,risk_summary=risk,risk_paired=rpair,risk_pooled=pd.DataFrame(pool))


def save(root,meta,point,q,r,summary,errs):
    dest=root/OUT
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16a3_',dir=dest.parent))
    try:
        for name,df in [('predictions',point),('quantiles',q),('risk_windows',r),*summary.items()]:df.to_csv(tmp/f'{name}.csv',index=False,lineterminator='\n')
        show=summary['point_summary'].query("case=='all' and regime=='all'").sort_values(['cohort','ae']);p=summary['active_point_paired'].query("case=='fault_only' and candidate=='patchtst_external_hurdle'");qshow=summary['interval_summary'].query("case=='all' and regime=='all'")
        report='# V16-A3 — frozen transfer, DEVELOPMENT ONLY\n\nNo fitting, calibration, simulation or final test. 192 validation runs / 16 families / 5760 windows, origins 16–45. The V16 training cohort is unused for inference or selection. Model inputs: past observations and known request schedule only; physics risk additionally gets nominal configuration. Intervention metadata labels analysis strata only. Boundary windows include the origin exactly at the event (last observation is before the event). Run then family average, exploratory 20,000 family bootstrap draws; no multiplicity adjustment. No claim of predicting unannounced shocks. Quantile scores on scheduled-active steps; risk eligible when >=2 active bins. Original V15 16-bin history includes a trailing 3-bin mean reaching up to two earlier bins. Foundation models deferred.\n\nOverall MAE (equal run/family weight):\n'+show.to_string(index=False)+'\n\nActive-step external hurdle gain against rolling history, fault runs only:\n'+p.to_string(index=False)+'\n\nInterval metrics:\n'+qshow.to_string(index=False)+'\n\nPooled eligible-window risk:\n'+summary['risk_pooled'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());DS.json_write(tmp/'provenance.json',dict(**meta,replay_max_abs_error=errs,windows=len(r)//len(RISKS),output_sha256={f.name:DS.sha(f) for f in tmp.iterdir()}))
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['audit','evaluate','verify']);args=parser.parse_args();root=ROOT
    dest,plan,meta=audit(root)
    if args.stage=='audit':print('V16-A3 AUDIT PASSED — DEVELOPMENT ONLY',meta);return
    if args.stage=='verify':
        p=DS.read(root/OUT/'provenance.json')
        if any(p[k]!=v for k,v in meta.items()) or p['windows']!=5760 or {f.name for f in (root/OUT).iterdir()}!=set(p['output_sha256'])|{'provenance.json'}:raise ValueError('Output provenance mismatch')
        for rel,h in p['output_sha256'].items():
            if DS.sha(root/OUT/rel)!=h:raise ValueError(f'Output changed: {rel}')
        print('V16-A3 VERIFIED: 5760 windows; development only');return
    if (root/OUT).exists():raise FileExistsError(root/OUT)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        model=Frozen(root/SNAP);errs=replay(root,model);print('V15 REPLAY VERIFIED:',errs,flush=True)
        x,s,raw,y,i,phys=collect(root,dest,plan,model.scaler);pred,q,r=model.predict(x,s,raw,phys)
    point,q,r=ledgers(i,y,s,pred,q,r);summary=summarize(point,q,r)
    if audit(root)[2]!=meta:raise ValueError('Source or dataset changed during inference')
    save(root,meta,point,q,r,summary,errs)

if __name__=='__main__':main()
