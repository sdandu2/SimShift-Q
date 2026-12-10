"""V15-D4: direct noncrossing marginal count quantiles. Development only."""
from __future__ import annotations
import json, platform, runpy, shutil, tempfile
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from simshift_q.benchmarks import v15_calibration as C
from simshift_q.models.transformer_temporal import SharedPatch
B=C.B; H=C.H; M=C.M
OUT=Path('results/benchmarks/v15_quantile_development')
SOURCES=(*C.SOURCES,'src/simshift_q/benchmarks/v15_quantiles.py','scripts/run_v15_quantiles.py')
TAUS=(.1,.5,.9); SEED=31
MODEL='patchtst_quantile'; EMPIRICAL='train_empirical_quantile'

class QuantilePatch(SharedPatch):
    """Shared patch encoder and schedule queries, ordered physical-count head."""
    def __init__(self,scale):
        super().__init__()
        if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid target scale')
        self.decoder.head[-1]=nn.Linear(32,3)
        self.register_buffer('scale',torch.tensor(float(scale)))
    def forward(self,x,s):
        self.check(x,s)
        d=self.decoder; tokens=self.encode_channels(x)+self.channel
        q=d.embed(s)+d.position; z,_=d.attention(q,tokens,tokens,need_weights=False)
        r=d.head(d.norm(q+z)); ordered=torch.cat((r[...,:1],r[...,:1]+F.softplus(r[...,1:]).cumsum(-1)),dim=-1)
        return (ordered*self.scale).clamp_min(0)*(s[...,0:1]>.5)

def pinball(q,y):
    err=y.unsqueeze(-1)-q; tau=q.new_tensor(TAUS)
    return torch.maximum(tau*err,(tau-1)*err)

def target(data,split):
    y=data.arrays[split]['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    rounded=np.rint(y)
    if not np.isfinite(y).all() or not np.allclose(y,rounded,atol=2e-5,rtol=0) or (rounded<0).any():raise AssertionError('Expected nonnegative integer targets')
    return rounded.astype(np.float32)

def validate_quantiles(q,s):
    if q.shape!=(*s.shape[:2],3) or not np.isfinite(q).all() or (q<0).any() or (np.diff(q,axis=-1)<0).any() or (q[s[...,0]<=.5]!=0).any():raise AssertionError('Invalid quantile forecast')

def predict(model,x,s):
    model.eval(); chunks=[]
    with torch.inference_mode():
        for i in range(0,len(x),256):chunks.append(model(torch.from_numpy(x[i:i+256]),torch.from_numpy(s[i:i+256])).cpu().numpy())
    q=np.concatenate(chunks);validate_quantiles(q,s);return q

def empirical(y,s,sv):
    rows=[]
    for k in range(5):
        a=y[s[:,k,0]>.5,k]
        if not len(a):raise ValueError('No active training observations for horizon')
        rows.append(np.quantile(a,TAUS,method='inverted_cdf'))
    levels=np.asarray(rows,dtype=np.float32)
    q=levels[None,:,:]*(sv[...,0:1]>.5);validate_quantiles(q,sv);return q,levels

def fit(data,quick=False):
    x,s=B.inputs(data,'train');v,sv=B.inputs(data,'validation');y=target(data,'train');yv=target(data,'validation')
    mask=B.validation_masks(data)['validation_in_range']; scale=float(data.scaler['target_std']);torch.manual_seed(SEED)
    model=QuantilePatch(scale).cpu();cfg=B.load_configuration(data.root)['candidates']['patchtst_condition']
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    loader=DataLoader(TensorDataset(*(torch.from_numpy(a) for a in (x,s,y))),batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(SEED))
    best=float('inf');state=None;best_epoch=0;curve=[]
    for epoch in range(1,(2 if quick else cfg['max_epochs'])+1):
        model.train();total=0.;count=0
        for a,b,c in loader:
            active=b[...,0]>.5
            if not active.any():continue
            opt.zero_grad(set_to_none=True);loss=pinball(model(a,b),c)[active].mean()/scale
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite pinball loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();n=int(active.sum());total+=float(loss.detach())*n;count+=n
        if not count:raise ValueError('No active fitting steps')
        q=predict(model,v[mask],sv[mask]);a=sv[mask,:,0]>.5
        if not a.any():raise ValueError('No active in-range validation steps')
        val=float(pinball(torch.from_numpy(q),torch.from_numpy(yv[mask]))[a].mean())/scale
        curve.append(dict(epoch=epoch,train_pinball=total/count,val_pinball=val))
        if val<best:best=val;best_epoch=epoch;state=deepcopy(model.state_dict())
        if epoch==1 or epoch%5==0:print(f'Quantile epoch {epoch} | train {total/count:.6f} | in-range {val:.6f}',flush=True)
        if epoch-best_epoch>=(2 if quick else cfg['patience']):break
    if state is None:raise RuntimeError('No finite checkpoint')
    model.load_state_dict(state);q=predict(model,v,sv);base,levels=empirical(y,s,sv)
    return model,q,base,levels,pd.DataFrame(curve),best_epoch

def interval_ledger(data,quantiles):
    ix=data.indexes['validation'];s=data.future['validation'];y=target(data,'validation'); mapping=data.manifests['validation'].set_index('run_id').cohort
    rows=[]
    for name,q in quantiles.items():
        validate_quantiles(q,s);lo,mid,hi=np.moveaxis(q,-1,0);err=y[...,None]-q
        loss=np.maximum(np.array(TAUS)*err,(np.array(TAUS)-1)*err)
        # Central nominal 80% marginal interval: inclusive coverage for discrete counts.
        covered=(lo<=y)&(y<=hi);width=hi-lo;score=width+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)
        rows.append(pd.DataFrame(dict(model=name,run_id=np.repeat(ix.run_id.to_numpy(),5),forecast_origin_bin=np.repeat(ix.forecast_origin_bin.to_numpy(),5),horizon_step=np.tile(np.arange(1,6),len(ix)),seed=np.repeat(H.family_ids(data,'validation'),5),cohort=np.repeat(ix.run_id.map(mapping).to_numpy(),5),scheduled_active=s[...,0].reshape(-1),actual=y.ravel(),q10=lo.ravel(),q50=mid.ravel(),q90=hi.ravel(),covered=covered.ravel(),width=width.ravel(),interval_score=score.ravel(),pinball=loss.mean(-1).ravel(),pinball_q10=loss[...,0].ravel(),pinball_q50=loss[...,1].ravel(),pinball_q90=loss[...,2].ravel(),below_lower=(y<lo).ravel(),above_upper=(y>hi).ravel())))
    return pd.concat(rows,ignore_index=True)

METRICS=['covered','width','interval_score','pinball','pinball_q10','pinball_q50','pinball_q90','below_lower','above_upper']
def summarize(ledger):
    active=ledger[ledger.scheduled_active>.5]
    family=active.groupby(['cohort','model','seed'],as_index=False)[METRICS].mean()
    pooled=active.groupby(['cohort','model'],as_index=False)[METRICS].mean()
    horizon=active.groupby(['cohort','model','horizon_step'],as_index=False)[METRICS].mean()
    pairs=[]
    for cohort,g in family.groupby('cohort'):
        for metric in ('pinball','interval_score'):
            w=g.pivot(index='seed',columns='model',values=metric)
            if w.isna().any().any():raise AssertionError('Unpaired interval families')
            delta=(w[EMPIRICAL]-w[MODEL]).to_numpy();rng=np.random.default_rng(SEED);draws=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
            pairs.append(dict(cohort=cohort,metric=metric,gain=delta.mean(),ci_lower_95=np.quantile(draws,.025),ci_upper_95=np.quantile(draws,.975),family_win_fraction=(delta>0).mean(),families=len(delta)))
    return pooled,family,horizon,pd.DataFrame(pairs)

def load(root):
    data,refs,h,j,folder=M.load_reviewed(root);d=root/C.OUT;p=json.loads((d/'provenance.json').read_text(encoding='utf-8'))
    if p['role']!='V15D3_DEVELOPMENT_ONLY' or p['quick_smoke'] is not False or p['epochs']!=20 or p['seed']!=SEED or set(p['source_sha256'])!=set(C.SOURCES) or p['d1_provenance_sha256']!=B.hash_file(folder/'provenance.json'):raise AssertionError('Expected full D3 provenance')
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'));api['check_hashes'](root,p['source_sha256']);api['check_hashes'](d,p['output_sha256'])
    ledger=pd.read_csv(d/'predictions.csv');expected=set(M.REFS)|set(M.NEW)|set(C.NEW)
    if set(ledger.model)!=expected:raise AssertionError('D3 models differ')
    result=M.align_predictions(data,{k:refs[k] for k in H.REFERENCES},ledger[ledger.model.isin(M.REFS)])
    for k in refs:
        if not np.allclose(result[k],refs[k],rtol=0,atol=1e-6):raise AssertionError('D1 reference differs')
    for n in (*M.NEW,*C.NEW):
        part=ledger[ledger.model.isin(H.REFERENCES)&(ledger.model!=H.BASE)]
        result[n]=H.align_forecasts(data,{},pd.concat([part,ledger[ledger.model==n].assign(model=H.BASE)],ignore_index=True))[H.BASE]
    return data,result

def develop(data,refs,quick=False):
    model,q,base,levels,curve,epoch=fit(data,quick);ledger=interval_ledger(data,{MODEL:q,EMPIRICAL:base});pool,fam,hor,ip=summarize(ledger)
    scores,cohort,predictions,horizon=B.score_development(data,dict(refs,**{MODEL:q[...,1],EMPIRICAL:base[...,1]}));B._validate_run_alignment(scores,set(refs)|{MODEL,EMPIRICAL})
    paired=pd.concat([B.paired_family_gains(scores,base=n,comparison=MODEL,n_boot=2000,seed=SEED) for n in (*refs,EMPIRICAL)],ignore_index=True)
    return dict(model=model,quick=quick,levels=levels,scaler=data.scaler,best_epoch=epoch,curve=curve,scores=scores,cohort=cohort,predictions=predictions,horizon_mae=horizon,paired_gains=paired,quantiles=ledger,interval_metrics=pool,interval_family=fam,interval_horizon=hor,interval_paired=ip)

def destination(root,quick):return root/OUT.with_name(OUT.name+('_smoke' if quick else ''))
def save(root,r):
    dest=destination(root,r['quick']);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    stage=Path(tempfile.mkdtemp(prefix='.v15d4_',dir=dest.parent))
    try:
        torch.save(r['model'].state_dict(),stage/'quantile.pt')
        for n in ('curve','scores','cohort','predictions','horizon_mae','paired_gains','quantiles','interval_metrics','interval_family','interval_horizon','interval_paired'):r[n].to_csv(stage/f'{n}.csv',index=False,lineterminator='\n')
        (stage/'scaler.json').write_text(json.dumps(r['scaler'],indent=2),encoding='utf-8');(stage/'empirical.json').write_text(json.dumps(dict(taus=TAUS,levels=r['levels'].tolist())),encoding='utf-8')
        text='# V15-D4 direct marginal quantiles — DEVELOPMENT ONLY\n\nOrdered nonnegative count quantiles; active-only pinball, in-range checkpoint selection, seed 31, same common origins. Empirical quantiles use active training counts by horizon. Median versus point models also changes objective and output head; no attribution to a single change. Inclusive 80% marginal interval coverage is not simultaneous horizon coverage or guaranteed calibration; discrete counts can overcover. No calibration on validation. Pooled active metrics and family-level exploratory paired bootstrap comparisons. Smoke is not an accuracy benchmark.\n\n## Median point forecasts\n\n'+r['cohort'].to_string(index=False)+'\n\n## Active marginal intervals\n\n'+r['interval_metrics'].to_string(index=False)+'\n\n## Paired interval gains\n\n'+r['interval_paired'].to_string(index=False)+'\n'
        (stage/'REPORT.md').write_text(text,encoding='utf-8')
        p=dict(role='V15D4_DEVELOPMENT_ONLY',quick_smoke=r['quick'],seed=SEED,taus=TAUS,best_epoch=r['best_epoch'],device='cpu',d3_provenance_sha256=B.hash_file(root/C.OUT/'provenance.json'),source_sha256={n:B.hash_file(root/n) for n in SOURCES},software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),output_sha256={f.relative_to(stage).as_posix():B.hash_file(f) for f in sorted(stage.rglob('*')) if f.is_file()})
        (stage/'provenance.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest

def run(root,action):
    root=Path(root).resolve();quick=action=='smoke'
    if action not in ('audit','smoke','train'):raise ValueError(action)
    if action!='audit' and destination(root,quick).exists():raise FileExistsError(destination(root,quick))
    data,refs=load(root);print('V15-D4 DEVELOPMENT ONLY — matched D3 references verified',len(refs),flush=True)
    if action=='audit':return None,None
    r=develop(data,refs,quick);return r,save(root,r)
