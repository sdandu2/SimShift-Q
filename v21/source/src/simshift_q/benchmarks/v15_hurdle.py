"""V15-D1 development: conditional and joint transformer hurdle on matched V14 origins."""
from __future__ import annotations
import json, runpy, shutil, tempfile, time, platform
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from simshift_q.benchmarks import v15_transformers as B
from simshift_q.benchmarks.v14_adaptive import labels, family_ids, hurdle, risk_metrics
from simshift_q.benchmarks.v13_reliability import attenuation
from simshift_q.models.transformer_temporal import SharedPatch
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.feature_training import fit_feature_model, predict_feature_model

OUT=Path('results/benchmarks/v15_transformer_hurdle_development')
REVIEWED='d1531f856a6d68b14a121fb6d7afc126ccb6a76009afd23fcd15c640e6f2e55b'
BASE='patchtst_shared'
REFERENCES=(*B.REFERENCES,*B.ARCHITECTURES)
POLICIES=('patchtst_attenuate_history_1p0','patchtst_external_hurdle','patchtst_joint_hurdle')
SOURCES=tuple(dict.fromkeys((*B.SOURCES,'src/simshift_q/benchmarks/v14_adaptive.py','src/simshift_q/benchmarks/v13_reliability.py','src/simshift_q/benchmarks/v15_hurdle.py','scripts/run_v15_hurdle.py')))


def align_forecasts(data, refs, ledger):
    # Reconstruct current keys and truth independently; do not rely on CSV order.
    expected=B.score_development(data,{BASE:np.zeros_like(data.arrays['validation']['y'])})[2]
    expected=expected.set_index(B.KEYS)
    if expected.index.has_duplicates or set(ledger.model)!=set(REFERENCES):raise AssertionError('V15-B prediction ledger schema differs')
    # score_development groups by cohort, whereas inference follows the input index.
    ix=data.indexes['validation']
    order=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=B.KEYS)
    expected=expected.reindex(order)
    if expected.actual.isna().any():raise AssertionError('Missing expected keys')
    result={}
    for name in REFERENCES:
        p=ledger[ledger.model==name].set_index(B.KEYS)
        if p.index.has_duplicates or len(p)!=len(order) or not p.index.difference(order).empty or not order.difference(p.index).empty:raise AssertionError(f'Forecast keys differ: {name}')
        p=p.reindex(order)
        if not np.array_equal(p.cohort,expected.cohort) or not np.array_equal(p.scheduled_active,expected.scheduled_active) or not np.allclose(p.actual,expected.actual,rtol=0,atol=2e-5):raise AssertionError(f'Forecast truth/schedule differs: {name}')
        v=p.predicted.to_numpy(np.float32).reshape(-1,5)
        if not np.isfinite(v).all() or (v<0).any() or (v[data.future['validation'][:,:,0]==0]!=0).any():raise AssertionError(f'Invalid forecast: {name}')
        if name in refs and not np.allclose(v,refs[name],rtol=0,atol=1e-6):raise AssertionError(f'Upstream forecast differs: {name}')
        result[name]=v
    return result


def align_risk(data,ledger):
    e,z=labels(data,'validation');ix=data.indexes['validation'];keys=['run_id','forecast_origin_bin']
    expected=pd.MultiIndex.from_frame(ix[keys]);r=ledger[ledger.risk_variant=='history'].set_index(keys)
    if expected.has_duplicates or r.index.has_duplicates or len(r)!=len(expected) or not r.index.difference(expected).empty or not expected.difference(r.index).empty:raise AssertionError('Risk keys differ')
    r=r.reindex(expected)
    cohort=ix.run_id.map(data.manifests['validation'].set_index('run_id').cohort).to_numpy()
    if not np.array_equal(r.eligible,e) or not np.array_equal(r.zero_label,z) or not np.array_equal(r.cohort,cohort) or not np.array_equal(r.seed,family_ids(data,'validation')):raise AssertionError('Risk labels/cohorts differ')
    for name in ('raw_probability','calibrated_probability'):
        if not np.isfinite(r[name]).all() or not r[name].between(0,1).all():raise AssertionError('Invalid archived risk probability')
    return r.reset_index()


def load_reference(root):
    root=Path(root).resolve();data,refs,lock=B.load_reference(root);folder=root/B.OUT
    path=folder/'provenance.json'
    if B.hash_file(path)!=REVIEWED:raise AssertionError('V15-B provenance is not the reviewed full run')
    p=json.loads(path.read_text(encoding='utf-8'))
    if p['role']!='V15B_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST' or p['quick_smoke'] is not False or p['seed']!=B.SEED or p['history_bins']!=16 or p['horizon_bins']!=5 or p['forecast_origin_bins']!=[24,45] or p['v14_plan_sha256']!=B.EXPECTED_PLAN_SHA256:raise AssertionError('V15-B protocol differs')
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'))
    if set(p['source_sha256'])!=set(B.SOURCES):raise AssertionError('Incomplete V15-B source ledger')
    api['check_hashes'](root,p['source_sha256']);api['check_hashes'](folder,p['output_sha256'])
    for k,rel in [('reference_lock_sha256',B.REF/'lock.json'),('trace_ledger_sha256',B.LEDGER),('generation_lock_sha256',B.LOCK_FILE),('v15a_provenance_sha256',B.A_OUT/'provenance.json')]:
        if p[k]!=B.hash_file(root/rel):raise AssertionError(f'V15-B upstream hash differs: {k}')
    refs=align_forecasts(data,refs,pd.read_csv(folder/'predictions.csv'))
    scores=B.score_development(data,refs)[0];old=pd.read_csv(folder/'scores.csv')
    check=scores.merge(old,on=['model','cohort','run_id','seed'],suffixes=('_new','_old'),validate='one_to_one')
    if len(check)!=len(scores) or len(check)!=len(old) or not np.allclose(check.mae_new,check.mae_old,rtol=0,atol=2e-5):raise AssertionError('V15-B score reconstruction differs')
    risk=align_risk(data,pd.read_csv(root/B.REF/'development/risk_windows.csv'))
    return data,refs,risk,lock


class JointHurdle(nn.Module):
    """Share patch encoder; condition count head on positive-window targets only."""
    def __init__(self,mean,std):
        super().__init__();self.backbone=SharedPatch()
        self.risk=nn.Sequential(nn.Linear(32*5+15,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
        self.register_buffer('target_mean',torch.tensor(float(mean),dtype=torch.float32));self.register_buffer('target_std',torch.tensor(float(std),dtype=torch.float32))
    def forward(self,x,s):
        self.backbone.check(x,s)
        tokens=self.backbone.encode_channels(x)+self.backbone.channel
        count=self.backbone.decoder(tokens,s)
        count=(F.softplus(count*self.target_std+self.target_mean)-self.target_mean)/self.target_std
        logit=self.risk(torch.cat((tokens.flatten(1),s.flatten(1)),1)).squeeze(-1)
        return count,logit


def joint_loss(count,logit,y,eligible,zero):
    positive=eligible & ~zero
    # Masked losses; no gradient from noneligible labels or zero-window counts.
    mse=F.mse_loss(count[positive],y[positive]) if positive.any() else count.sum()*0
    bce=F.binary_cross_entropy_with_logits(logit[eligible],zero[eligible].float()) if eligible.any() else logit.sum()*0
    return mse+bce,mse,bce


def fit_joint(model,train,valid,device,params):
    train=tuple(torch.from_numpy(a) for a in train);valid=tuple(torch.from_numpy(a).to(device) for a in valid)
    loader=DataLoader(TensorDataset(*train),batch_size=params['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(B.SEED))
    model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
    best=float('inf');weights=None;stale=0;rows=[];best_epoch=0
    for epoch in range(1,params['max_epochs']+1):
        model.train();total=0.
        for batch in loader:
            x,s,y,e,z=(a.to(device) for a in batch);opt.zero_grad(set_to_none=True);loss,_,_=joint_loss(*model(x,s),y,e,z)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach())*len(x)
        model.eval()
        with torch.inference_mode():
            x,s,y,e,z=valid;loss,mse,bce=joint_loss(*model(x,s),y,e,z);v=float(loss)
        if not np.isfinite(v):raise RuntimeError('Nonfinite joint validation loss')
        rows.append(dict(epoch=epoch,train_loss=total/len(train[0]),val_loss=v,val_conditional_mse=float(mse),val_risk_bce=float(bce)))
        if v<best-1e-7:best=v;best_epoch=epoch;weights=deepcopy(model.state_dict());stale=0
        else:stale+=1
        if epoch==1 or epoch%10==0 or stale>=params['patience']:print(f'Joint epoch {epoch} | train {rows[-1]["train_loss"]:.4f} | validation {v:.4f}',flush=True)
        if stale>=params['patience']:break
    if weights is None:raise RuntimeError('No joint checkpoint')
    model.load_state_dict(weights);return pd.DataFrame(rows),best_epoch


def predict_joint(model,x,s,device):
    model.eval();counts=[];probs=[]
    with torch.inference_mode():
        for start in range(0,len(x),256):
            y,l=model(torch.from_numpy(x[start:start+256]).to(device),torch.from_numpy(s[start:start+256]).to(device));counts.append(y.cpu().numpy());probs.append(l.sigmoid().cpu().numpy())
    return np.concatenate(counts),np.concatenate(probs)


def develop(data,refs,risk,*,quick=False,device=None):
    if set(refs)!=set(REFERENCES):raise AssertionError('Missing archived forecasts')
    t=B.inputs(data,'train');v=B.inputs(data,'validation');e,z=labels(data,'train');ev,zv=labels(data,'validation')
    e,z,ev,zv=map(lambda a:np.asarray(a,dtype=bool),(e,z,ev,zv));pos=e&~z
    mask=B.validation_masks(data)['validation_in_range'];valpos=mask&ev&~zv
    if not pos.any() or not valpos.any() or len(np.unique(z[e]))!=2 or len(np.unique(zv[mask&ev]))!=2 or set(family_ids(data,'train'))&set(family_ids(data,'validation')):raise ValueError('Need positive and zero eligible windows, disjoint families')
    cfg=B.load_configuration(data.root)['candidates']['patchtst_condition'];params={k:cfg[k] for k in ('learning_rate','weight_decay','batch_size','max_epochs','patience')}
    if quick:params.update(max_epochs=2,patience=2)
    device=B.resolve_device(device);mean=float(data.scaler['target_mean']);std=float(data.scaler['target_std']);yt=data.arrays['train']['y'];yv=data.arrays['validation']['y'];schedule=data.future['validation'];base=refs[BASE]
    def seed():
        torch.manual_seed(B.SEED)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(B.SEED)
    seed();conditional=CountForecastHead(SharedPatch(),mean,std,True);start=time.perf_counter()
    curve,best=fit_feature_model(conditional,t[0][pos],t[1][pos],yt[pos],v[0][valpos],v[1][valpos],yv[valpos],device=device,seed=B.SEED,**params)
    c=B.physical_counts(predict_feature_model(conditional,*v,device=device),data.scaler,schedule)
    records=[dict(model='conditional',best_epoch=best,epochs=len(curve),parameters=sum(p.numel() for p in conditional.parameters()),training_seconds=time.perf_counter()-start,training_device=str(device))]
    seed();joint=JointHurdle(mean,std);start=time.perf_counter();jc,jbest=fit_joint(joint,(*t,yt,e,z),(v[0][mask],v[1][mask],yv[mask],ev[mask],zv[mask]),device,params)
    j,p=predict_joint(joint,*v,device);j=B.physical_counts(j,data.scaler,schedule)
    records.append(dict(model='joint',best_epoch=jbest,epochs=len(jc),parameters=sum(q.numel() for q in joint.parameters()),training_seconds=time.perf_counter()-start,training_device=str(device)))
    ext=risk.calibrated_probability.to_numpy();preds=dict(refs)
    preds[POLICIES[0]]=attenuation(base,ext,ev,schedule[:,:,0]>.5,1.)
    preds[POLICIES[1]]=hurdle(base,c,ext,ev,schedule)
    preds[POLICIES[2]]=hurdle(base,j,p,ev,schedule)
    scores,cohort,ledger,horizon=B.score_development(data,preds);B._validate_run_alignment(scores,set(preds))
    joint_risk=risk.copy();joint_risk['risk_variant']='joint_raw';joint_risk['raw_probability']=p;joint_risk['calibrated_probability']=p # unchanged, not calibrated
    risk_ledger=pd.concat([risk,joint_risk],ignore_index=True);metrics=risk_metrics(risk_ledger)
    metrics['probability_policy']=np.where(metrics.risk_variant=='joint_raw','raw_uncalibrated','archived_family_oof_calibrated')
    pairs=pd.concat([B.paired_family_gains(scores,base=r,comparison=k,n_boot=2000,seed=B.SEED) for r in (BASE,'hurdle_history','tcn','histgb_history_16') for k in POLICIES],ignore_index=True)
    return dict(models={'conditional':conditional.cpu(),'joint':joint.cpu()},scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,paired_gains=pairs,risk_windows=risk_ledger,risk_metrics=metrics,conditional_curve=curve,joint_curve=jc,checkpoints=pd.DataFrame(records),scaler=data.scaler,params=params,quick=quick,counts=dict(train_windows=len(e),eligible=int(e.sum()),positive=int(pos.sum())))


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15d1_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for n,m in result['models'].items():torch.save(m.state_dict(),stage/'models'/f'{n}.pt')
        for n in ('scores','cohort','predictions','horizon_mae','paired_gains','risk_windows','risk_metrics','conditional_curve','joint_curve','checkpoints'):result[n].to_csv(stage/f'{n}.csv',index=False,lineterminator='\n')
        (stage/'scaler.json').write_text(json.dumps(result['scaler'],indent=2,sort_keys=True)+'\n',encoding='utf-8')
        lines=['# V15-D1 transformer hurdle — development only','', 'Frozen V15-B direct reference; external risk from verified V14-E history risk ledger. Conditional training on eligible positive windows; joint training uses conditional normalized MSE + eligible BCE (equal coefficient). Eligibility: >=2 scheduled-active bins. Ineligible predictions use frozen direct forecasts. Raw joint risk is uncalibrated (calibrated_probability column duplicates raw for metric interface only). In-range checkpoint selection, no held-out evaluation. Same common origins, history and schedule as V15-B. One seed; exploratory intervals; differing objectives and effective training sample counts. Smoke uses abbreviated training.','', '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.6f} | {r.mean_run_active_mae:.6f} | {r.functioning_run_mae:.6f} | {r.zero_run_mae:.6f} |')
        (stage/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        prov=dict(role='V15D1_DEVELOPMENT_ONLY',quick_smoke=result['quick'],seed=B.SEED,training_settings=result['params'],training_counts=result['counts'],software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),v15b_provenance_sha256=B.hash_file(root/B.OUT/'provenance.json'),reference_lock_sha256=B.hash_file(root/B.REF/'lock.json'),trace_ledger_sha256=B.hash_file(root/B.LEDGER),source_sha256={n:B.hash_file(root/n) for n in SOURCES},output_sha256={p.relative_to(stage).as_posix():B.hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False,device=None):
    if destination(root,quick).exists():raise FileExistsError('Existing V15-D1 results; refuse overwrite')
    data,refs,risk,_=load_reference(root);result=develop(data,refs,risk,quick=quick,device=device)
    return result,save(root,result)
