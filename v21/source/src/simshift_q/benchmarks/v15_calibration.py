"""V15-D3: family-disjoint risk-only transformer and probability calibration.
Development only. Fit a NEW risk encoder; never recalibrate on validation outcomes.
"""
from __future__ import annotations
import json, platform, shutil, tempfile, runpy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from simshift_q.benchmarks import v15_modular as M
from simshift_q.benchmarks import v15_hurdle as H
from simshift_q.benchmarks.v13 import feature_selection

B=H.B
OUT=Path('results/benchmarks/v15_risk_calibration_development')
SOURCES=(*M.SOURCES,'src/simshift_q/benchmarks/v15_calibration.py','scripts/run_v15_calibration.py')
NEW=('patchtst_hurdle_risk_only_raw','patchtst_hurdle_risk_only_calibrated')
SEED=31
EPOCHS=20


def split_families(seeds,validation_seeds,*,strict=True):
    seeds=np.asarray(seeds); families=np.unique(seeds)
    if set(families)&set(validation_seeds):raise AssertionError('Train/validation family overlap')
    if len(families)<4 or (strict and len(families)!=48):raise ValueError('Unexpected training family count')
    shuffled=np.random.default_rng(SEED).permutation(families)
    cal=np.isin(seeds,shuffled[:len(families)//4]);fit=~cal
    if set(seeds[fit])&set(seeds[cal]):raise AssertionError('Calibration leakage')
    return fit,cal


def raw_history(data,split):
    # Undo the archived train-wide affine transform, then fit a NEW transform
    # on fit families alone. Original trace precision is limited to float32.
    sel=feature_selection(data,B.load_configuration(data.root))['history_ix']
    x,s=B.inputs(data,split)
    mean=np.asarray(data.scaler['feature_mean'],dtype=np.float64)[list(sel)]
    std=np.asarray(data.scaler['feature_std'],dtype=np.float64)[list(sel)]
    return x.astype(np.float64)*std+mean,s


def fit_scale(x,fit):
    if len(x)!=len(fit) or not fit.any():raise ValueError('No fitting history')
    m=x[fit].mean((0,1));s=x[fit].std((0,1));s=np.where(s>1e-8,s,1.)
    if not np.isfinite(m).all() or not np.isfinite(s).all():raise ValueError('Nonfinite scaling')
    return m,s


def transform(x,m,s):
    a=((x-m)/s).astype(np.float32)
    if not np.isfinite(a).all():raise ValueError('Nonfinite normalized history')
    return a


class RiskOnly(nn.Module):
    """Same shared temporal encoder as D1, without the count decoder/loss."""
    def __init__(self):
        super().__init__();self.encoder=H.SharedPatch();del self.encoder.decoder
        self.head=nn.Sequential(nn.Linear(175,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,x,s):
        self.encoder.check(x,s)
        z=self.encoder.encode_channels(x)+self.encoder.channel
        return self.head(torch.cat((z.flatten(1),s.flatten(1)),dim=1)).squeeze(-1)


def predict_logits(model,x,s):
    model.eval(); out=[]
    with torch.inference_mode():
        for i in range(0,len(x),256):out.append(model(torch.from_numpy(x[i:i+256]),torch.from_numpy(s[i:i+256])).numpy())
    a=np.concatenate(out).astype(np.float64)
    if not np.isfinite(a).all():raise RuntimeError('Nonfinite risk logits')
    return a


def prepare(data,*,strict=True):
    seeds=H.family_ids(data,'train');vs=H.family_ids(data,'validation')
    fit,cal=split_families(seeds,vs,strict=strict)
    x,s=raw_history(data,'train');v,sv=raw_history(data,'validation')
    mean,std=fit_scale(x,fit);x=transform(x,mean,std);v=transform(v,mean,std)
    e,z=H.labels(data,'train');ev,zv=H.labels(data,'validation')
    f,c=fit&e,cal&e
    if any(np.unique(z[mask]).size!=2 for mask in (f,c)):raise ValueError('Both classes required in each training partition; no resampling')
    return dict(x=x,s=s,v=v,sv=sv,fit=fit,cal=cal,f=f,c=c,e=e,z=z,ev=ev,zv=zv,seeds=seeds,vs=vs,mean=mean,std=std)


def fit_risk(p,*,quick=False):
    torch.manual_seed(SEED);model=RiskOnly().cpu()
    loader=DataLoader(TensorDataset(torch.from_numpy(p['x'][p['f']]),torch.from_numpy(p['s'][p['f']]),torch.from_numpy(p['z'][p['f']].astype(np.float32))),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);curve=[]
    for epoch in range(1,(2 if quick else EPOCHS)+1):
        model.train();loss_sum=0.
        for x,s,y in loader:
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(x,s),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite risk training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();loss_sum+=float(loss.detach())*len(x)
        curve.append(dict(epoch=epoch,train_bce=loss_sum/int(p['f'].sum())))
        if epoch==1 or epoch%5==0:print(f'Risk-only epoch {epoch} | fit BCE {curve[-1]["train_bce"]:.6f}',flush=True)
    # Calibrator fitted on untouched calibration-family predictions only.
    logits=predict_logits(model,p['x'][p['c']],p['s'][p['c']]);y=p['z'][p['c']].astype(int)
    cal=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,random_state=SEED).fit(logits[:,None],y)
    coef=float(cal.coef_[0,0]);intercept=float(cal.intercept_[0])
    if not np.isfinite([coef,intercept]).all():raise RuntimeError('Invalid calibration parameters')
    cal_rows=pd.DataFrame(dict(seed=p['seeds'][p['c']],zero_label=y,logit=logits,raw_probability=expit(logits),calibrated_probability=expit(coef*logits+intercept)))
    return model,coef,intercept,pd.DataFrame(curve),cal_rows


def develop(data,refs,h,j,conditional,joint,*,quick=False,strict=True):
    # Verify archived D1 forecasts/probabilities before deriving D2 references.
    replay=M.replay_and_compose(data,refs,h,j,conditional,joint)
    p=prepare(data,strict=strict);model,a,b,curve,cal_rows=fit_risk(p,quick=quick)
    logits=predict_logits(model,p['v'],p['sv']);raw=expit(logits);cal=expit(a*logits+b)
    base=refs[H.BASE];schedule=data.future['validation'];e=p['ev']
    # Eligibility is schedule-only. Positive expert is independently trained on
    # all original training families; calibration families are held out ONLY
    # for the new risk model, not for the existing throughput expert.
    positive=B.physical_counts(H.predict_feature_model(conditional,*B.inputs(data,'validation'),device='cpu'),data.scaler,schedule)
    forecasts=dict(refs);forecasts[M.NEW[0]]=H.hurdle(base,positive,j.raw_probability.to_numpy(),e,schedule)
    forecasts[M.NEW[1]]=H.attenuation(base,j.raw_probability.to_numpy(),e,schedule[:,:,0]>.5,1.)
    forecasts[NEW[0]]=H.hurdle(base,positive,raw,e,schedule);forecasts[NEW[1]]=H.hurdle(base,positive,cal,e,schedule)
    for name in NEW:
        if not np.array_equal(forecasts[name][~e],base[~e]):raise AssertionError('Fallback changed')
    scores,cohort,preds,horizon=B.score_development(data,forecasts);B._validate_run_alignment(scores,set(forecasts))
    pairs=pd.concat([B.paired_family_gains(scores,base=ref,comparison=name,n_boot=2000,seed=SEED) for ref in (H.BASE,H.POLICIES[1],M.NEW[0],NEW[0],'hurdle_history','tcn') for name in NEW if ref!=name],ignore_index=True)
    risk=pd.concat([h.assign(risk_variant='history'),j.assign(risk_variant='joint_raw'),h.assign(risk_variant='risk_only_raw',raw_probability=raw,calibrated_probability=raw),h.assign(risk_variant='risk_only_calibrated',raw_probability=raw,calibrated_probability=cal)],ignore_index=True)
    risk['probability_policy']=risk.risk_variant.map({'history':'archived_family_oof_calibrated','joint_raw':'archived_raw','risk_only_raw':'raw','risk_only_calibrated':'held_training_family_platt'})
    risk_scores=H.risk_metrics(risk)
    # Family summaries quantify probability quality without treating windows as independent.
    eligible=risk[risk.eligible].copy();eligible['brier']=(eligible.calibrated_probability-eligible.zero_label)**2
    eligible['log_loss']=-np.where(eligible.zero_label,np.log(np.clip(eligible.calibrated_probability,1e-12,1)),np.log(np.clip(1-eligible.calibrated_probability,1e-12,1)))
    family=eligible.groupby(['cohort','risk_variant','seed'],as_index=False).agg(brier=('brier','mean'),log_loss=('log_loss','mean'),windows=('brier','size'))
    rp=[]
    for cohort_name,g in family.groupby('cohort'):
        wide=g.pivot(index='seed',columns='risk_variant',values='brier')
        if wide.isna().any().any():raise AssertionError('Missing risk family')
        for ref in ('history','joint_raw','risk_only_raw'):
            delta=(wide[ref]-wide.risk_only_calibrated).to_numpy();rng=np.random.default_rng(SEED)
            draws=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
            rp.append(dict(cohort=cohort_name,reference=ref,candidate='risk_only_calibrated',gain_brier=delta.mean(),ci_lower_95=np.quantile(draws,.025),ci_upper_95=np.quantile(draws,.975),family_win_fraction=(delta>0).mean(),families=len(delta)))
    ix=data.indexes['train'][['run_id','forecast_origin_bin']].copy();ix['seed']=p['seeds'];ix['partition']=np.where(p['fit'],'risk_fit','risk_calibration');ix['eligible']=p['e'];ix['zero_label']=p['z']
    # Preserve calibration-window keys, not just probabilities.
    cal_rows=pd.concat([ix.loc[p['c'],['run_id','forecast_origin_bin']].reset_index(drop=True),cal_rows],axis=1)
    return dict(model=model,quick=quick,scaler=dict(mean=p['mean'].tolist(),std=p['std'].tolist(),history_columns=list(feature_selection(data,B.load_configuration(data.root))['observed_names']),fit_partition='risk_fit'),calibrator=dict(method='logistic_on_logits',C=1.,coefficient=a,intercept=b),replay=replay['replay'],curve=curve,partitions=ix,calibration_windows=cal_rows,scores=scores,cohort=cohort,predictions=preds,horizon_mae=horizon,paired_gains=pairs,risk_windows=risk,risk_metrics=risk_scores,risk_family_scores=family,risk_paired_gains=pd.DataFrame(rp))


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,r):
    root=Path(root).resolve();dest=destination(root,r['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15d3_',dir=dest.parent))
    try:
        torch.save(r['model'].cpu().state_dict(),stage/'risk_only.pt')
        for name in ('curve','partitions','calibration_windows','scores','cohort','predictions','horizon_mae','paired_gains','risk_windows','risk_metrics','risk_family_scores','risk_paired_gains'):
            r[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        for name in ('scaler','calibrator','replay'):(stage/f'{name}.json').write_text(json.dumps(r[name],indent=2)+'\n',encoding='utf-8')
        lines=['# V15-D3 risk-only transformer and held-training-family calibration','','DEVELOPMENT ONLY. Fixed seed 31; risk-only encoder fit for 20 epochs (smoke: 2), no validation-based checkpoint selection. 36 of 48 training families fit; 12 held for Platt calibration, with history scaling fit only on fitting families. Calibration does not use validation outcomes. Archived conditional throughput and direct fallback models were trained on all training families, including calibration families; only the new risk model is held apart. Raw versus calibrated is a within-model contrast; comparison to the old joint model additionally changes training objective and sample size. D1/D2 references are replayed from verified D1 checkpoints. No test claims; intervals exploratory and unadjusted. Brier and log loss use eligible overlapping windows; family-bootstrap uses family-mean scores. No quantile/interval forecast yet.','','| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for row in r['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):lines.append(f'| {row.cohort} | {row.model} | {row.mean_run_mae:.6f} | {row.mean_run_active_mae:.6f} | {row.functioning_run_mae:.6f} | {row.zero_run_mae:.6f} |')
        lines+=['','## Eligible-window risk metrics (pooled overlapping windows)','','| Cohort | Risk policy | Brier score | Log loss | Sensitivity | False-positive rate |','|---|---|---:|---:|---:|---:|']
        for row in r['risk_metrics'].itertuples(index=False):lines.append(f'| {row.cohort} | {row.risk_variant} | {row.brier_calibrated:.6f} | {row.log_loss:.6f} | {row.sensitivity:.6f} | {row.false_positive_rate:.6f} |')
        lines+=['','## Family-level probability comparisons','','Positive gains favor the calibrated risk-only model; unadjusted exploratory 95% bootstrap intervals.','','| Cohort | Reference | Brier gain | Lower | Upper | Family win fraction |','|---|---|---:|---:|---:|---:|']
        for row in r['risk_paired_gains'].itertuples(index=False):lines.append(f'| {row.cohort} | {row.reference} | {row.gain_brier:.6f} | {row.ci_lower_95:.6f} | {row.ci_upper_95:.6f} | {row.family_win_fraction:.3f} |')
        lines+=['','See risk_metrics.csv, risk_paired_gains.csv and partitions.csv.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        prov=dict(role='V15D3_DEVELOPMENT_ONLY',quick_smoke=r['quick'],seed=SEED,epochs=2 if r['quick'] else EPOCHS,device='cpu',calibration_fraction=.25,d1_provenance_sha256=B.hash_file(root/H.OUT/'provenance.json'),source_sha256={n:B.hash_file(root/n) for n in SOURCES},software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),output_sha256={f.relative_to(stage).as_posix():B.hash_file(f) for f in sorted(stage.rglob('*')) if f.is_file()})
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,action):
    if action not in ('audit','smoke','train'):raise ValueError('Unknown action')
    root=Path(root).resolve();quick=action=='smoke'
    if action!='audit' and destination(root,quick).exists():raise FileExistsError('Existing V15-D3 output')
    data,refs,h,j,folder=M.load_reviewed(root);p=prepare(data)
    print('V15-D3 DEVELOPMENT ONLY — family-disjoint risk fit/calibration',flush=True)
    print('Fit families:',len(np.unique(p['seeds'][p['fit']])), 'calibration families:',len(np.unique(p['seeds'][p['cal']])), 'eligible windows:',int(p['f'].sum()),int(p['c'].sum()),flush=True)
    if action=='audit':return None,None
    result=develop(data,refs,h,j,*M.load_models(data,folder),quick=quick)
    return result,save(root,result)
