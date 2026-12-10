"""V14-D4: train-family calibrated zero-delivery gates and a conditional expert.
Development only; all policies use D3 common origins and 16-bin history.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, log_loss
from simshift_q.benchmarks.v14_history import load_common, history_inputs
from simshift_q.benchmarks.v14_matched import load_configuration, score_development, paired_family_gains, validation_masks
from simshift_q.benchmarks.v14_physics import raw_physics, fit_scaler
from simshift_q.benchmarks.v13_reliability import eligible_zero_target, train_family_oof_risk, predict_zero_risk, attenuation
from simshift_q.benchmarks.v14_ablations import _validate_run_alignment
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v14_generation import EXPECTED_PLAN_SHA256, LOCK_FILE

SEED=31
OUT=Path('results/benchmarks/v14_adaptive_forecasting')
RISK_VARIANTS=('history','physics','hybrid')
BASE='histgb_history_16'
POLICIES=(BASE,'histgb_physics_16','attenuate_history_1p0','attenuate_physics_1p0',
          'attenuate_hybrid_0p5','attenuate_hybrid_1p0','hurdle_history','hurdle_physics','hurdle_hybrid')
SOURCES=('src/simshift_q/benchmarks/v14_adaptive.py','scripts/run_v14_adaptive.py',
         'src/simshift_q/benchmarks/v14_history.py','src/simshift_q/benchmarks/v14_physics.py',
         'src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py',
         'src/simshift_q/benchmarks/v13_reliability.py','src/simshift_q/benchmarks/v13.py',
         'src/simshift_q/benchmarks/v02.py','src/simshift_q/data/coherence_windows_v9.py',
         'src/simshift_q/data/preprocessing.py','src/simshift_q/evaluation/v2_experiment.py',
         'configs/v14_matched_development.yaml')


def prepare(data):
    raw={s:raw_physics(data.manifests[s],data.indexes[s]) for s in ('train','validation')}
    scaler=fit_scaler(raw['train']); out={}
    for s in ('train','validation'):
        _,_,h=history_inputs(data,16,s)
        p=((raw[s]-scaler['mean'])/scaler['std']).astype(np.float32)
        schedule=data.future[s]
        ph=h.copy();ph[:,-4:]=p
        if not np.array_equal(ph[:,:-4],h[:,:-4]) or h[:,-4:].any():
            raise AssertionError('History or schedule inputs changed')
        out[s]={'history':h,'physics':ph,'risk':{'history':h[:,:-4],
                    'physics':np.concatenate((schedule.reshape(len(h),-1),p),axis=1),
                    'hybrid':ph}}
    return out,scaler


def truth_counts(data,split):
    y=data.arrays[split]['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    rounded=np.rint(y)
    if not np.isfinite(y).all() or (rounded<0).any() or not np.allclose(y,rounded,atol=2e-4,rtol=0):
        raise ValueError('Expected integer nonnegative delivery targets')
    return rounded.astype(np.float64)


def known_eligibility(schedule):
    return (schedule[:,:,0]>.5).sum(axis=1)>=2


def labels(data,split):
    eligible,zero=eligible_zero_target(truth_counts(data,split),data.future[split],min_active_bins=2)
    if not np.array_equal(eligible,known_eligibility(data.future[split])):
        raise AssertionError('Risk eligibility must be known from schedule alone')
    return eligible,zero


def family_ids(data,split):
    seeds=data.indexes[split].run_id.map(data.manifests[split].set_index('run_id').seed)
    if seeds.isna().any():raise AssertionError('Unknown scenario family')
    return seeds.to_numpy()


def fit_expert(x,y,params,*,quick):
    if len(x)==0 or len(x)!=len(y):raise ValueError('Missing expert training windows')
    params=dict(params)
    if quick:params['max_iter']=min(8,params['max_iter'])
    models=[]
    for i in range(y.shape[1]):
        model=HistGradientBoostingRegressor(**params,early_stopping=False,random_state=SEED)
        model.fit(x,y[:,i]);models.append(model)
    return models


def predict_expert(models,x,scaler,schedule):
    return physical_counts(np.column_stack([m.predict(x) for m in models]),scaler,schedule)


def hurdle(base,positive,risk,eligible,schedule):
    """Conditional-positive prediction times P(any active delivery); fallback
    to the unconditional expert for windows with <2 active future bins."""
    adjusted=attenuation(positive,risk,eligible,schedule[:,:,0]>.5,1.)
    if base.shape!=adjusted.shape:raise ValueError('Expert shape mismatch')
    return np.where(eligible[:,None],adjusted,base).astype(np.float32)


def risk_metrics(ledger):
    rows=[]
    for (cohort,variant),g in ledger.groupby(['cohort','risk_variant']):
        g=g[g.eligible]
        if g.empty:raise ValueError('No eligible validation windows')
        y=g.zero_label.to_numpy(int); p=g.calibrated_probability.to_numpy(float); pred=p>=.5
        rows.append(dict(cohort=cohort,risk_variant=variant,eligible_windows=len(g),families=g.seed.nunique(),
            zero_prevalence=y.mean(),brier_raw=brier_score_loss(y,g.raw_probability),brier_calibrated=brier_score_loss(y,p),
            log_loss=log_loss(y,p,labels=[0,1]),sensitivity=pred[y==1].mean() if (y==1).any() else np.nan,
            false_positive_rate=pred[y==0].mean() if (y==0).any() else np.nan))
    return pd.DataFrame(rows)


def develop(data,*,quick=False):
    inputs,scaler=prepare(data);t,v=inputs['train'],inputs['validation']
    et,zt=labels(data,'train');ev,zv=labels(data,'validation')
    positive=et & (zt==0);seeds=family_ids(data,'train');sv=family_ids(data,'validation')
    if set(seeds)&set(sv):raise AssertionError('Train/validation families overlap')
    if np.unique(zt[et]).size!=2 or not positive.any():raise ValueError('Need both eligible training classes')
    cfg=load_configuration(data.root)['candidates']['histgb_condition'];yt=data.arrays['train']['y'];schedule=data.future['validation']
    experts={'history':fit_expert(t['history'],yt,cfg,quick=quick),
             'physics':fit_expert(t['physics'],yt,cfg,quick=quick),
             'conditional_positive':fit_expert(t['history'][positive],yt[positive],cfg,quick=quick)}
    base=predict_expert(experts['history'],v['history'],data.scaler,schedule)
    conditional=predict_expert(experts['conditional_positive'],v['history'],data.scaler,schedule)
    preds={BASE:base,'histgb_physics_16':predict_expert(experts['physics'],v['physics'],data.scaler,schedule)}
    masks=validation_masks(data);cohort=np.where(masks['validation_in_range'],'validation_in_range','validation_shift')
    risk_models={};risk_ledgers=[];diagnostics={}
    for variant in RISK_VARIANTS:
        model,cal,diag=train_family_oof_risk(t['risk'][variant][et],zt[et],seeds[et],c=.2)
        raw,p=predict_zero_risk(model,cal,v['risk'][variant]);risk_models[variant]=(model,cal);diagnostics[variant]=diag
        risk_ledgers.append(data.indexes['validation'][['run_id','forecast_origin_bin']].assign(seed=sv,cohort=cohort,
            risk_variant=variant,eligible=ev,zero_label=zv,raw_probability=raw,calibrated_probability=p))
        preds[f'attenuate_{variant}_1p0']=attenuation(base,p,ev,schedule[:,:,0]>.5,1.)
        preds[f'hurdle_{variant}']=hurdle(base,conditional,p,ev,schedule)
        if variant=='hybrid':preds['attenuate_hybrid_0p5']=attenuation(base,p,ev,schedule[:,:,0]>.5,.5)
    if set(preds)!=set(POLICIES):raise AssertionError('Incomplete policies')
    scores,table,ledger,horizon=score_development(data,preds);_validate_run_alignment(scores,set(POLICIES))
    paired=pd.concat([paired_family_gains(scores,base=BASE,comparison=k,n_boot=2000,seed=SEED) for k in POLICIES if k!=BASE],ignore_index=True)
    risk_ledger=pd.concat(risk_ledgers,ignore_index=True)
    # False delivery exceedances are averaged within each complete zero-throughput run.
    zero=scores.loc[scores.throughput_regime=='zero',['model','run_id','seed']]
    fp=ledger.merge(zero,on=['model','run_id'],how='inner',validate='many_to_one');fp=fp[fp.scheduled_active>.5].copy()
    fp['above_half_pair']=fp.predicted>.5
    false_delivery=fp.groupby(['cohort','model','seed','run_id'],as_index=False).above_half_pair.mean()
    return dict(experts=experts,risk_models=risk_models,scores=scores,cohort=table,predictions=ledger,horizon_mae=horizon,
                paired_gains=paired,risk_windows=risk_ledger,risk_metrics=risk_metrics(risk_ledger),false_delivery=false_delivery,
                physics_scaler=scaler,scaler=data.scaler,diagnostics=diagnostics,quick=quick,
                training_counts={'all':len(yt),'eligible':int(et.sum()),'conditional_positive':int(positive.sum()),
                                 'eligible_zero':int((et & (zt==1)).sum()),'eligible_families':int(len(np.unique(seeds[et])))})


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    import joblib
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v14d4_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for name,model in result['experts'].items():joblib.dump(model,stage/'models'/f'expert_{name}.joblib',compress=3)
        for name,model in result['risk_models'].items():joblib.dump(model,stage/'models'/f'risk_{name}.joblib',compress=3)
        for name in ('scores','cohort','predictions','horizon_mae','paired_gains','risk_windows','risk_metrics','false_delivery'):
            result[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        for name in ('scaler','physics_scaler','diagnostics','training_counts'):
            (stage/f'{name}.json').write_text(json.dumps(result[name],indent=2,sort_keys=True)+'\n',encoding='utf-8')
        lines=['# V14-D4: adaptive risk-aware forecasting (development only)','',
            'Common origins 24–45, 80-ms history, five 5-ms targets. Train-only expert and risk fits; family-held-out training predictions calibrate risk. Risk event = zero deliveries over scheduled-active bins in a window with at least two active bins. Eligibility is known from schedule alone. No held-out test data.','',
            'Compare unconditional history and physics HistGB, heuristic attenuation, and a two-stage conditional-positive expert. The latter learns only eligible positive-delivery training windows; the conditional mean proxy is multiplied by probability of any active delivery. Ineligible windows use the unconditional history expert. This is not necessarily the MAE-optimal forecast. History, physics+schedule, and hybrid gates use the same fixed logistic model settings.','',
            'Risk probability calibration uses training-family OOF predictions; post-calibration OOF training Brier is in-sample for the calibrator. Pooled validation risk metrics use overlapping windows, not independent observations. Feature scaling is learned across training data; not nested within OOF folds (the logistic models separately standardize each fit). Eight validation families per cohort; paired bootstrap intervals are exploratory, unadjusted. No claim of test generalization.','',
            '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.6f} | {r.mean_run_active_mae:.6f} | {r.functioning_run_mae:.6f} | {r.zero_run_mae:.6f} |')
        lines+=['','Risk metrics: risk_metrics.csv; family comparisons: paired_gains.csv; per-run active forecasts above 0.5 pairs in zero-throughput runs: false_delivery.csv.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        prov={'role':'V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST','v14_plan_sha256':EXPECTED_PLAN_SHA256,'seed':SEED,'quick_smoke':result['quick'],
              'trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),
              'generation_lock_sha256':hash_file(root/LOCK_FILE),'source_sha256':{p:hash_file(root/p) for p in SOURCES},
              'output_sha256':{p.relative_to(stage).as_posix():hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8');stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False):
    if destination(root,quick).exists():raise FileExistsError('Existing V14-D4 results; refuse overwrite')
    result=develop(load_common(root),quick=quick)
    return result['cohort'],result['risk_metrics'],save(root,result)
