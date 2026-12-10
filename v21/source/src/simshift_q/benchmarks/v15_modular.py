"""V15-D2: no-refit modular composition of reviewed D1 checkpoints."""
from __future__ import annotations
import json, runpy, shutil, tempfile, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from simshift_q.benchmarks import v15_hurdle as H
B=H.B
OUT=Path('results/benchmarks/v15_modular_development')
REVIEWED='85652783b20ce66688ce3aa3fe636864ef13c5ee56736d7b0b05492a8ee30974'
REFS=(*H.REFERENCES,*H.POLICIES)
NEW=('patchtst_modular_joint_raw','patchtst_attenuate_joint_raw')
SOURCES=(*H.SOURCES,'src/simshift_q/benchmarks/v15_modular.py','scripts/run_v15_modular.py')

def align_predictions(data, upstream, ledger):
    if set(ledger.model)!=set(REFS): raise AssertionError('D1 forecast models differ')
    refs=H.align_forecasts(data,upstream,ledger[ledger.model.isin(H.REFERENCES)])
    # Validate new D1 policies with identical keys/truth/schedule via the same checks.
    for name in H.POLICIES:
        temp=ledger[ledger.model.isin(H.REFERENCES)].copy()
        temp=temp[temp.model!=H.BASE]
        candidate=ledger[ledger.model==name].copy();candidate['model']=H.BASE
        refs[name]=H.align_forecasts(data,{},pd.concat([temp,candidate],ignore_index=True))[H.BASE]
    return refs

def load_reviewed(root):
    root=Path(root).resolve();data,upstream,history,lock=H.load_reference(root);folder=root/H.OUT
    path=folder/'provenance.json'
    if B.hash_file(path)!=REVIEWED: raise AssertionError('D1 provenance differs from reviewed run')
    p=json.loads(path.read_text(encoding='utf-8'))
    if p['role']!='V15D1_DEVELOPMENT_ONLY' or p['quick_smoke'] is not False or p['seed']!=31 or set(p['source_sha256'])!=set(H.SOURCES): raise AssertionError('D1 protocol mismatch')
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'));api['check_hashes'](root,p['source_sha256']);api['check_hashes'](folder,p['output_sha256'])
    for k,rel in [('reference_lock_sha256',B.REF/'lock.json'),('trace_ledger_sha256',B.LEDGER),('v15b_provenance_sha256',B.OUT/'provenance.json')]:
        if p[k]!=B.hash_file(root/rel): raise AssertionError(f'D1 upstream differs: {k}')
    saved=json.loads((folder/'scaler.json').read_text(encoding='utf-8'))
    for key in ('feature_mean','feature_std','target_mean','target_std'):
        if not np.allclose(saved[key],data.scaler[key],rtol=1e-10,atol=1e-10): raise AssertionError('D1 scaler mismatch')
    for key in ('input_columns','target_column','lookback_bins','horizon_bins','stride_bins','fit_split'):
        if saved[key]!=data.scaler[key]: raise AssertionError('D1 scaler schema mismatch')
    refs=align_predictions(data,upstream,pd.read_csv(folder/'predictions.csv'))
    r=pd.read_csv(folder/'risk_windows.csv')
    if set(r.risk_variant)!= {'history','joint_raw'}: raise AssertionError('D1 risk variants mismatch')
    h=H.align_risk(data,r);j=H.align_risk(data,r[r.risk_variant=='joint_raw'].assign(risk_variant='history'))
    for key in ('raw_probability','calibrated_probability'):
        if not np.allclose(h[key],history[key],rtol=0,atol=1e-9): raise AssertionError('D1 history risk differs')
    if not np.array_equal(j.raw_probability,j.calibrated_probability): raise AssertionError('Joint risk is not raw')
    return data,refs,h,j,folder

def load_models(data,folder):
    mean=float(data.scaler['target_mean']);std=float(data.scaler['target_std'])
    conditional=H.CountForecastHead(H.SharedPatch(),mean,std,True);joint=H.JointHurdle(mean,std)
    for model,name in ((conditional,'conditional'),(joint,'joint')):
        model.load_state_dict(torch.load(folder/'models'/f'{name}.pt',map_location='cpu',weights_only=True),strict=True);model.eval()
        if not np.isclose(float(model.target_mean),mean) or not np.isclose(float(model.target_std),std): raise AssertionError('Checkpoint target scale differs')
    return conditional,joint

def replay_and_compose(data,refs,history,joint_risk,conditional,joint):
    # No validation labels are used for composition. Eligibility is schedule-only.
    v=B.inputs(data,'validation');schedule=data.future['validation'];e=(schedule[:,:,0]>.5).sum(axis=1)>=2;base=refs[H.BASE]
    c=B.physical_counts(H.predict_feature_model(conditional,*v,device='cpu'),data.scaler,schedule)
    j,p=H.predict_joint(joint,*v,'cpu');j=B.physical_counts(j,data.scaler,schedule)
    archived_p=joint_risk.raw_probability.to_numpy();hist=history.calibrated_probability.to_numpy()
    replay={'conditional_forecast':float(np.max(np.abs(H.hurdle(base,c,hist,e,schedule)-refs[H.POLICIES[1]]))),
            'joint_forecast':float(np.max(np.abs(H.hurdle(base,j,p,e,schedule)-refs[H.POLICIES[2]]))),
            'joint_probability':float(np.max(np.abs(p-archived_p)))}
    if not all(np.isfinite(list(replay.values()))) or replay['conditional_forecast']>2e-4 or replay['joint_forecast']>2e-4 or replay['joint_probability']>2e-5: raise AssertionError(f'Checkpoint replay mismatch: {replay}')
    # Use archived raw probabilities, verified against checkpoint replay.
    result=dict(refs);result[NEW[0]]=H.hurdle(base,c,archived_p,e,schedule);result[NEW[1]]=H.attenuation(base,archived_p,e,schedule[:,:,0]>.5,1.)
    for n in NEW:
        if not np.array_equal(result[n][~e],base[~e]): raise AssertionError('Fallback changed')
    scores,cohort,preds,horizon=B.score_development(data,result);B._validate_run_alignment(scores,set(result))
    pairs=pd.concat([B.paired_family_gains(scores,base=r,comparison=n,n_boot=2000,seed=31) for r in (H.BASE,H.POLICIES[1],H.POLICIES[2],'hurdle_history','tcn') for n in NEW],ignore_index=True)
    return dict(scores=scores,cohort=cohort,predictions=preds,horizon_mae=horizon,paired_gains=pairs,replay=replay)

def save(root,result):
    root=Path(root).resolve();dest=root/OUT
    if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15d2_',dir=dest.parent))
    try:
        for n in ('scores','cohort','predictions','horizon_mae','paired_gains'):result[n].to_csv(stage/f'{n}.csv',index=False,lineterminator='\n')
        (stage/'replay.json').write_text(json.dumps(result['replay'],indent=2)+'\n',encoding='utf-8')
        lines=['# V15-D2 modular checkpoint composition — development only','','No training or recalibration. Frozen D1 conditional-positive model combined with frozen raw joint-risk probabilities; direct attenuation with the same risk is a separate heuristic comparator. All prior forecasts preserved. Schedule-only eligibility (at least two active future bins); direct PatchTST fallback. Common origins 24–45. Single seed, eight repeatedly examined families per validation cohort; exploratory unadjusted paired intervals. Raw probabilities are not calibrated. This is not a new independent test.','','| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.6f} | {r.mean_run_active_mae:.6f} | {r.functioning_run_mae:.6f} | {r.zero_run_mae:.6f} |')
        (stage/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        p=dict(role='V15D2_DEVELOPMENT_ONLY',training=False,calibration=False,seed=31,device='cpu',d1_provenance_sha256=B.hash_file(root/H.OUT/'provenance.json'),source_sha256={n:B.hash_file(root/n) for n in SOURCES},software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),output_sha256={f.relative_to(stage).as_posix():B.hash_file(f) for f in sorted(stage.rglob('*')) if f.is_file()})
        (stage/'provenance.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest

def run(root,*,audit=False):
    if not audit and (Path(root)/OUT).exists():raise FileExistsError('Existing V15-D2 results')
    data,refs,h,j,folder=load_reviewed(root);models=load_models(data,folder)
    result=replay_and_compose(data,refs,h,j,*models)
    return result,None if audit else save(root,result)
