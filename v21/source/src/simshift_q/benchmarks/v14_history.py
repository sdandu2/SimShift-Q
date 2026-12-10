"""V14-D3: compare 8/16/24-bin histories at identical origins, development only."""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
from simshift_q.benchmarks.v14_matched import (MatchedData, EXPECTED_COLUMNS, load_configuration,
    validate_development_manifest, validation_masks, score_development, paired_family_gains)
from simshift_q.benchmarks.v14_generation import verify_traces, EXPECTED_PLAN_SHA256, LOCK_FILE
from simshift_q.benchmarks.v14_ablations import CLASSICAL, _validate_run_alignment
from simshift_q.benchmarks.v13 import feature_selection, _candidate_models
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.data.coherence_windows_v9 import prepare_v9_windows
from simshift_q.evaluation.v2_experiment import make_future_schedule
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
from simshift_q.models.feature_training import fit_feature_model, predict_feature_model
from simshift_q.models.physical_v4 import CountForecastHead

LENGTHS=(8,16,24)
ARCHITECTURES=(*CLASSICAL,'patchtst_condition')
SEED=31
OUT=Path('results/benchmarks/v14_history_expansion')
SOURCES=('configs/v14_matched_development.yaml','src/simshift_q/benchmarks/v14_history.py',
         'src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py',
         'src/simshift_q/benchmarks/v13.py','src/simshift_q/data/coherence_windows_v9.py',
         'src/simshift_q/data/preprocessing.py','src/simshift_q/evaluation/v2_experiment.py',
         'src/simshift_q/models/feature_patchtst.py','src/simshift_q/models/feature_training.py',
         'src/simshift_q/models/physical_v4.py','scripts/run_v14_history.py')


def prepare_common(root,manifest,*,strict=True):
    """Longest windows define the SAME origin and target set for all candidates."""
    root=Path(root).resolve();validate_development_manifest(manifest,strict=strict)
    if strict and not (root/'data/v14_development/trace_files_sha256.json').is_file():
        raise FileNotFoundError('Protected trace ledger missing')
    arrays,indexes,scaler=prepare_v9_windows(manifest,root,input_columns=list(EXPECTED_COLUMNS),
        target_column='new_delivered_pairs',lookback=24,horizon=5,stride=1)
    if scaler['fit_split']!='train':raise AssertionError('Normalization leakage')
    future={};manifests={}
    for split in ('train','validation'):
        ix=indexes[split];manifests[split]=manifest[manifest.split==split].copy()
        if ix.duplicated(['run_id','forecast_origin_bin']).any():raise AssertionError('Duplicate origins')
        for _,g in ix.groupby('run_id'):
            if g.forecast_origin_bin.tolist()!=list(range(24,46)):
                raise AssertionError('Unexpected common origin set')
        if set(ix.run_id)!=set(manifests[split].run_id) or not (ix.first_target_bin==ix.forecast_origin_bin+1).all() or not (ix.last_target_bin==ix.forecast_origin_bin+5).all():
            raise AssertionError('Invalid target or run alignment')
        future[split]=make_future_schedule(ix,manifest,horizon=5,time_bin_ms=5.,duration_ms=250.)
        if arrays[split]['X'].shape!=(len(ix),24,len(EXPECTED_COLUMNS)) or not np.isfinite(arrays[split]['X']).all() or not np.isfinite(arrays[split]['y']).all():
            raise AssertionError('Invalid common window tensors')
    return MatchedData(arrays,indexes,manifests,scaler,future,root)


def load_common(root):
    root=Path(root).resolve();return prepare_common(root,verify_traces(root))


def history_inputs(data,length,split):
    if length not in LENGTHS or split not in ('train','validation'):raise ValueError('Unsupported history or split')
    sel=feature_selection(data,load_configuration(data.root))
    h=data.arrays[split]['X'][:,-length:,list(sel['history_ix'])].copy()
    schedule=data.future[split]
    # Same interface as V14-C history + schedule, all four static inputs masked.
    f=np.concatenate((schedule,np.zeros((len(h),5,4),dtype=np.float32)),axis=2).astype(np.float32)
    matrix=np.concatenate((h.reshape(len(h),-1),schedule.reshape(len(h),-1),f[:,0,3:]),axis=1).astype(np.float32)
    if h.shape!=(len(schedule),length,5) or matrix.shape!=(len(h),5*length+19):raise AssertionError('Bad input shape')
    return h,f,matrix


def train_patch(data,t,v,length,params,*,quick):
    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    setup={k:params[k] for k in ('patch_length','patch_stride','d_model','n_heads','n_layers','d_ff','dropout')}
    network=FeatureFusionPatchTST(lookback=length,horizon=5,n_channels=5,n_future_features=7,**setup)
    model=CountForecastHead(network,float(data.scaler['target_mean']),float(data.scaler['target_std']),nonnegative=True)
    mask=validation_masks(data)['validation_in_range'];device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    curve,best=fit_feature_model(model,t[0],t[1],data.arrays['train']['y'],v[0][mask],v[1][mask],data.arrays['validation']['y'][mask],
        device=device,learning_rate=float(params['learning_rate']),weight_decay=float(params['weight_decay']),batch_size=int(params['batch_size']),
        max_epochs=2 if quick else int(params['max_epochs']),patience=2 if quick else int(params['patience']),seed=SEED)
    return model,predict_feature_model(model,v[0],v[1],device=device),curve,best


def develop(data,*,quick=False):
    cfg=load_configuration(data.root);models={};predictions={};curves=[];checkpoints=[]
    for length in LENGTHS:
        t=history_inputs(data,length,'train');v=history_inputs(data,length,'validation')
        fitted,pred=_candidate_models(t[2],data.arrays['train']['y'],v[2],cfg['candidates'],seed=SEED,quick=quick)
        for arch in CLASSICAL:
            key=f'{arch}__history_{length}';models[key]=fitted[arch];predictions[key]=physical_counts(pred[arch],data.scaler,data.future['validation'])
        net,norm,curve,best=train_patch(data,t,v,length,cfg['candidates']['patchtst_condition'],quick=quick)
        key=f'patchtst_condition__history_{length}';models[key]=net;predictions[key]=physical_counts(norm,data.scaler,data.future['validation'])
        curves.append(curve.assign(history_bins=length));checkpoints.append(dict(history_bins=length,epoch=int(best),selection_cohort='validation_in_range',parameters=sum(p.numel() for p in net.parameters())))
    scores,cohort,ledger,horizon=score_development(data,predictions)
    _validate_run_alignment(scores,set(models))
    paired=pd.concat([paired_family_gains(scores,base=f'{a}__history_16',comparison=f'{a}__history_{length}',n_boot=2000,seed=SEED) for a in ARCHITECTURES for length in (8,24)],ignore_index=True)
    origins=pd.concat([data.indexes[s].assign(cohort=data.indexes[s].run_id.map(data.manifests[s].set_index('run_id').cohort)) for s in ('train','validation')],ignore_index=True)
    return dict(models=models,scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,paired_gains=paired,
                learning_curve=pd.concat(curves,ignore_index=True),checkpoints=pd.DataFrame(checkpoints),origins=origins,scaler=data.scaler,quick=quick)


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    import joblib,torch
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v14d3_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for name,model in result['models'].items():
            if name.startswith('patchtst'):torch.save(model.cpu().state_dict(),stage/'models'/f'{name}.pt')
            else:joblib.dump(model,stage/'models'/f'{name}.joblib',compress=3)
        for name in ('scores','cohort','predictions','horizon_mae','paired_gains','learning_curve','checkpoints','origins'):
            result[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        (stage/'scaler.json').write_text(json.dumps(result['scaler'],indent=2,sort_keys=True)+'\n',encoding='utf-8')
        lines=['# V14-D3: matched forecast origins (development only)','',
            'Compare 8, 16, 24 history bins (40, 80, 120 ms), fixed 5-bin horizon and identical origins 24–45 inclusive in every run. The shorter histories are nested suffixes of the longest. All models see history + schedule only; configuration is masked. No future target outcomes enter inputs; normalization uses training traces only.',
            '22 windows per run for ALL candidates; the old V14-C 80-ms scores used 30 windows per run and cannot be directly compared. PatchTST checkpoint selection uses in-range validation only. Same patch hyperparameters but longer history increases parameter count and computation. Recent-delivery rolling average can contain a small amount of pre-window information. No new held-out evidence; paired bootstrap intervals are exploratory and unadjusted.','',
            '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.4f} | {r.mean_run_active_mae:.4f} | {r.functioning_run_mae:.4f} | {r.zero_run_mae:.4f} |')
        lines+=['','See paired_gains.csv: positive gains favor the candidate versus the retrained 16-bin reference.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        prov={'role':'V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST','v14_plan_sha256':EXPECTED_PLAN_SHA256,'history_bins':list(LENGTHS),'forecast_origin_bins':[24,45],
              'trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),'generation_lock_sha256':hash_file(root/LOCK_FILE),
              'seed':SEED,'quick_smoke':result['quick'],'source_sha256':{p:hash_file(root/p) for p in SOURCES},
              'output_sha256':{p.relative_to(stage).as_posix():hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8');stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False):
    if destination(root,quick).exists():raise FileExistsError('Existing V14-D3 results; refuse overwrite')
    result=develop(load_common(root),quick=quick);return result['cohort'],save(root,result)
