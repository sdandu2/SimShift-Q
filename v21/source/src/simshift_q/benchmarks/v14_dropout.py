"""V14-D1: fixed configuration-group masking, development only.

Compare full/history anchors and a 50%-masked training candidate with two
inference policies. No change to training rows, targets, or schedules.
No V13 outcomes, new test data, or shifted checkpoint selection.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v13 import _candidate_models
from simshift_q.benchmarks.v14_ablations import (ModelInputs, make_inputs, read_ablation_config,
                                               CLASSICAL, _validate_run_alignment)
from simshift_q.benchmarks.v14_matched import (load_v14, validation_masks, _train_patchtst,
                                             score_development, paired_family_gains)
from simshift_q.benchmarks.v14_generation import EXPECTED_PLAN_SHA256, LOCK_FILE
from simshift_q.models.feature_training import predict_feature_model

OUT = Path('results/benchmarks/v14_configuration_dropout')
SEED = 31
MASK_RATE = .5
ARCHITECTURES = (*CLASSICAL, 'patchtst_condition')
POLICIES = ('full', 'history', 'dropout_full', 'dropout_masked')


def mask_training(full: ModelInputs, *, seed: int = SEED) -> tuple[ModelInputs,np.ndarray]:
    """Fixed, exactly floor(N/2) random windows; mask all four static features.

    Mask is shared by all architectures, constant across five horizon steps.
    No labels, family outcomes, or validation arrays participate in selection.
    Zero means training mean, not a separate missingness indicator.
    """
    n=len(full.history)
    if n<2 or full.history.shape!=(n,16,5) or full.future.shape!=(n,5,7) or full.matrix.shape!=(n,99):
        raise ValueError('Unexpected configuration-dropout input shape')
    mask=np.zeros(n,dtype=bool)
    mask[np.random.default_rng(seed).permutation(n)[:int(n*MASK_RATE)]]=True
    h=full.history.copy(); f=full.future.copy(); x=full.matrix.copy()
    f[mask,:,3:]=0; x[mask,95:]=0
    if not np.array_equal(x[:,95:],f[:,0,3:]):
        raise AssertionError('Tabular/neural configuration masking mismatch')
    return ModelInputs(h,f,x),mask


def _other_classical(model, matrix, name):
    if name=='lightgbm_condition':
        matrix=pd.DataFrame(matrix)
    return np.column_stack([m.predict(matrix) for m in model])


def develop(data, *, quick=False):
    import torch
    _,base=read_ablation_config(data.root)
    inputs=make_inputs(data)
    train=inputs['train']; val=inputs['validation']; y=data.arrays['train']['y']
    full=train['full']; hist=train['history_plus_schedule']
    masked,mask=mask_training(full)
    val_full=val['full']; val_hist=val['history_plus_schedule']
    in_range=validation_masks(data)['validation_in_range']
    models={}; preds={}; curves=[]; checkpoints=[]
    for fit_name,t,v in (('full',full,val_full),('history',hist,val_hist),('dropout',masked,val_full)):
        fitted,normalized=_candidate_models(t.matrix,y,v.matrix,base['candidates'],seed=SEED,quick=quick)
        for arch in CLASSICAL:
            models[f'{arch}__{fit_name}']=fitted[arch]
            key=f'{arch}__'+('dropout_full' if fit_name=='dropout' else fit_name)
            preds[key]=physical_counts(normalized[arch],data.scaler,data.future['validation'])
            if fit_name=='dropout':
                alt=_other_classical(fitted[arch],val_hist.matrix,arch)
                preds[f'{arch}__dropout_masked']=physical_counts(alt,data.scaler,data.future['validation'])
        net,norm,curve,best=_train_patchtst(data,(t.history,t.future,t.matrix),
            (v.history,v.future,v.matrix),base['candidates']['patchtst_condition'],in_range,seed=SEED,quick=quick)
        arch='patchtst_condition'; models[f'{arch}__{fit_name}']=net
        key=f'{arch}__'+('dropout_full' if fit_name=='dropout' else fit_name)
        preds[key]=physical_counts(norm,data.scaler,data.future['validation'])
        if fit_name=='dropout':
            device=next(net.parameters()).device
            alt=predict_feature_model(net,val_hist.history,val_hist.future,device=device)
            preds[f'{arch}__dropout_masked']=physical_counts(alt,data.scaler,data.future['validation'])
        curves.append(curve.assign(fit=fit_name)); checkpoints.append({'fit':fit_name,'epoch':int(best),'selection_cohort':'validation_in_range','selection_input':'history' if fit_name=='history' else 'full'})
    scores,cohort,ledger,horizon=score_development(data,preds)
    _validate_run_alignment(scores,{f'{a}__{p}' for a in ARCHITECTURES for p in POLICIES})
    paired=[]
    for a in ARCHITECTURES:
        for ref,candidate in [('full','dropout_full'),('history','dropout_full'),('history','dropout_masked'),('dropout_full','dropout_masked')]:
            paired.append(paired_family_gains(scores,base=f'{a}__{ref}',comparison=f'{a}__{candidate}',n_boot=2000,seed=SEED))
    mask_ledger=data.indexes['train'][['run_id','forecast_origin_bin']].copy()
    mask_ledger['configuration_masked']=mask.astype(int)
    return dict(models=models,scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,
                paired_gains=pd.concat(paired,ignore_index=True),learning_curve=pd.concat(curves,ignore_index=True),
                checkpoints=pd.DataFrame(checkpoints),training_mask=mask_ledger,quick=quick)


def destination(root,quick):
    return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    import joblib,torch
    root=Path(root).resolve(); dest=destination(root,result['quick'])
    if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v14d1_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for name,model in result['models'].items():
            if name.startswith('patchtst'):
                torch.save(model.cpu().state_dict(),stage/'models'/f'{name}.pt')
            else: joblib.dump(model,stage/'models'/f'{name}.joblib',compress=3)
        for name in ('scores','cohort','predictions','horizon_mae','paired_gains','learning_curve','checkpoints','training_mask'):
            result[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        sources=['configs/v14_matched_development.yaml','configs/v14_feature_ablations.yaml','src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py','src/simshift_q/benchmarks/v14_dropout.py','src/simshift_q/benchmarks/v13.py','scripts/run_v14_dropout.py']
        provenance={'role':'V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST','v14_plan_sha256':EXPECTED_PLAN_SHA256,
                    'trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),
                    'generation_lock_sha256':hash_file(root/LOCK_FILE),
                    'source_sha256':{p:hash_file(root/p) for p in sources},'seed':SEED,'mask_rate':MASK_RATE,
                    'actual_mask_fraction':float(result['training_mask'].configuration_masked.mean()),
                    'mask_ledger_sha256':hash_file(stage/'training_mask.csv'),'quick_smoke':result['quick'],
                    'checkpoint_selection':'in-range validation only; dropout uses full inputs',
                    'masking':'fixed train window subset; mean masking; no missingness flag'}
        (stage/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        table=result['cohort'].sort_values(['cohort','mean_run_mae'])
        lines=['# V14-D1: configuration dropout (development only)','',
               'Full and history-only anchors are refit using V14-B hyperparameters. Exactly half of training windows (rounded down) have all four standardized configuration features mean-masked. Same rows, histories, schedules, labels, seed and mask across architectures.',
               'The dropout model is evaluated twice: configuration available and mean-masked. These are two policies of the same checkpoint, not independent models. Checkpoint selection uses in-range validation only (full inputs for dropout).',
               'No missingness indicator is used; zero is also a legitimate standardized value. A fixed mask is not epoch-wise stochastic dropout. No hyperparameter or masking-rate sweep. Shifted validation is already seen development data. All paired intervals are exploratory and unadjusted.','',
               '| Cohort | Policy | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in table.itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.4f} | {r.mean_run_active_mae:.4f} | {r.functioning_run_mae:.4f} | {r.zero_run_mae:.4f} |')
        lines+=['','See paired_gains.csv for family bootstrap comparisons (positive favors candidate). No new held-out evidence.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        stage.rename(dest)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return dest


def run(root,*,quick=False):
    root=Path(root).resolve()
    if destination(root,quick).exists(): raise FileExistsError('Existing V14-D1 results; refuse overwrite')
    data=load_v14(root)
    result=develop(data,quick=quick)
    return result['cohort'],save(root,result)
