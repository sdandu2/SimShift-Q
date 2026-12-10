"""V14-D2: matched-width physics-inspired feature reparameterization.
Development only; no changes to V14 traces or protected V13 artifacts.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import _candidate_models
from simshift_q.benchmarks.v14_ablations import (CLASSICAL, ablate_features, make_inputs,
                                               read_ablation_config, _validate_run_alignment)
from simshift_q.benchmarks.v14_matched import (load_v14, validation_masks, _train_patchtst,
                                             score_development, paired_family_gains)
from simshift_q.benchmarks.v14_generation import EXPECTED_PLAN_SHA256, LOCK_FILE

OUT=Path('results/benchmarks/v14_physics_features')
SEED=31
# Nominal documented SeQUeNCe fiber speed, in km/ms (2e8 m/s).
FIBER_SPEED_KM_PER_MS=200.0
ARCHITECTURES=(*CLASSICAL,'patchtst_condition')
VARIANTS=('full','history_plus_schedule','no_coherence_configuration','timing_ratios')
NAMES=('log10_signaling_delay_over_coherence','log10_nominal_channel_delay_over_coherence',
       'request_memory_size','quantum_link_length_km')


def raw_physics(manifest: pd.DataFrame, index: pd.DataFrame) -> np.ndarray:
    """Compute only origin-known configuration. Channel length is one modeled
    router-to-BSM channel, not end-to-end latency. No realized outcomes used.
    """
    columns=['classical_delay_ms','coherence_time_s','request_memory_size','quantum_link_length_km']
    if manifest.run_id.duplicated().any():
        raise ValueError('Duplicated run metadata')
    a=manifest.set_index('run_id')[columns].reindex(index.run_id).to_numpy(dtype=np.float64)
    if not np.isfinite(a).all() or (a<=0).any():
        raise ValueError('Missing/nonpositive known configuration')
    delay,coherence,memory,length=a.T
    coherence_ms=1000*coherence
    # Log differences avoid unnecessary ratio overflow.
    return np.column_stack([np.log10(delay)-np.log10(coherence_ms),
                            np.log10(length/FIBER_SPEED_KM_PER_MS)-np.log10(coherence_ms),memory,length])


def fit_scaler(train: np.ndarray) -> dict:
    if train.ndim!=2 or train.shape[1]!=4 or not len(train) or not np.isfinite(train).all():
        raise ValueError('Invalid training physics features')
    mean=train.mean(axis=0);std=train.std(axis=0)
    std=np.where(std<1e-10,1.,std)
    return {'feature_names':list(NAMES),'fit_split':'train','mean':mean.tolist(),'std':std.tolist(),
            'fiber_speed_km_per_ms':FIBER_SPEED_KM_PER_MS}


def prepare(data):
    """Same five history channels and three schedule channels; swap exactly
    four static columns for a four-dimensional alternative representation.
    Fit the alternative normalization once using training windows ONLY.
    """
    source=make_inputs(data)
    raw={s:raw_physics(data.manifests[s],data.indexes[s]) for s in ('train','validation')}
    scaler=fit_scaler(raw['train'])
    result={}
    for split in ('train','validation'):
        base=source[split]['full']
        f=base.future.copy()
        f[:,:,3:]=((raw[split]-scaler['mean'])/scaler['std'])[:,None,:].astype(np.float32)
        physics=ablate_features(base.history,f,'full')
        if not np.array_equal(physics.matrix[:,:95],base.matrix[:,:95]):
            raise AssertionError('History or schedule changed during reparameterization')
        result[split]={v:source[split][v] for v in VARIANTS if v!='timing_ratios'}
        result[split]['timing_ratios']=physics
    return result,scaler


def develop(data, *, quick=False):
    _,base=read_ablation_config(data.root)
    inputs,scaler=prepare(data)
    y=data.arrays['train']['y']; in_range=validation_masks(data)['validation_in_range']
    models={};predictions={};curves=[];checkpoints=[]
    for variant in VARIANTS:
        t=inputs['train'][variant];v=inputs['validation'][variant]
        fitted,normalized=_candidate_models(t.matrix,y,v.matrix,base['candidates'],seed=SEED,quick=quick)
        for arch in CLASSICAL:
            key=f'{arch}__{variant}';models[key]=fitted[arch]
            predictions[key]=physical_counts(normalized[arch],data.scaler,data.future['validation'])
        net,norm,curve,best=_train_patchtst(data,(t.history,t.future,t.matrix),(v.history,v.future,v.matrix),
            base['candidates']['patchtst_condition'],in_range,seed=SEED,quick=quick)
        key=f'patchtst_condition__{variant}';models[key]=net
        predictions[key]=physical_counts(norm,data.scaler,data.future['validation'])
        curves.append(curve.assign(variant=variant));checkpoints.append({'variant':variant,'epoch':int(best),'selection_cohort':'validation_in_range'})
    scores,cohort,ledger,horizon=score_development(data,predictions)
    _validate_run_alignment(scores,{f'{a}__{v}' for a in ARCHITECTURES for v in VARIANTS})
    paired=[paired_family_gains(scores,base=f'{a}__{v}',comparison=f'{a}__timing_ratios',n_boot=2000,seed=SEED)
            for a in ARCHITECTURES for v in VARIANTS if v!='timing_ratios']
    return dict(models=models,scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,
                paired_gains=pd.concat(paired,ignore_index=True),learning_curve=pd.concat(curves,ignore_index=True),
                checkpoints=pd.DataFrame(checkpoints),physics_scaler=scaler,quick=quick)


SOURCES=('configs/v14_matched_development.yaml','configs/v14_feature_ablations.yaml',
         'src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py',
         'src/simshift_q/benchmarks/v14_physics.py','src/simshift_q/benchmarks/v13.py',
         'src/simshift_q/models/feature_patchtst.py','src/simshift_q/models/feature_training.py',
         'scripts/run_v14_physics.py')


def destination(root,quick):
    return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    import joblib,torch
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v14d2_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for name,model in result['models'].items():
            if name.startswith('patchtst'):torch.save(model.cpu().state_dict(),stage/'models'/f'{name}.pt')
            else:joblib.dump(model,stage/'models'/f'{name}.joblib',compress=3)
        for name in ('scores','cohort','predictions','horizon_mae','paired_gains','learning_curve','checkpoints'):
            result[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        (stage/'physics_scaler.json').write_text(json.dumps(result['physics_scaler'],indent=2,sort_keys=True)+'\n',encoding='utf-8')
        prov={'role':'V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST','v14_plan_sha256':EXPECTED_PLAN_SHA256,
              'trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),
              'generation_lock_sha256':hash_file(root/LOCK_FILE),'seed':SEED,'quick_smoke':result['quick'],
              'source_sha256':{p:hash_file(root/p) for p in SOURCES},
              'output_sha256':{p.relative_to(stage).as_posix():hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()},
              'checkpoint_selection':'validation_in_range only','physics_normalization':'train windows only'}
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        lines=['# V14-D2: timing-ratio representation (development only)','',
               'Same 80-ms history, 25-ms horizon, schedule, training rows, hyperparameters, seed and output gate as V14-B/C. Four variants: raw configuration, history plus schedule, coherence removed, timing ratios.',
               'Timing ratios replace the raw signaling delay and log coherence columns with log10(delay/coherence) and log10(nominal channel propagation/coherence), retaining memory allocation and channel length. Coherence is converted from seconds to ms. Nominal propagation = channel length / 200 km/ms. This is a single-channel proxy, not measured RTT, lifetime, end-to-end delay or a physics law for delivery rate.',
               'Source for nominal speed: https://sequence-rtd-tutorial.readthedocs.io/stable/references/components/optical_channel.html (documented default 0.0002 m/ps). The project does not measure fiber velocity. Representation is deterministic and generally information-preserving, not an intervention on the simulator.',
               'Timing-ratio scaler uses training windows only. Shifted validation is development evidence and has already informed candidate design. Paired intervals are exploratory and unadjusted. No new held-out evidence.','',
               '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.4f} | {r.mean_run_active_mae:.4f} | {r.functioning_run_mae:.4f} | {r.zero_run_mae:.4f} |')
        lines+=['','See paired_gains.csv for family-level comparisons (positive favors timing ratios).','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False):
    root=Path(root).resolve()
    if destination(root,quick).exists():raise FileExistsError('Existing V14-D2 results; refuse overwrite')
    data=load_v14(root);result=develop(data,quick=quick)
    return result['cohort'],save(root,result)
