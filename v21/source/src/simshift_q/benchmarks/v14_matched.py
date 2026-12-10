"""V14-B: matched-information training on the protected V14 DEVELOPMENT data.

No V11/V12/V13 test predictions, targets, traces or trained models are loaded.
V14 in-range validation selects a neural checkpoint; shifted validation is
reported separately. Results are NOT a fresh held-out test confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
import yaml

from simshift_q.benchmarks.v02 import (physical_counts, run_level_scores,
                                      summary_table)
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import feature_selection, condition_inputs, _candidate_models
from simshift_q.benchmarks.v14_generation import (verify_traces, EXPECTED_PLAN_SHA256,
                                                    COHORTS, COUNTS, LOCK_FILE)
from simshift_q.data.coherence_windows_v9 import prepare_v9_windows
from simshift_q.evaluation.v2_experiment import (make_future_schedule,
                                                  schedule_gated_average,
                                                  train_active_mean_rate)
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
from simshift_q.models.feature_training import fit_feature_model, predict_feature_model
from simshift_q.models.physical_v4 import CountForecastHead

CONFIG_PATH = Path('configs/v14_matched_development.yaml')
OUT_DIR = Path('results/benchmarks/v14_matched_development')
EXPECTED_COLUMNS = ('new_delivered_pairs', 'r1_nonraw_fraction', 'r2_nonraw_fraction',
                    'r3_nonraw_fraction', 'scheduled_request_active',
                    'ms_until_request_start', 'ms_until_request_end',
                    'request_memory_size_known', 'quantum_link_length_km_known',
                    'recent_deliveries_mean_3', 'classical_delay_ms_known',
                    'log10_coherence_ms_known')
SCORED_COHORTS = ('validation_in_range','validation_shift')


@dataclass
class MatchedData:
    arrays: dict
    indexes: dict
    manifests: dict
    scaler: dict
    future: dict
    root: Path


def load_configuration(root: Path) -> dict:
    cfg = yaml.safe_load((Path(root)/CONFIG_PATH).read_text(encoding='utf-8'))
    if (cfg['status'] != 'V14_DEVELOPMENT_ONLY_NOT_TEST'
        or cfg['source_data_plan_sha256'] != EXPECTED_PLAN_SHA256
        or cfg['selection_cohort'] != 'validation_in_range'
        or tuple(cfg['report_cohorts']) != SCORED_COHORTS
        or int(cfg['seed']) != 31):
        raise AssertionError('Unexpected V14-B development protocol')
    return cfg


def validate_development_manifest(manifest: pd.DataFrame, *, strict=True) -> None:
    needed = {'run_id','seed','split','cohort','raw_csv','n_bins','total_delivered_pairs',
              'request_start_ms','request_end_ms','classical_delay_ms','coherence_time_s',
              'request_memory_size','quantum_link_length_km'}
    if (not needed.issubset(manifest) or manifest.run_id.isna().any() or
        manifest.run_id.duplicated().any() or manifest.seed.isna().any()):
        raise AssertionError('Invalid V14 run manifest')
    if not set(manifest.cohort).issubset(COHORTS) or set(manifest.cohort) != set(COHORTS):
        raise AssertionError('Expected three V14 development cohorts')
    if not (manifest.split.eq('train') == manifest.cohort.eq('train')).all():
        raise AssertionError('Train/validation split inconsistency')
    if not set(manifest.split).issubset({'train','validation'}):
        raise AssertionError('Unexpected split')
    seeds = [set(manifest.loc[manifest.cohort == c,'seed']) for c in COHORTS]
    if any(seeds[a] & seeds[b] for a,b in [(0,1),(0,2),(1,2)]):
        raise AssertionError('Training and validation families overlap')
    if strict and (manifest.groupby('cohort').size().to_dict() != COUNTS or
                   {c:len(seeds[i]) for i,c in enumerate(COHORTS)} !=
                    {'train':48,'validation_in_range':8,'validation_shift':8}):
        raise AssertionError('V14 manifest incomplete')
    if not (manifest.n_bins == 50).all():
        raise AssertionError('Unexpected trace length')
    if not all(isinstance(x,str) and x.startswith('data/v14_development/features/')
               and '..' not in Path(x).parts for x in manifest.raw_csv):
        # In non-strict unit fixtures, allow historical V9 feature traces.
        if strict:
            raise AssertionError('Forecast training tried to access a non-V14 trace')
    if not (manifest.request_start_ms < manifest.request_end_ms).all():
        raise AssertionError('Bad known request schedule')
    if (manifest.total_delivered_pairs < 0).any():
        raise AssertionError('Invalid target counts')


def load_v14(root: Path) -> MatchedData:
    """Rechecks the frozen hash ledger before loading any outcomes."""
    root=Path(root).resolve()
    manifest=verify_traces(root)
    validate_development_manifest(manifest)
    return prepare_matched(root, manifest, strict=True)


def prepare_matched(root: Path, manifest: pd.DataFrame, *, strict=True) -> MatchedData:
    """Split-safe array preparation. `strict=False` is for V9-based unit fixtures ONLY."""
    root=Path(root).resolve()
    validate_development_manifest(manifest,strict=strict)
    if strict and not (root/'data/v14_development/trace_files_sha256.json').is_file():
        raise FileNotFoundError('V14 protected trace ledger missing')
    cfg=load_configuration(root)
    arrays,indexes,scaler=prepare_v9_windows(manifest,root,
        input_columns=list(EXPECTED_COLUMNS), target_column='new_delivered_pairs',
        lookback=int(cfg['forecasting']['history_bins']),
        horizon=int(cfg['forecasting']['horizon_bins']),stride=1)
    if tuple(scaler['input_columns']) != EXPECTED_COLUMNS or scaler['fit_split'] != 'train':
        raise AssertionError('Wrong feature order or normalization split')
    future={}
    for split in ('train','validation'):
        future[split]=make_future_schedule(indexes[split],manifest,horizon=5,
                                          time_bin_ms=5.0,duration_ms=250.0)
        if not (indexes[split].first_target_bin == indexes[split].forecast_origin_bin+1).all():
            raise AssertionError('Forecast target overlaps history')
    manifests={s:manifest.loc[manifest.split==s].copy() for s in ('train','validation')}
    # In-range versus shifted selections come from scenario-family manifests,
    # never from target counts or observed prediction errors.
    in_range=set(manifest.loc[manifest.cohort=='validation_in_range','run_id'])
    shift=set(manifest.loc[manifest.cohort=='validation_shift','run_id'])
    observed=set(indexes['validation'].run_id)
    if not in_range or not shift or in_range & shift or observed != in_range | shift:
        raise AssertionError('Validation cohort assignment invalid')
    expected_static = {
        'classical_delay_ms_known':lambda m:m.classical_delay_ms.to_numpy(float),
        'log10_coherence_ms_known':lambda m:np.log10(m.coherence_time_s.to_numpy(float)*1000),
        'request_memory_size_known':lambda m:m.request_memory_size.to_numpy(float),
        'quantum_link_length_km_known':lambda m:m.quantum_link_length_km.to_numpy(float),
    }
    mean=np.asarray(scaler['feature_mean']);std=np.asarray(scaler['feature_std'])
    for split in ('train','validation'):
        raw_x=arrays[split]['X']*std[None,None,:]+mean[None,None,:]
        mapping=manifests[split].set_index('run_id')
        for col, fn in expected_static.items():
            expected = indexes[split].run_id.map(pd.Series(fn(mapping),index=mapping.index)).to_numpy()
            if not np.allclose(raw_x[:,:,scaler['input_columns'].index(col)],expected[:,None],
                               atol=5e-5,rtol=2e-5):
                raise AssertionError(f'Known configuration mismatch: {split}/{col}')
    return MatchedData(arrays,indexes,manifests,scaler,future,root)


def validation_masks(data: MatchedData) -> dict:
    cohort_map=data.manifests['validation'].set_index('run_id').cohort
    labels=data.indexes['validation'].run_id.map(cohort_map)
    if labels.isna().any():
        raise AssertionError('Missing validation cohort')
    masks={name:(labels==name).to_numpy() for name in SCORED_COHORTS}
    if not all(mask.any() for mask in masks.values()) or np.any(masks[SCORED_COHORTS[0]] & masks[SCORED_COHORTS[1]]):
        raise AssertionError('Invalid validation split masks')
    return masks


def _train_patchtst(data: MatchedData, train: tuple, valid: tuple, params: dict,
                    mask: np.ndarray, *, seed:int, quick:bool):
    import torch
    setup={k:params[k] for k in ('patch_length','patch_stride','d_model','n_heads',
                                  'n_layers','d_ff','dropout')}
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    net=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=5,n_future_features=7,**setup)
    model=CountForecastHead(net,float(data.scaler['target_mean']),
                            float(data.scaler['target_std']),nonnegative=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss,best=fit_feature_model(
        model,train[0],train[1],data.arrays['train']['y'],
        valid[0][mask],valid[1][mask],data.arrays['validation']['y'][mask],
        device=device,learning_rate=float(params['learning_rate']),
        weight_decay=float(params['weight_decay']),batch_size=int(params['batch_size']),
        max_epochs=2 if quick else int(params['max_epochs']),
        patience=2 if quick else int(params['patience']),seed=seed)
    return model,predict_feature_model(model,valid[0],valid[1],device=device),loss,best


def paired_family_gains(scores: pd.DataFrame, *, base: str, comparison: str,
                        n_boot: int, seed: int) -> pd.DataFrame:
    """Exploratory development-only paired family resamples; one unit per family."""
    if n_boot < 100:
        raise ValueError('Bootstrap resamples must be >=100')
    rows=[]
    for cohort in SCORED_COHORTS:
        group=scores[scores.cohort==cohort]
        pivot=group.pivot(index=['seed','run_id'],columns='model',values='mae')
        if base not in pivot or comparison not in pivot or pivot[[base,comparison]].isna().any().any():
            raise AssertionError('Unpaired validation model results')
        differences=(pivot[base]-pivot[comparison]).groupby(level='seed').mean()
        values=differences.to_numpy(float)
        rng=np.random.default_rng(seed)
        means=values[rng.integers(0,len(values),(n_boot,len(values)))].mean(axis=1)
        rows.append({'cohort':cohort,'reference':base,'candidate':comparison,
                     'mean_run_mae_gain':float(values.mean()),
                     'family_win_fraction':float(np.mean(values>0)),
                     'family_count':int(len(values)),
                     'ci_lower_95':float(np.quantile(means,.025)),
                     'ci_upper_95':float(np.quantile(means,.975)),
                     'bootstrap_resamples':n_boot})
    return pd.DataFrame(rows)


def score_development(data: MatchedData, predictions: dict[str,np.ndarray]) -> tuple:
    masks=validation_masks(data)
    schedule=data.future['validation']
    ytrue=data.arrays['validation']['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    if not (np.isfinite(ytrue).all() and (ytrue>=-1e-5).all()):
        raise AssertionError('Nonphysical targets')
    scoreframes=[]; ledgers=[]; horizonrows=[]
    for model,pred in predictions.items():
        if pred.shape != ytrue.shape:
            raise AssertionError(f'Prediction shape incorrect: {model}')
        for cohort,mask in masks.items():
            ix=data.indexes['validation'].loc[mask].reset_index(drop=True)
            runs=run_level_scores(ytrue[mask],pred[mask],ix,data.manifests['validation'],
                                  schedule[mask],model=model)
            runs['cohort']=cohort
            scoreframes.append(runs)
            for h in range(5):
                err=np.abs(ytrue[mask,h]-pred[mask,h])
                active=schedule[mask,h,0]>.5
                horizonrows.append({'model':model,'cohort':cohort,'horizon_step':h+1,
                                    'mae':float(err.mean()),
                                    'active_mae':float(err[active].mean()) if active.any() else np.nan})
            ledgers.append(pd.DataFrame({
                'model':model,'cohort':cohort,
                'run_id':np.repeat(ix.run_id.to_numpy(),5),
                'forecast_origin_bin':np.repeat(ix.forecast_origin_bin.to_numpy(),5),
                'horizon_step':np.tile(np.arange(1,6),len(ix)),
                'actual':ytrue[mask].reshape(-1),
                'predicted':pred[mask].reshape(-1),
                'scheduled_active':schedule[mask,:,0].reshape(-1)}))
    runs=pd.concat(scoreframes,ignore_index=True)
    by_cohort=pd.concat([summary_table(runs.loc[runs.cohort==cohort]).assign(cohort=cohort)
                         for cohort in SCORED_COHORTS],ignore_index=True)
    if runs.groupby(['model','cohort']).run_id.nunique().min()<1:
        raise AssertionError('Missing model/cohort results')
    return runs,by_cohort,pd.concat(ledgers,ignore_index=True),pd.DataFrame(horizonrows)


def develop(data: MatchedData, *, quick: bool=False) -> dict:
    """Train classical and neural models on the SAME inputs, V14 train only.

    The in-range validation group selects the PatchTST checkpoint; shifted
    validation is never used for that selection. Hyperparameters fixed in YAML.
    """
    from simshift_q.benchmarks.v13 import feature_selection
    cfg=load_configuration(data.root)
    sel=feature_selection(data,cfg)
    train=condition_inputs(data.arrays['train']['X'],data.future['train'],sel)
    validation=condition_inputs(data.arrays['validation']['X'],data.future['validation'],sel)
    selection_mask=validation_masks(data)['validation_in_range']
    models,normalized=_candidate_models(train[2],data.arrays['train']['y'],
                                        validation[2],cfg['candidates'],
                                        seed=int(cfg['seed']),quick=quick)
    torch_model,torch_pred,curve,best=_train_patchtst(
        data,train,validation,cfg['candidates']['patchtst_condition'],selection_mask,
        seed=int(cfg['seed']),quick=quick)
    models['patchtst_condition']=torch_model
    normalized['patchtst_condition']=torch_pred
    preds={name:physical_counts(value,data.scaler,data.future['validation'])
           for name,value in normalized.items()}
    fallback=train_active_mean_rate(data.manifests['train'],data.root)
    average=schedule_gated_average(data.arrays['validation']['X'],data.future['validation'],
        data.scaler,target_channel=list(EXPECTED_COLUMNS).index('new_delivered_pairs'),
        active_fallback=fallback,average_bins=4)
    preds['schedule_gated_average']=physical_counts(average,data.scaler,data.future['validation'])
    runs,cohorts,ledger,horizon=score_development(data,preds)
    boot_cfg=cfg['bootstrap']; paired=[]
    for competitor in ('ridge_condition','histgb_condition','lightgbm_condition'):
        paired.append(paired_family_gains(runs,base='patchtst_condition',
                      comparison=competitor,n_boot=int(boot_cfg['family_resamples']),
                      seed=int(boot_cfg['seed'])))
    return {'models':models,'run_scores':runs,'by_cohort':cohorts,
            'predictions':ledger,'horizon_mae':horizon,'learning_curve':curve,
            'best_epoch':best,'paired_diagnostics':pd.concat(paired,ignore_index=True),
            'scaler':data.scaler,'feature_selection':sel,'cfg':cfg,
            'fallback':fallback}


def save_development(root: Path, result: dict, *, quick: bool=False) -> Path:
    """Write into a new V14-only directory; refuse silent overwrites."""
    import joblib
    import torch
    root=Path(root).resolve()
    destination=root/(str(OUT_DIR)+('_smoke' if quick else ''))
    if destination.exists():
        raise FileExistsError(f'Existing V14-B development results: {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v14b_stage_',dir=destination.parent))
    try:
        modeldir=stage/'models';modeldir.mkdir()
        for name,model in result['models'].items():
            if name=='patchtst_condition':
                torch.save(model.cpu().state_dict(),modeldir/f'{name}.pt')
            else:
                joblib.dump(model,modeldir/f'{name}.joblib',compress=3)
        for key in ('run_scores','by_cohort','predictions','horizon_mae',
                    'paired_diagnostics'):
            result[key].to_csv(stage/f'{key}.csv',index=False)
        result['learning_curve'].to_csv(stage/'patchtst_learning_curve.csv',index=False)
        (stage/'scaler.json').write_text(json.dumps(result['scaler'],sort_keys=True,indent=2)+'\n',encoding='utf-8')
        fields={'observed_history':list(result['feature_selection']['observed_names']),
                'known_configuration':list(result['feature_selection']['static_names']),
                'future_schedule': ['active','time_to_start','time_to_end'],
                'target':'new_delivered_pairs', 'window':'16 history bins -> 5 future bins',
                'normalization':'TRAIN-only', 'input_parity':'same observed, configuration and schedule'}
        (stage/'feature_interface.json').write_text(json.dumps(fields,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        provenance={
            'dataset_role':'V14_DEVELOPMENT_ONLY_NO_HELD_OUT_TEST',
            'plan_sha256':EXPECTED_PLAN_SHA256,
            'source_trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),
            'generator_lock_sha256':hash_file(root/LOCK_FILE),
            'v14b_config_sha256':hash_file(root/CONFIG_PATH),
            'v14b_module_sha256':hash_file(root/'src/simshift_q/benchmarks/v14_matched.py'),
            'seed':result['cfg']['seed'],'quick_smoke':quick,
            'train_families':48,'in_range_validation_families':8,'shifted_validation_families':8,
            'primary_selection_cohort':'validation_in_range',
            'checkpoint_selection':'in-range validation normalized MSE',
            'validation_intervals':'exploratory; model-development comparisons; no adjusted claims',
            'patchtst_best_epoch':int(result['best_epoch']),
            'train_active_fallback':float(result['fallback'])}
        (stage/'provenance.json').write_text(json.dumps(provenance,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        lines=['# V14-B — Matched-information DEVELOPMENT comparison','','Not held-out test evidence. No V12/V13 outcomes read.',
               'All models receive 16 bins of the same observed history, 4 configuration variables and 5 future bins of 3 planned schedule variables.',
               'PatchTST checkpoint selected on **in-range validation only**. Shifted validation is a diagnostic, not a future frozen test.',
               'Input parity does not imply equal tuning or architecture parity.',
               f'Plan SHA256: `{EXPECTED_PLAN_SHA256}`',
               f'PatchTST selected epoch: {int(result["best_epoch"])}', '',
               '## Cohort-level mean run MAE', '',
               '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero-run MAE |',
               '|---|---|---:|---:|---:|---:|']
        for r in result['by_cohort'].itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.4f} | '
                         f'{r.mean_run_active_mae:.4f} | {r.functioning_run_mae:.4f} | '
                         f'{r.zero_run_mae:.4f} |')
        lines+=['','## Interpretation','',
                'Bootstrap intervals use independent scenario families, not overlapping forecast windows.',
                'Do not compare V14 development MAEs directly with frozen V13 test MAEs as if sampled from the same distribution.',
                'Future V14-C ablations should separate observed history, static configuration and future schedule.',
                'Select and freeze any new held-out evaluation protocol independently after development.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        # Matplotlib is a reporting convenience; analysis CSVs are authoritative.
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            df=result['by_cohort']; fig,ax=plt.subplots(figsize=(11,5))
            models=list(df.model.unique());x=np.arange(len(models));width=.34
            for i,cohort in enumerate(SCORED_COHORTS):
                values=df.set_index(['cohort','model']).loc[[(cohort,m) for m in models],'mean_run_mae'].to_numpy()
                ax.bar(x+(i-.5)*width,values,width,label=cohort)
            ax.set_xticks(x,models,rotation=24,ha='right');ax.set_ylabel('Mean run MAE (lower better)')
            ax.legend();ax.set_title('V14 matched-information development validation')
            fig.tight_layout();fig.savefig(stage/'validation_mae.png',dpi=150);plt.close(fig)
            curve=result['learning_curve'];fig,ax=plt.subplots(figsize=(8,4))
            ax.plot(curve.epoch,curve.train_mse,label='Train MSE')
            ax.plot(curve.epoch,curve.val_mse,label='In-range validation MSE')
            ax.set_xlabel('Epoch');ax.set_ylabel('Normalized target MSE');ax.legend();fig.tight_layout()
            fig.savefig(stage/'patchtst_learning_curve.png',dpi=150);plt.close(fig)
        except ImportError:
            pass
        # Only a fully completed staging folder may be promoted into destination.
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


def run(root: Path, *, quick: bool=False) -> tuple[pd.DataFrame,Path]:
    root=Path(root).resolve()
    dest=root/(str(OUT_DIR)+('_smoke' if quick else ''))
    if dest.exists():
        raise FileExistsError(f'V14-B outputs already exist: {dest}; do not overwrite')
    data=load_v14(root)
    result=develop(data,quick=quick)
    out=save_development(root,result,quick=quick)
    return result['by_cohort'],out
