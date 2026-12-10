"""V13 development audit and condition-aware candidates.

Only V9 TRAIN fits models. V9 VALIDATION selects development choices.
V13 test runs are neither generated nor read here. V11/V12 files are untouched.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import shutil

import numpy as np
import pandas as pd
import yaml

from simshift_q.benchmarks.v02 import (
    load_v9_development, fit_predict_baselines, physical_counts,
    run_level_scores, summary_table,
)
from simshift_q.benchmarks.v12 import (
    _build_cohort_specs, audit_v12_specs, historic_seeds, plan_digest, hash_file,
)
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.feature_training import fit_feature_model, predict_feature_model

DEVELOPMENT_CONFIG = 'configs/v13_development.yaml'
TEST_DRAFT_CONFIG = 'configs/v13_confirmation_draft.yaml'
AUDIT_DIR = 'results/benchmarks/v13_preflight'
DEV_DIR = 'results/benchmarks/v13_v9_development'


def read_configuration(root: Path, path: str) -> dict:
    config_path = Path(root)/path
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError(f'Invalid configuration: {path}')
    return cfg


def _write_once(path: Path, value: str) -> None:
    """Idempotent on identical bytes; do not overwrite an earlier plan or audit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != value:
            raise FileExistsError(f'Refusing to overwrite an existing artifact: {path}')
        return
    with path.open('x', encoding='utf-8') as fh:
        fh.write(value)


def _sha256_mapping(paths: list[Path], root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hash_file(path) for path in sorted(set(paths))}


def _v9_provenance_paths(root: Path, data) -> list[Path]:
    paths = [root / DEVELOPMENT_CONFIG,
             root / TEST_DRAFT_CONFIG,
             root / 'configs/coherence_v9.yaml',
             root / 'data/processed/dataset_v9_coherence_aware/scaler.json']
    for split in ('train', 'validation'):
        paths.append(root / 'data/processed/dataset_v9_coherence_aware' / f'{split}_run_manifest.csv')
        paths.extend((root / rel) for rel in data.manifests[split].raw_csv.tolist())
    paths.extend(root / rel for rel in (
        'scripts/run_v13.py', 'src/simshift_q/benchmarks/v13.py',
        'src/simshift_q/benchmarks/v02.py',
        'src/simshift_q/data/coherence_windows_v9.py',
        'src/simshift_q/data/preprocessing.py',
        'src/simshift_q/models/feature_patchtst.py',
        'src/simshift_q/models/feature_training.py',
        'src/simshift_q/models/physical_v4.py',
        'src/simshift_q/evaluation/v2_experiment.py'))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Missing V9 development artifact: {path}')
    return paths


def feature_selection(data, cfg: dict) -> dict:
    """Column names are an explicit whitelist; targets never enter future features."""
    fc = cfg['forecasting']
    frozen = data.scaler['input_columns']
    history_names = tuple(fc['observed_history'])
    static_names = tuple(fc['known_configuration'])
    if len(history_names) != 5 or len(static_names) != 4:
        raise ValueError('Expected 5 measured history channels and 4 known configurations')
    if (len(set(history_names + static_names)) != 9 or
            any(name not in frozen for name in history_names + static_names) or
            int(fc['future_schedule_features']) != 3):
        raise ValueError('Invalid V13 allowed-input whitelist')
    if history_names != ('new_delivered_pairs','r1_nonraw_fraction',
                         'r2_nonraw_fraction','r3_nonraw_fraction','recent_deliveries_mean_3'):
        raise ValueError('Observed history whitelist changed unexpectedly')
    if static_names != ('classical_delay_ms_known','log10_coherence_ms_known',
                        'request_memory_size_known','quantum_link_length_km_known'):
        raise ValueError('Known configuration whitelist changed unexpectedly')
    if int(fc['history_bins']) != 16 or int(fc['horizon_bins']) != 5 or int(fc['time_bin_ms']) != 5:
        raise ValueError('V13 16 -> 5 at 5 ms is required')
    return {'observed_names':history_names, 'static_names':static_names,
            'history_ix':tuple(frozen.index(col) for col in history_names),
            'static_ix':tuple(frozen.index(col) for col in static_names)}


def condition_inputs(x: np.ndarray, future: np.ndarray, selection: dict) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Past observations + known settings + future schedule, no future outcomes.

    Returns transformer history [N,16,5], future-known [N,5,7], and
    tabular [N, 16*5 + 5*3 + 4]. Static variables are read at forecast origin;
    they must be constant over the 16 history bins.
    """
    if x.ndim != 3 or x.shape[1] != 16 or future.shape != (len(x), 5, 3):
        raise ValueError('V13 expects [N,16,C] histories and [N,5,3] schedule')
    history = x[:, :, list(selection['history_ix'])]
    known_series = x[:, :, list(selection['static_ix'])]
    if not np.isfinite(known_series).all() or not np.isfinite(future).all():
        raise ValueError('Nonfinite known covariates')
    if not np.allclose(known_series, known_series[:, -1:, :], rtol=0, atol=1e-5):
        raise AssertionError('Configuration is not constant within historical window')
    known = known_series[:, -1, :]
    expanded = np.broadcast_to(known[:, None, :], (len(x), 5, len(selection['static_ix'])))
    future_known = np.concatenate((future, expanded), axis=2).astype(np.float32)
    tabular = np.concatenate((history.reshape(len(x), -1),
                              future.reshape(len(x), -1), known), axis=1).astype(np.float32)
    if not (np.isfinite(history).all() and np.isfinite(tabular).all()):
        raise ValueError('Nonfinite or malformed model features')
    return history.astype(np.float32), future_known, tabular


def validate_known_covariates(data, selection: dict) -> dict:
    """Confirm each normalized static input matches its run's manifest settings."""
    cols = data.scaler['input_columns']
    means = np.asarray(data.scaler['feature_mean'], dtype=float)
    stds = np.asarray(data.scaler['feature_std'], dtype=float)
    seen = {}
    for split in ('train','validation'):
        index = data.indexes[split]
        raw_values = data.arrays[split]['X'] * stds[None,None,:] + means[None,None,:]
        meta = data.manifests[split].set_index('run_id')
        expect = {
            'classical_delay_ms_known':meta.classical_delay_ms,
            'log10_coherence_ms_known':np.log10(meta.coherence_time_s.astype(float) * 1000),
            'request_memory_size_known':meta.request_memory_size,
            'quantum_link_length_km_known':meta.quantum_link_length_km,
        }
        for name in selection['static_names']:
            pos = cols.index(name)
            required = index.run_id.map(expect[name]).to_numpy(dtype=float)
            if not np.allclose(raw_values[:, :, pos], required[:,None], atol=3e-5, rtol=2e-5):
                raise AssertionError(f'V9 {split}: {name} does not match origin-time known config')
        if not (index.first_target_bin == index.forecast_origin_bin+1).all():
            raise AssertionError('Future target overlaps observed input')
        seen[split] = {'runs':int(len(data.manifests[split])),
                       'families':int(data.manifests[split].seed.nunique()),
                       'windows':int(len(index))}
    return seen


def build_confirmation_plan(root: Path, *, excluded_seeds=()) -> tuple[list[dict],str]:
    """Construct and audit *metadata only*. Never create or inspect test outcomes."""
    root = Path(root)
    cfg = read_configuration(root, TEST_DRAFT_CONFIG)
    base = read_configuration(root, cfg['base_config'])
    delays = list(map(float,cfg['conditions']['signaling_delays_ms']))
    coherence = list(map(float,cfg['conditions']['coherence_times_s']))
    if (len(delays)!=3 or len(coherence)!=4 or len(set(delays))!=3 or
            len(set(coherence))!=4 or not all(np.isfinite(delays+coherence)) or
            min(delays+coherence)<=0):
        raise ValueError('V13 requires exactly 3 distinct delays × 4 coherence conditions')
    specs=[]
    for cohort, group in cfg['cohorts'].items():
        specs.extend(_build_cohort_specs(base,cfg['experiment_prefix'],cohort,
                                       group,delays,coherence))
    if (len(specs)!=480 or len({spec['seed'] for spec in specs})!=40 or
            {name:int(group['n_scenarios']) for name,group in cfg['cohorts'].items()}
                != {'parameter_shift':20,'joint_shift':20}):
        raise AssertionError('V13 design must be 40 families × 12 = 480 runs')
    forbidden = set(map(int, excluded_seeds))
    forbidden |= historic_seeds(root)
    audit_v12_specs(specs,cfg,prohibited_seeds=forbidden)
    return specs,plan_digest(specs)


def audit_v9_and_plan(root: Path) -> dict:
    root=Path(root).resolve()
    cfg=read_configuration(root,DEVELOPMENT_CONFIG)
    data=load_v9_development(root)
    selection=feature_selection(data,cfg)
    samples=validate_known_covariates(data,selection)
    for split in ('train','validation'):
        condition_inputs(data.arrays[split]['X'],data.future[split],selection)
    planned,design_hash=build_confirmation_plan(root)
    hashes=_sha256_mapping(_v9_provenance_paths(root,data),root)
    audit={
      'status':'V13 development preflight: not a test evaluation',
      'data_source':'V9 train/validation only (V9 test, V11 and V12 never used to fit)',
      'samples':samples,
      'train_seed_ids':sorted(map(int,data.manifests['train'].seed.unique())),
      'validation_seed_ids':sorted(map(int,data.manifests['validation'].seed.unique())),
      'train_only_scaler':'frozen V9 normalization verified by load_v9_development',
      'history_features':list(selection['observed_names']),
      'known_configuration':list(selection['static_names']),
      'future_known':'scheduled request activity and future request timing only',
      'target':'new_delivered_pairs; never supplied as future input',
      'planned_test_runs':len(planned),'planned_test_families':len(set(x['seed'] for x in planned)),
      'test_plan_sha256':design_hash,
      'input_sha256':hashes,
    }
    _write_once(root / AUDIT_DIR / 'training_audit.json', json.dumps(audit,indent=2,sort_keys=True)+'\n')
    return audit


def save_confirmation_plan(root: Path) -> dict:
    root=Path(root).resolve()
    specs, digest=build_confirmation_plan(root)
    payload={'status':'DRAFT_NOT_FROZEN: no V13 test runs generated or scored',
             'test_plan_sha256':digest, 'n_runs':len(specs),
             'n_scenario_families':len(set(x['seed'] for x in specs)),
             'cohorts':{'parameter_shift':240,'joint_shift':240},
             'conditions':read_configuration(root,TEST_DRAFT_CONFIG)['conditions'],
             'historical_seed_collision':False,
             'warning':'The conditions were informed by V12; freeze model + plan before generating V13 data.'}
    _write_once(root / AUDIT_DIR / 'confirmation_plan.json',
                json.dumps(payload,indent=2,sort_keys=True)+'\n')
    # Not a run manifest: design metadata only, without target outcomes or trace paths.
    frame=pd.DataFrame([{k:v for k,v in spec.items() if k!='config'} for spec in specs])
    _write_once(root / AUDIT_DIR / 'planned_scenarios.csv',frame.to_csv(index=False))
    return payload


def _candidate_models(train_matrix: np.ndarray, train_target: np.ndarray,
                      val_matrix: np.ndarray, cfg: dict, *, seed: int, quick=False):
    """Classical models, trained on V9 train only, identical numeric feature matrix."""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor
    from lightgbm import LGBMRegressor
    output={}; models={}
    r=Ridge(**cfg['ridge_condition'])
    r.fit(train_matrix,train_target)
    models['ridge_condition']=r
    output['ridge_condition']=r.predict(val_matrix)
    params=dict(cfg['histgb_condition'])
    if quick: params['max_iter']=min(8,params['max_iter'])
    col=[]; pred=[]
    for h in range(train_target.shape[1]):
        reg=HistGradientBoostingRegressor(**params,early_stopping=False,random_state=seed)
        reg.fit(train_matrix,train_target[:,h]); col.append(reg); pred.append(reg.predict(val_matrix))
    models['histgb_condition']=col
    output['histgb_condition']=np.column_stack(pred)
    params=dict(cfg['lightgbm_condition'])
    if quick: params['n_estimators']=min(8,params['n_estimators'])
    col=[]; pred=[]
    trainframe=pd.DataFrame(train_matrix)
    valframe=pd.DataFrame(val_matrix,columns=trainframe.columns)
    for h in range(train_target.shape[1]):
        reg=LGBMRegressor(**params,random_state=seed,n_jobs=2,verbosity=-1,
                           deterministic=True,force_col_wise=True)
        reg.fit(trainframe, np.ascontiguousarray(train_target[:,h]))
        col.append(reg);pred.append(reg.predict(valframe))
    models['lightgbm_condition']=col
    output['lightgbm_condition']=np.column_stack(pred)
    return models,output


def _condition_patchtst(data, train_tuple, val_tuple, cfg, *, seed, quick):
    import torch
    hx, fx, _ = train_tuple
    hv, fv, _ = val_tuple
    params=dict(cfg['patchtst_condition'])
    setup={key:params[key] for key in ('patch_length','patch_stride','d_model',
                                       'n_heads','n_layers','d_ff','dropout')}
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    network=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=5,
                                  n_future_features=7,**setup)
    model=CountForecastHead(network,data.scaler['target_mean'],data.scaler['target_std'],
                            nonnegative=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    history,best_epoch=fit_feature_model(
        model,hx,fx,data.arrays['train']['y'],
        hv,fv,data.arrays['validation']['y'], device=device,
        learning_rate=float(params['learning_rate']),weight_decay=float(params['weight_decay']),
        batch_size=int(params['batch_size']),
        max_epochs=2 if quick else int(params['max_epochs']),
        patience=2 if quick else int(params['patience']),seed=seed)
    val_pred=predict_feature_model(model,hv,fv,device=device)
    return model, val_pred, history, int(best_epoch)


def evaluate_v13_development(root: Path, *, quick: bool=False) -> pd.DataFrame:
    """Fit V9-train only; evaluate V9 validation; persist without overwriting."""
    import joblib
    import torch
    root=Path(root).resolve()
    destination=root/(DEV_DIR+('_smoke' if quick else ''))
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'V13 development exists: {destination}; no silent overwrite')
    audit = audit_v9_and_plan(root)
    data=load_v9_development(root)
    cfg=read_configuration(root,DEVELOPMENT_CONFIG)
    selection=feature_selection(data,cfg)
    train=condition_inputs(data.arrays['train']['X'],data.future['train'],selection)
    val=condition_inputs(data.arrays['validation']['X'],data.future['validation'],selection)
    params=cfg['candidates']
    seed=int(cfg['seed'])
    models, normalized=_candidate_models(train[2],data.arrays['train']['y'],
                                               val[2],params,seed=seed,quick=quick)
    torch_model,torch_val,learning,best_epoch=_condition_patchtst(
        data,train,val,params,seed=seed,quick=quick)
    normalized['patchtst_condition']=torch_val
    predictions={name:physical_counts(pred,data.scaler,data.future['validation'])
                 for name,pred in normalized.items()}
    reference=fit_predict_baselines(data,methods=('frozen_patchtst_v9',),seed=seed,quick=quick)
    for name in ('frozen_patchtst_v9','schedule_gated_average'):
        predictions[name]=reference[name]
    true=data.arrays['validation']['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    scores=pd.concat([
        run_level_scores(true,pred,data.indexes['validation'],data.manifests['validation'],
                         data.future['validation'],model=model)
        for model,pred in predictions.items()
    ],ignore_index=True)
    summary=summary_table(scores)
    destination=root/(DEV_DIR+('_smoke' if quick else ''))
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'V13 development exists: {destination}; no silent overwrite')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.v13_stage_',dir=destination.parent))
    try:
        (staging/'models').mkdir()
        for name,model in models.items():
            joblib.dump(model,staging/'models'/f'{name}.joblib',compress=3)
        torch.save(torch_model.cpu().state_dict(),staging/'models'/'patchtst_condition.pt')
        summary.to_csv(staging/'summary.csv',index=False)
        scores.to_csv(staging/'run_scores.csv',index=False)
        learning.to_csv(staging/'patchtst_learning_curve.csv',index=False)
        # V9 development-only operating-failure diagnostics, using the fixed
        # 0.5-pair exploratory threshold. Overlapping windows are clustered
        # within complete runs, never counted as independent test cases.
        val_manifest=data.manifests['validation'].set_index('run_id')
        val_index=data.indexes['validation']
        zero_rows=[]
        for name,pred in predictions.items():
            for run_id,positions in val_index.groupby('run_id',sort=False).indices.items():
                if float(val_manifest.at[run_id,'total_delivered_pairs']) != 0:
                    continue
                positions=np.asarray(positions,dtype=int)
                active=data.future['validation'][positions,:,0] > 0.5
                eligible=pred[positions][active]
                if not len(eligible):
                    continue
                zero_rows.append({
                    'model':name,'run_id':run_id,'seed':int(val_manifest.at[run_id,'seed']),
                    'active_forecast_steps':len(eligible),
                    'mean_predicted_active_pairs':float(np.mean(eligible)),
                    'fraction_active_predictions_gt_0_5':float(np.mean(eligible>0.5)),
                    'max_predicted_active_pairs':float(np.max(eligible)),
                })
        pd.DataFrame(zero_rows,columns=['model','run_id','seed','active_forecast_steps',
            'mean_predicted_active_pairs','fraction_active_predictions_gt_0_5',
            'max_predicted_active_pairs']).to_csv(
                staging/'zero_throughput_validation.csv',index=False)
        index=data.indexes['validation']
        rows=[]
        for name,pred in predictions.items():
            rows.append(pd.DataFrame({
                'model':name,'run_id':np.repeat(index.run_id.to_numpy(),5),
                'forecast_origin_bin':np.repeat(index.forecast_origin_bin.to_numpy(),5),
                'horizon_step':np.tile(np.arange(1,6),len(index)),
                'actual':true.reshape(-1),'predicted':pred.reshape(-1),
                'scheduled_active':data.future['validation'][:,:,0].reshape(-1)}))
        pd.concat(rows,ignore_index=True).to_csv(staging/'predictions.csv',index=False)
        meta={
          'status':'V9 DEVELOPMENT ONLY; never evaluate V13 tests with unfrozen candidates',
          'quick_smoke':quick, 'seed':seed,
          'training_families':audit['samples']['train']['families'],
          'validation_families':audit['samples']['validation']['families'],
          'training_runs':audit['samples']['train']['runs'],
          'validation_runs':audit['samples']['validation']['runs'],
          'training_sha256':audit['input_sha256'],
          'v13_test_plan_sha256':audit['test_plan_sha256'],
          'features':{'observed':list(selection['observed_names']),
                      'known_configuration':list(selection['static_names']),
                      'future_schedule_features':3},
          'new_candidate_feature_parity':'Identical information for all four condition-aware models',
          'legacy_reference_limitation':'Frozen V9 PatchTST has fewer inputs; descriptive reference only',
          'patchtst_best_epoch':best_epoch,
          'checkpoint_selection':'V9 validation loss only',
          'not_publication_evidence':'V9 validation outcomes used in development',
        }
        (staging/'provenance.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        digests={p.relative_to(staging).as_posix():hash_file(p) for p in staging.rglob('*') if p.is_file()}
        (staging/'sha256.json').write_text(json.dumps(digests,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if destination.exists():
            # Empty existing directory is allowed only as a prior placeholder.
            destination.rmdir()
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    return summary
