"""V13-E: sealed, one-shot prospective 480-run confirmation evaluation.

Requires the separately verified V13-D freeze. Do not edit frozen V9/V13
modules or checkpoints; lock THIS runner before any V13 test simulation.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from simshift_q.benchmarks.v02 import physical_counts, run_level_scores, summary_table
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import (
    DEVELOPMENT_CONFIG, build_confirmation_plan, condition_inputs,
    feature_selection, read_configuration,
)
from simshift_q.benchmarks.v13_freeze import FROZEN_DIR, verify_v13
from simshift_q.benchmarks.v13_reliability import (
    attenuation, eligible_zero_target, predict_zero_risk,
)
from simshift_q.data.coherence_v9 import add_coherence_feature
from simshift_q.data.coherence_windows_v9 import transform_v9_test
from simshift_q.data.expansion import annotate_observed_trace, save_feature_trace
from simshift_q.data.memory_v6 import manifest_memory_row
from simshift_q.data.robustness import with_delay_feature
from simshift_q.evaluation.v2_experiment import make_future_schedule, schedule_gated_average
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
from simshift_q.models.feature_training import predict_feature_model
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.simulation.batch_runner import run_or_load

EXPECTED_PLAN_SHA256 = '360e13a9e35a332f88897234425ac28d4d224cd3316b141582a7bae79074438d'
RUNNER_LOCK = Path('results/benchmarks/v13_runner_lock/runner_lock.json')
DATA_DIR = Path('data/v13_confirmation')  # Outside historical processed/ manifests seed scan.
RESULT_DIR = Path('results/benchmarks/v13_confirmation_test')
RUNNER_SOURCES = (
    'src/simshift_q/benchmarks/v13_confirmation.py',
    'scripts/run_v13_confirmation.py',
    'docs/V13E_RUNNER_PROTOCOL.md',
)
MODELS = (
    'histgb_condition__attenuate_0p5', 'histgb_condition',
    'histgb_condition__attenuate_1p0', 'lightgbm_condition',
    'ridge_condition', 'patchtst_condition', 'frozen_patchtst_v9',
    'schedule_gated_average',
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _save_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise FileExistsError(f'Protected output differs: {path}')
        return
    with path.open('x', encoding='utf-8') as out:
        out.write(content)


def _specs(root: Path):
    specs, digest = build_confirmation_plan(root)
    if digest != EXPECTED_PLAN_SHA256 or len(specs) != 480 or len({s['seed'] for s in specs}) != 40:
        raise AssertionError('Frozen V13 scenario plan unexpectedly changed')
    return specs


def _test_exists(root: Path, specs) -> bool:
    return (any((root/'data/raw'/f'{s["run_id"]}.csv').exists() or
                (root/'data/raw'/f'{s["run_id"]}.json').exists() for s in specs)
            or (root/DATA_DIR).exists() or (root/RESULT_DIR).exists())


def seal_runner(root: Path) -> dict:
    """Second lock is created BEFORE any real V13 test traces exist."""
    root = Path(root).resolve()
    if (root/RUNNER_LOCK).exists():
        raise FileExistsError('Runner lock already exists. Verify rather than overwrite.')
    freeze = verify_v13(root)
    specs = _specs(root)
    if _test_exists(root, specs):
        raise AssertionError('V13 test data or outputs already exist: refuse retrospective runner lock')
    files = {path: hash_file(root/path) for path in RUNNER_SOURCES}
    lock = {
        'status':'V13_RUNNER_LOCKED_BEFORE_TEST_GENERATION',
        'scenario_plan_sha256':freeze['scenario_plan_sha256'],
        'frozen_bundle_sha256':hash_file(root/FROZEN_DIR/'freeze.json'),
        'runner_source_sha256':files,
        'planned_runs':480, 'planned_families':40,
        'primary_candidate':'histgb_condition__attenuate_0p5',
        'primary_cohort':'joint_shift',
        'primary_reference':'frozen_patchtst_v9',
        'within_model_reference':'histgb_condition',
        'model_names':list(MODELS),
        'analysis':'Two predeclared joint-shift comparisons; 2000 paired family resamples, seed 31',
    }
    _save_once(root/RUNNER_LOCK,json.dumps(lock,sort_keys=True,indent=2)+'\n')
    return lock


def verify_runner(root: Path) -> dict:
    root = Path(root).resolve()
    freeze = verify_v13(root)
    path = root/RUNNER_LOCK
    if not path.is_file():
        raise FileNotFoundError('Runner not sealed. Run: python scripts/run_v13_confirmation.py seal')
    lock = _read_json(path)
    if (lock.get('status') != 'V13_RUNNER_LOCKED_BEFORE_TEST_GENERATION'
            or lock['scenario_plan_sha256'] != EXPECTED_PLAN_SHA256
            or lock['scenario_plan_sha256'] != freeze['scenario_plan_sha256']
            or lock['frozen_bundle_sha256'] != hash_file(root/FROZEN_DIR/'freeze.json')
            or lock.get('model_names') != list(MODELS)):
        raise AssertionError('V13 locked runner protocol drift')
    for relative, expected in lock['runner_source_sha256'].items():
        if not (root/relative).is_file() or hash_file(root/relative) != expected:
            raise AssertionError(f'Locked runner source drift: {relative}')
    _specs(root)
    return lock


def _feature_trace(trace: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """V9 feature parity, including the known signaling delay (V12 fix)."""
    enriched = with_delay_feature(
        add_coherence_feature(annotate_observed_trace(trace, spec),
                              float(spec['coherence_time_s'])),
        float(spec['classical_delay_ms']))
    return enriched


def _manifest_expected(specs) -> pd.DataFrame:
    return pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])


def verify_manifest(manifest: pd.DataFrame, specs) -> None:
    """Fail closed if a trace path, run, or paired condition differs from plan."""
    expected = _manifest_expected(specs)
    required = set(expected.columns) | {'raw_csv','raw_metadata_json','n_bins',
                                       'total_delivered_pairs','simulator_version'}
    if not required.issubset(manifest.columns) or len(manifest) != len(specs) or manifest.run_id.duplicated().any():
        raise AssertionError('Invalid/incomplete V13 test manifest')
    for col in expected.columns:
        actual = manifest[col].to_numpy()
        planned = expected[col].to_numpy()
        if pd.api.types.is_numeric_dtype(expected[col]):
            equal = np.allclose(actual.astype(float),planned.astype(float),rtol=0,atol=1e-9)
        else:
            equal = np.array_equal(actual,planned)
        if not equal:
            raise AssertionError(f'V13 manifest differs from frozen plan: {col}')
    expected_paths=[(DATA_DIR/'features'/f'{s["run_id"]}.csv').as_posix() for s in specs]
    if manifest.raw_csv.astype(str).str.replace('\\','/',regex=False).tolist()!=expected_paths:
        raise AssertionError('Manifest paths differ from sealed plan')
    if not (manifest.n_bins.astype(int)==50).all() or (manifest.total_delivered_pairs<0).any():
        raise AssertionError('Unexpected simulation length or invalid delivery counts')
    raw_paths=[f'data/raw/{s["run_id"]}.json' for s in specs]
    if manifest.raw_metadata_json.to_list()!=raw_paths:
        raise AssertionError('Raw metadata paths differ from plan')
    if set(manifest.split) != {'test'}:
        raise AssertionError('V13 run split is not test-only')


def _trace_paths(manifest: pd.DataFrame) -> list[str]:
    return [x for r in manifest.itertuples(index=False) for x in (
        r.raw_csv, f'data/raw/{r.run_id}.csv', r.raw_metadata_json)]


def generate(root: Path, *, limit: int | None = None) -> dict:
    """Resumable sealed generation; `limit` is for dry-run infrastructure only.

    Never evaluate a subset. The final test manifest is written only after 480.
    """
    root=Path(root).resolve()
    verify_runner(root)
    specs=_specs(root)
    if limit is not None and (limit<1 or limit>len(specs)):
        raise ValueError('Invalid generate limit')
    selected=specs if limit is None else specs[:limit]
    rows=[]
    feature_dir=root/DATA_DIR/'features'
    progress=root/DATA_DIR/'manifest.partial.csv'
    # Reject an existing complete manifest unless all traces revalidate and match.
    for i,spec in enumerate(selected,1):
        trace, meta, cached = run_or_load(spec,root)
        feature = _feature_trace(trace,spec)
        dest=save_feature_trace(feature,spec,feature_dir)
        row=manifest_memory_row(spec,meta,dest,root)
        rows.append(row)
        progress.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(progress,index=False)
        if i==1 or i%12==0 or i==len(selected):
            print(f'  {i:3d}/{len(specs)} runs ready; seed={spec["seed"]}, '
                  f'pairs={meta["total_delivered_pairs"]}, cached={cached}',flush=True)
    if limit is not None:
        return {'completed_in_this_invocation':len(rows),'complete':False}
    frame=pd.DataFrame(rows)
    verify_manifest(frame,specs)
    manifest_path=root/DATA_DIR/'test_run_manifest.csv'
    payload=frame.to_csv(index=False)
    _save_once(manifest_path,payload)
    paths=[(DATA_DIR/'test_run_manifest.csv').as_posix(), *_trace_paths(frame)]
    digest = {rel:hash_file(root/rel) for rel in sorted(set(paths))}
    _save_once(root/DATA_DIR/'trace_files_sha256.json',json.dumps(digest,sort_keys=True,indent=2)+'\n')
    progress.unlink(missing_ok=True)
    return {'completed_in_this_invocation':len(rows),'complete':True,'trace_files':len(digest)}


def verify_traces(root: Path) -> pd.DataFrame:
    root=Path(root).resolve()
    verify_runner(root)
    path=root/DATA_DIR/'test_run_manifest.csv'
    digest_path=root/DATA_DIR/'trace_files_sha256.json'
    if not path.is_file() or not digest_path.is_file():
        raise FileNotFoundError('Full V13 manifest and trace hash ledger are required before evaluate')
    manifest=pd.read_csv(path)
    verify_manifest(manifest,_specs(root))
    entries=_read_json(digest_path)
    expected=set([(DATA_DIR/'test_run_manifest.csv').as_posix(),*_trace_paths(manifest)])
    if set(entries)!=expected:
        raise AssertionError('Unexpected/missing V13 trace file in integrity ledger')
    for relative,digest in entries.items():
        p=Path(relative)
        if p.is_absolute() or '..' in p.parts or not (root/p).is_file() or hash_file(root/p)!=digest:
            raise AssertionError(f'Missing or changed sealed V13 trace: {relative}')
    return manifest


def _model_predictions(root: Path, array: dict, schedule: np.ndarray,
                       scaler: dict, frozen: dict) -> tuple[dict,np.ndarray,np.ndarray]:
    """Load trusted frozen model bytes ONLY; no training/selection on V13 labels."""
    x=array['X']; artifacts=root/FROZEN_DIR/'artifacts'
    selection=feature_selection(SimpleNamespace(scaler=scaler),read_configuration(root,DEVELOPMENT_CONFIG))
    history, known, matrix=condition_inputs(x,schedule,selection)
    output={}
    for name in ('histgb_condition','lightgbm_condition','ridge_condition'):
        mdl=joblib.load(artifacts/f'{name}.joblib')  # local trusted checkpoint only
        if name=='ridge_condition':
            pred=mdl.predict(matrix)
        elif name=='lightgbm_condition':
            dataframe=pd.DataFrame(matrix)
            pred=np.column_stack([m.predict(dataframe) for m in mdl])
        else:
            pred=np.column_stack([m.predict(matrix) for m in mdl])
        output[name]=physical_counts(pred,scaler,schedule)
    config=read_configuration(root,DEVELOPMENT_CONFIG)['candidates']['patchtst_condition']
    setup={key:config[key] for key in ('patch_length','patch_stride','d_model',
                                       'n_heads','n_layers','d_ff','dropout')}
    net=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=5,n_future_features=7,**setup)
    mdl=CountForecastHead(net,scaler['target_mean'],scaler['target_std'],nonnegative=True)
    mdl.load_state_dict(torch.load(artifacts/'patchtst_condition.pt',map_location='cpu',weights_only=True),strict=True)
    output['patchtst_condition']=physical_counts(
        predict_feature_model(mdl,history,known,device=torch.device('cpu')),scaler,schedule)
    ref=read_configuration(root,'configs/coherence_v9.yaml')
    ref_history=tuple(scaler['input_columns'].index(n) for n in (
        *ref['forecasting']['history_features'],ref['forecasting']['coherence_feature']))
    net=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=len(ref_history),n_future_features=3,
                              **ref['model'])
    mdl=CountForecastHead(net,scaler['target_mean'],scaler['target_std'],nonnegative=True)
    mdl.load_state_dict(torch.load(artifacts/'coherence_aware.pt',map_location='cpu',weights_only=True),strict=True)
    output['frozen_patchtst_v9']=physical_counts(
        predict_feature_model(mdl,x[:,:,list(ref_history)],schedule,device=torch.device('cpu')),scaler,schedule)
    baseline=schedule_gated_average(x,schedule,scaler,
        target_channel=scaler['input_columns'].index(scaler['target_column']),
        active_fallback=float(frozen['train_only_cold_start_rate']),average_bins=4)
    output['schedule_gated_average']=physical_counts(baseline,scaler,schedule)
    bundle=joblib.load(artifacts/'risk_model_train_only.joblib')  # frozen trained OOF calibrator
    raw,cal=predict_zero_risk(bundle['risk_model'],bundle['train_oof_calibrator'],matrix)
    eligible=schedule[:,:,0].sum(axis=1)>=2
    for strength in (0.5,1.0):
        name=f'histgb_condition__attenuate_{str(strength).replace(".","p")}'
        output[name]=attenuation(output['histgb_condition'],cal,eligible,schedule[:,:,0]>.5,strength)
    if set(output)!=set(MODELS):
        raise AssertionError('Mismatch with sealed V13 model names')
    for name,forecast in output.items():
        if forecast.shape!=(len(x),5) or not np.isfinite(forecast).all() or (forecast < -1e-6).any():
            raise AssertionError(f'Invalid frozen prediction: {name}')
        if (np.abs(forecast[schedule[:,:,0]==0])>1e-6).any():
            raise AssertionError(f'Inactive forecast not zero: {name}')
    return output,raw,cal


def family_paired_comparison(scores: pd.DataFrame, *, candidate: str, reference: str,
                             cohort='joint_shift', samples=2000, seed=31) -> dict:
    """Bootstrap whole seed-defined families over all 12 paired conditions."""
    subset=scores.loc[scores.cohort==cohort]
    if subset.empty or subset[['run_id','model']].duplicated().any():
        raise ValueError('Missing cohort or duplicated run/model scores')
    pivot=subset.pivot(index=['seed','run_id'],columns='model',values='mae')
    if candidate not in pivot or reference not in pivot or pivot[[candidate,reference]].isna().any().any():
        raise ValueError('Incomplete paired test predictions')
    family=pivot.groupby(level='seed').mean()
    if len(family)<2 or (pivot.groupby(level='seed').size()!=12).any():
        raise ValueError('Expected 12 conditions per independent family')
    gain=(family[reference]-family[candidate]).to_numpy(dtype=float)
    rng=np.random.default_rng(seed)
    boot=np.mean(gain[rng.integers(len(gain),size=(samples,len(gain)))],axis=1)
    return {'candidate':candidate,'reference':reference,'cohort':cohort,
            'gain_mae':float(gain.mean()),'ci_lower_95':float(np.quantile(boot,.025)),
            'ci_upper_95':float(np.quantile(boot,.975)),
            'scenario_family_win_fraction':float(np.mean(gain>0)),
            'scenario_families':len(gain),'n_bootstrap':samples}


def evaluate(root: Path) -> dict:
    """One frozen evaluation only. No retraining, refitting or test-based tuning."""
    root=Path(root).resolve()
    if (root/RESULT_DIR).exists():
        raise FileExistsError('V13 test evaluation output already exists; never overwrite or rerun')
    manifest=verify_traces(root)
    frozen=verify_v13(root)
    scaler=_read_json(root/FROZEN_DIR/'artifacts'/'scaler.json')
    array,index=transform_v9_test(manifest,root,scaler)
    pilot=read_configuration(root,'configs/pilot.yaml')
    future=make_future_schedule(index,manifest,
        horizon=int(scaler['horizon_bins']),
        time_bin_ms=float(pilot['simulation']['time_bin_ms']),
        duration_ms=float(pilot['simulation']['duration_ms']))
    predictions,raw,cal=_model_predictions(root,array,future,scaler,frozen)
    truth=array['y']*float(scaler['target_std'])+float(scaler['target_mean'])
    scores=pd.concat((run_level_scores(truth,p,index,manifest,future,model=name)
                      for name,p in predictions.items()),ignore_index=True)
    scores['cohort']=scores.run_id.map(manifest.set_index('run_id').cohort)
    summary=summary_table(scores)
    by_cohort=pd.concat((summary_table(group).assign(cohort=cohort)
                         for cohort,group in scores.groupby('cohort')),ignore_index=True)
    paired=pd.DataFrame([
        family_paired_comparison(scores,candidate='histgb_condition__attenuate_0p5',
                                 reference=reference,cohort='joint_shift',samples=2000,seed=31)
        for reference in ('frozen_patchtst_v9','histgb_condition')])
    active=future[:,:,0]>.5
    eligible,zero_label=eligible_zero_target(truth,future,min_active_bins=2)
    risk_window=pd.DataFrame({'run_id':index.run_id,'seed':index.seed,
                              'cohort':index.run_id.map(manifest.set_index('run_id').cohort),
                              'forecast_origin_bin':index.forecast_origin_bin,
                              'eligible':eligible,
                              'zero_active_horizon':np.where(eligible,zero_label,np.nan),
                              'raw_p_zero':np.where(eligible,raw,np.nan),
                              'calibrated_p_zero':np.where(eligible,cal,np.nan)})
    per_risk=[]
    for rid,group in risk_window[risk_window.eligible].groupby('run_id',sort=False):
        y=group.zero_active_horizon.to_numpy(float)
        p=group.calibrated_p_zero.to_numpy(float)
        per_risk.append({'run_id':rid,'seed':int(group.seed.iloc[0]),
            'cohort':group.cohort.iloc[0], 'eligible_windows':len(group),
            'brier':float(np.mean((p-y)**2)),
            'sensitivity_at_0p5':float(np.mean(p[y==1]>=.5)) if (y==1).any() else np.nan,
            'false_alarm_at_0p5':float(np.mean(p[y==0]>=.5)) if (y==0).any() else np.nan})
    risk_runs=pd.DataFrame(per_risk)
    zero_runs=manifest.loc[manifest.total_delivered_pairs==0,['run_id','seed','cohort']].copy()
    no_pairs=[]
    for name,pred in predictions.items():
        for rid,positions in index.groupby('run_id',sort=False).indices.items():
            if rid not in set(zero_runs.run_id):
                continue
            indices=np.asarray(positions,dtype=int)
            values=pred[indices][active[indices]]
            if len(values):
                no_pairs.append({'model':name,'run_id':rid,
                    'fraction_active_predictions_gt_0p5':float(np.mean(values>.5)),
                    'mean_active_predicted_pairs':float(np.mean(values)),
                    'active_steps':len(values)})
    zero_table=pd.DataFrame(no_pairs)
    flat=[];horizon=[]
    for name, pred in predictions.items():
        for step in range(5):
            horizon.append({'model':name,'horizon_step':step+1,
                            'mae':float(np.mean(np.abs(pred[:,step]-truth[:,step])))})
        flat.append(pd.DataFrame({'model':name,
            'run_id':np.repeat(index.run_id.to_numpy(),5),
            'forecast_origin_bin':np.repeat(index.forecast_origin_bin.to_numpy(),5),
            'horizon_step':np.tile(np.arange(1,6),len(index)),
            'actual':truth.reshape(-1),'predicted':pred.reshape(-1),
            'scheduled_active':future[:,:,0].reshape(-1)}))
    outputs={
        'summary':summary,'by_cohort':by_cohort,'run_scores':scores,
        'predeclared_joint_shift_gains':paired,
        'zero_throughput_false_deliveries':zero_table,
        'risk_windows':risk_window,'risk_run_scores':risk_runs,
        'horizon_mae':pd.DataFrame(horizon),
        'predictions':pd.concat(flat,ignore_index=True),
    }
    meta={'status':'SINGLE_FROZEN_V13_EVALUATION','n_runs':len(manifest),
        'n_families':manifest.seed.nunique(), 'forecast_windows':len(index),
        'plan_sha256':EXPECTED_PLAN_SHA256,
        'runner_lock_sha256':hash_file(root/RUNNER_LOCK),
        'frozen_bundle_sha256':hash_file(root/FROZEN_DIR/'freeze.json'),
        'trace_hash_ledger_sha256':hash_file(root/DATA_DIR/'trace_files_sha256.json'),
        'selected_using':'V9 training/validation only; V13 labels never used in training',
        'limitations':['V12 exploration informed V13 settings','legacy V9 PatchTST has fewer input channels',
                       'overlapping windows are correlated; scenario family is the bootstrap unit'],
        'model_order':list(MODELS),
        'risk_model':'V9-train leave-one-family-out OOF-calibrated logistic; fixed .5 warning',
        'output_not_model_selection':'no additional tuning or evaluation-driven checkpoint selection'}
    staging_parent=root/RESULT_DIR.parent
    staging_parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v13_test_stage_',dir=staging_parent))
    try:
        for name,df in outputs.items():
            df.to_csv(stage/f'{name}.csv',index=False)
        (stage/'provenance.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        (stage/'sha256.json').write_text(json.dumps({p.name:hash_file(p) for p in stage.iterdir()},
                                           sort_keys=True,indent=2)+'\n',encoding='utf-8')
        stage.rename(root/RESULT_DIR)
    except Exception:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    return {'summary':summary,'paired':paired,'n_runs':len(manifest),'n_families':int(manifest.seed.nunique()),
            'results_directory':str(root/RESULT_DIR)}
