"""V12 predeclared OOD benchmark, frozen V9 models, and paired run statistics.

V12 test outcomes never enter training, hyperparameter selection or feature scaling.
No model should be changed once a V12 freeze bundle is created.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from simshift_q.benchmarks.v02 import (
    load_v9_development, physical_counts, run_level_scores, summary_table,
    tabular_features,
)
from simshift_q.data.coherence_v9 import add_coherence_feature
from simshift_q.data.coherence_windows_v9 import transform_v9_test
from simshift_q.data.expansion import _delay_token, annotate_observed_trace, save_feature_trace
from simshift_q.data.memory_v6 import manifest_memory_row, memory_token
from simshift_q.evaluation.v2_experiment import (
    make_future_schedule, schedule_gated_average, train_active_mean_rate,
)
from simshift_q.simulation.batch_runner import run_or_load

BUNDLE_DIR = Path('results/benchmarks/v12_frozen')
TEST_DIR = Path('data/processed/dataset_v12_ood')
OUT_DIR = Path('results/benchmarks/v12_ood_test')
MODEL_NAMES = ('ridge', 'histgb', 'lightgbm', 'frozen_patchtst_v9',
               'schedule_gated_average')
V9_CHECKPOINT = Path('results/checkpoints/coherence_aware_v9_seed31_20261030T161143Z/coherence_aware.pt')
V9_SCALER = Path('data/processed/dataset_v9_coherence_aware/scaler.json')
TRAIN_MANIFEST = Path('data/processed/dataset_v9_coherence_aware/train_run_manifest.csv')
SOURCE_FILES = ('src/simshift_q/benchmarks/v02.py',
                'src/simshift_q/benchmarks/v12.py',
                'src/simshift_q/data/coherence_windows_v9.py',
                'src/simshift_q/data/expansion.py',
                'src/simshift_q/simulation/sequence_runner.py',
                'src/simshift_q/models/feature_patchtst.py',
                'src/simshift_q/models/feature_training.py',
                'src/simshift_q/models/physical_v4.py',
                'src/simshift_q/evaluation/v2_experiment.py',
                'scripts/run_v12_ood.py')


def hash_file(path: Path) -> str:
    dig = sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            dig.update(chunk)
    return dig.hexdigest()


def load_config(root: Path) -> dict:
    cfg = yaml.safe_load((Path(root)/'configs/v12_ood.yaml').read_text(encoding='utf-8'))
    if int(cfg['forecasting']['history_bins']) != 16 or int(cfg['forecasting']['horizon_bins']) != 5:
        raise ValueError('V12 forecast dimensions must remain locked at 16 -> 5')
    return cfg


def _positive_unique(values, label):
    values = list(map(float, values))
    if not values or len(set(values)) != len(values) or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError(f'Invalid or duplicate {label}')
    return values


def _build_cohort_specs(base: dict, prefix: str, cohort: str, group: dict,
                        delays: list[float], coherence: list[float], *, smoke=False) -> list[dict]:
    windows = [(int(start), int(end)) for start in group['request_start_ms']
               for end in group['request_end_ms']
               if int(end)-int(start) >= int(group['min_request_duration_ms'])]
    sizes = list(map(int, group['request_memory_size']))
    links = list(map(float, group['quantum_link_length_km']))
    if not windows or not sizes or not links or min(sizes) <= 0 or min(links) <= 0:
        raise ValueError(f'Invalid scenario parameters for {cohort}')
    if max(sizes) > min(base['simulation']['memory_sizes'].values()):
        raise ValueError('Requested memory exceeds smallest simulated router capacity')
    output = []
    first = int(group['first_seed'])
    n = int(group['n_scenarios'])
    if n <= 0:
        raise ValueError('n_scenarios must be positive')
    for seed in range(first, first+n):
        rng = np.random.default_rng(int(group.get('design_seed', 20261204)) + seed)
        start, end = windows[int(rng.integers(len(windows)))]
        size = sizes[int(rng.integers(len(sizes)))]
        link = links[int(rng.integers(len(links)))]
        for delay in delays:
            for lifetime in coherence:
                # Filename token calculations require exact 1-microsecond resolution.
                experiment = f'{prefix}_{cohort}_{_delay_token(delay)}_{memory_token(lifetime)}'
                simcfg = deepcopy(base)
                simcfg['experiment_name'] = experiment
                simcfg['random_seed'] = seed
                simcfg['simulation'].update(dict(
                    classical_delay_ms=delay, coherence_time_s=lifetime,
                    request_start_ms=start, request_end_ms=end,
                    request_memory_size=size, quantum_link_length_km=link,
                    audit_expirations=True))
                output.append(dict(run_id=f'{experiment}_seed{seed}',
                    scenario_id=f'{cohort}_seed{seed}', seed=seed,
                    split='smoke' if smoke else 'test', cohort=cohort,
                    regime='long_memory_control' if lifetime == 10.0 else 'coherence_shift',
                    classical_delay_ms=delay, coherence_time_s=lifetime,
                    request_start_ms=start, request_end_ms=end,
                    request_memory_size=size, quantum_link_length_km=link,
                    config=simcfg))
    return output


def make_v12_specs(root: Path, *, smoke=False, prohibited_seeds=()) -> list[dict]:
    root = Path(root)
    cfg = load_config(root)
    base = yaml.safe_load((root / cfg['base_config']).read_text(encoding='utf-8'))
    if smoke:
        sm = cfg['smoke']
        specs = _build_cohort_specs(base, cfg['experiment_prefix']+'_smoke',
            'smoke', sm, _positive_unique(sm['signaling_delays_ms'],'smoke delays'),
            _positive_unique(sm['coherence_times_s'],'smoke coherence'), smoke=True)
        return specs
    delays = _positive_unique(cfg['conditions']['signaling_delays_ms'], 'delays')
    coherence = _positive_unique(cfg['conditions']['coherence_times_s'], 'coherence')
    training = yaml.safe_load((root/cfg['training_config']).read_text(encoding='utf-8'))
    train_delay = set(map(float, training['splits']['train']['signaling_delays_ms']))
    train_coh = set(map(float, training['splits']['train']['coherence_times_s']))
    if not (set(delays) - train_delay) or not (set(coherence) - train_coh) or max(delays) <= max(train_delay):
        raise AssertionError('V12 must contain unseen delay/coherence and delay extrapolation')
    specs = []
    for cohort, group in cfg['cohorts'].items():
        specs += _build_cohort_specs(base, cfg['experiment_prefix'], cohort, group,
                                    delays, coherence)
    audit_v12_specs(specs, cfg, prohibited_seeds=prohibited_seeds)
    return specs


def audit_v12_specs(specs: list[dict], cfg: dict, *, prohibited_seeds=()):
    if not specs:
        raise AssertionError('Empty V12 plan')
    frame = pd.DataFrame([{k: v for k, v in s.items() if k != 'config'} for s in specs])
    if frame.run_id.duplicated().any() or set(frame.split) != {'test'}:
        raise AssertionError('Non-unique or non-test V12 scenarios')
    seeds = set(map(int,frame.seed))
    if seeds & set(map(int,prohibited_seeds)):
        raise AssertionError('V12 seed collides with historical experiment')
    expected_conditions = {(float(d),float(c)) for d in cfg['conditions']['signaling_delays_ms']
                           for c in cfg['conditions']['coherence_times_s']}
    expected_seeds = set()
    for cohort, group in cfg['cohorts'].items():
        a = int(group['first_seed']); n = int(group['n_scenarios'])
        family = set(range(a,a+n))
        if expected_seeds & family:
            raise AssertionError('V12 cohorts share scenario seeds')
        expected_seeds |= family
        g = frame.loc[frame.cohort == cohort]
        if set(g.seed) != family:
            raise AssertionError(f'Missing seeds from {cohort}')
        for seed, part in g.groupby('seed'):
            observed = set(zip(part.classical_delay_ms,part.coherence_time_s))
            if len(part) != len(expected_conditions) or observed != expected_conditions:
                raise AssertionError(f'Incomplete paired conditions in {cohort} seed {seed}')
            for key in ('scenario_id','request_start_ms','request_end_ms',
                        'request_memory_size','quantum_link_length_km'):
                if part[key].nunique() != 1:
                    raise AssertionError(f'Paired scenario changed {key} for seed {seed}')
    if seeds != expected_seeds or set(frame.cohort) != set(cfg['cohorts']):
        raise AssertionError('Missing or extra cohort/seed')
    return frame


def historic_seeds(root: Path) -> set[int]:
    """Reject reuse of seeds found in any archived run manifest, not model outputs."""
    result = set()
    folder = Path(root)/'data/processed'
    for path in folder.glob('**/*manifest.csv'):
        if 'dataset_v12_ood' in path.parts:
            continue
        cols = pd.read_csv(path, usecols=lambda c: c == 'seed')
        if 'seed' in cols:
            result.update(map(int,cols['seed'].dropna()))
    return result


def plan_digest(specs: list[dict]) -> str:
    # Stable spec ordering, including exact simulator configuration.
    payload = json.dumps(specs, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(payload.encode('utf-8')).hexdigest()


def _write_new(path: Path, text: str):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        f.write(text)


def _source_hashes(root: Path) -> dict[str,str]:
    return {rel:hash_file(root/rel) for rel in SOURCE_FILES}


def verify_bundle(root: Path) -> dict:
    root = Path(root)
    folder = root/BUNDLE_DIR
    lock = folder/'freeze.json'
    if not lock.exists():
        raise FileNotFoundError('Freeze models first: python scripts/run_v12_ood.py freeze')
    obj = json.loads(lock.read_text(encoding='utf-8'))
    files = obj['hashes']
    for rel, digest in files.items():
        if not (root/rel).exists() or hash_file(root/rel) != digest:
            raise AssertionError(f'V12 freeze changed or missing: {rel}')
    if _source_hashes(root) != obj['source_sha256']:
        raise AssertionError('Frozen V12 source code changed; create a NEW evaluation protocol instead')
    specs = make_v12_specs(root,prohibited_seeds=historic_seeds(root))
    if plan_digest(specs) != obj['plan_sha256']:
        raise AssertionError('Frozen V12 scenario grid changed')
    return obj


def freeze_models(root: Path) -> dict:
    """Train V12 competitors ONLY from V9 training windows, then seal all hashes."""
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor
    root = Path(root).resolve()
    folder = root/BUNDLE_DIR
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'V12 freeze already exists: {folder}; refusing to overwrite')
    specs = make_v12_specs(root,prohibited_seeds=historic_seeds(root))
    if any((root/'data/raw'/f'{spec["run_id"]}.csv').exists() for spec in specs):
        raise AssertionError('V12 test simulations already exist; freeze must precede test generation')
    data = load_v9_development(root)
    X = tabular_features(data.arrays['train']['X'],data.future['train'],data.history_channels)
    y = data.arrays['train']['y']
    folder.mkdir(parents=True,exist_ok=True)
    models = {}
    ridge = Ridge(alpha=10.0)
    ridge.fit(X,y)
    models['ridge']=ridge
    models['histgb']=[]
    for h in range(y.shape[1]):
        reg = HistGradientBoostingRegressor(max_iter=120,learning_rate=0.055,
            max_leaf_nodes=15,min_samples_leaf=24,l2_regularization=5.0,
            early_stopping=False,random_state=31)
        reg.fit(X,y[:,h])
        models['histgb'].append(reg)
    try:
        from lightgbm import LGBMRegressor
    except ImportError as e:
        raise ImportError('Install requirements-benchmarks.txt first') from e
    models['lightgbm']=[]
    train_frame=pd.DataFrame(X)
    for h in range(y.shape[1]):
        reg=LGBMRegressor(n_estimators=150,learning_rate=0.04,max_depth=-1,
            num_leaves=15,min_child_samples=30,reg_lambda=5.0,n_jobs=2,
            random_state=31,verbosity=-1,deterministic=True,force_col_wise=True)
        reg.fit(train_frame,np.ascontiguousarray(y[:,h]))
        models['lightgbm'].append(reg)
    hashes = {}
    for name, model in models.items():
        rel=(BUNDLE_DIR/f'{name}.joblib').as_posix()
        joblib.dump(model,root/rel,compress=3)
        hashes[rel]=hash_file(root/rel)
    for rel in ('configs/v12_ood.yaml','configs/pilot.yaml','configs/coherence_v9.yaml',
                V9_SCALER.as_posix(),TRAIN_MANIFEST.as_posix(),V9_CHECKPOINT.as_posix()):
        hashes[rel]=hash_file(root/rel)
    # Lock every raw V9 training trace without embedding any V9 target in this file.
    for trace in data.manifests['train'].raw_csv:
        hashes[str(trace).replace('\\','/')]=hash_file(root/trace)
    print(f'Frozen models fitted using {len(y)} windows from '
          f'{len(data.manifests["train"])} V9 training runs only')
    snapshot={
        'experiment':'V12 locked OOD comparison',
        'status':'FROZEN_BEFORE_V12_TEST_GENERATION',
        'training':'V9 training-only for classical models; archived V9 selected PatchTST',
        'selected_using':'V9 development validation; no V12 conditions inspected',
        'training_scenario_seeds':sorted(map(int,data.manifests['train'].seed.unique())),
        'models':list(MODEL_NAMES),
        'training_windows':len(y),
        'history_channels':list(data.history_channels),
        'active_fallback_train_only':train_active_mean_rate(data.manifests['train'],root),
        'plan_sha256':plan_digest(specs),
        'source_sha256':_source_hashes(root),
        'hashes':hashes,
        'tool_versions':{n:version(n) for n in ('scikit-learn','lightgbm','numpy','pandas','torch')},
        'hyperparameters':{
            'ridge':'alpha=10',
            'histgb':'5 horizons; max_iter=120, learning_rate=.055, leaves=15, min_samples_leaf=24, L2=5',
            'lightgbm':'5 horizons; n_estimators=150, learning_rate=.04, leaves=15, min_child_samples=30, L2=5',
            'patchtst':'frozen coherence_aware_v9 checkpoint, no retraining',
            'moving_average':'4 trailing bins, V9 train-active fallback, schedule-gated',
        },
    }
    _write_new(folder/'test_plan.json',json.dumps(specs,indent=2,sort_keys=True))
    plan_rel=(BUNDLE_DIR/'test_plan.json').as_posix()
    hashes[plan_rel]=hash_file(root/plan_rel)
    _write_new(folder/'freeze.json',json.dumps(snapshot,indent=2,sort_keys=True))
    verify_bundle(root)
    return snapshot


def _trace_manifest(root: Path, specs: list[dict], *, smoke: bool = False) -> pd.DataFrame:
    """Resume by reusing validated raw traces; never replace disagreement."""
    root = Path(root).resolve()
    rows=[]
    feature_dir=root/TEST_DIR/'features' if not smoke else root/'data/processed/dataset_v12_smoke/features'
    progress=root/TEST_DIR/'manifest.partial.csv'
    if smoke:
        print('SMOKE ONLY: these seeds will never enter V12 evaluation')
    for i,spec in enumerate(specs, 1):
        trace,meta,reused=run_or_load(spec,root)
        enriched=add_coherence_feature(
            annotate_observed_trace(trace,spec),spec['coherence_time_s'])
        dest=save_feature_trace(enriched,spec,feature_dir)
        row=manifest_memory_row(spec,meta,dest,root)
        rows.append(row)
        if not smoke:
            progress.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(rows).to_csv(progress,index=False)
        if i==1 or i%12==0 or i==len(specs):
            print(f'  {i:3d}/{len(specs)} traces ready; latest seed={spec["seed"]}, '
                  f'pairs={meta["total_delivered_pairs"]}, cached={reused}',flush=True)
    frame=pd.DataFrame(rows)
    if not smoke:
        verify_manifest(frame,specs)
        saved=root/TEST_DIR/'test_run_manifest.csv'
        if saved.exists():
            prior=pd.read_csv(saved)
            pd.testing.assert_frame_equal(prior,frame,check_dtype=False,check_like=False)
        else:
            saved.parent.mkdir(parents=True,exist_ok=True)
            # Do not silently overwrite a frozen test manifest.
            with saved.open('x',encoding='utf-8',newline='') as fh:
                frame.to_csv(fh,index=False)
        progress.unlink(missing_ok=True)
    return frame


def generate_v12(root: Path, *, smoke=False) -> pd.DataFrame:
    root=Path(root).resolve()
    if smoke:
        return _trace_manifest(root,make_v12_specs(root,smoke=True),smoke=True)
    verify_bundle(root)
    return _trace_manifest(root,make_v12_specs(root,prohibited_seeds=historic_seeds(root)))


def verify_manifest(manifest: pd.DataFrame, specs: list[dict]):
    required=['run_id','seed','cohort','scenario_id','split','classical_delay_ms',
              'coherence_time_s','request_start_ms','request_end_ms',
              'request_memory_size','quantum_link_length_km','raw_csv',
              'total_delivered_pairs','n_bins']
    if not set(required).issubset(manifest.columns):
        raise AssertionError('V12 manifest missing required fields')
    if manifest.run_id.duplicated().any() or len(manifest)!=len(specs):
        raise AssertionError('Incomplete/duplicate test manifest')
    expected=pd.DataFrame([{k:v for k,v in item.items() if k!='config'} for item in specs])
    if not np.array_equal(manifest['run_id'].to_numpy(), expected['run_id'].to_numpy()):
        raise AssertionError('V12 manifest does not match frozen plan: run_id')
    for field in ('seed','cohort','scenario_id','split','classical_delay_ms',
                  'coherence_time_s','request_start_ms','request_end_ms',
                  'request_memory_size','quantum_link_length_km'):
        a=manifest[field].to_numpy()
        b=expected[field].to_numpy()
        if not np.array_equal(a,b):
            raise AssertionError(f'V12 test manifest does not match frozen plan: {field}')
    expected_paths=['data/processed/dataset_v12_ood/features/'+s['run_id']+'.csv' for s in specs]
    actual_paths=manifest.raw_csv.astype(str).str.replace('\\','/',regex=False).to_list()
    if actual_paths != expected_paths:
        raise AssertionError('Unexpected V12 trace paths (possible stale/mixed dataset)')
    if not (manifest.n_bins.astype(int)==50).all():
        raise AssertionError('Unexpected V12 duration or bin count')
    if set(manifest.split)!={'test'} or (manifest.total_delivered_pairs<0).any():
        raise AssertionError('Invalid V12 split or throughput')


def _frozen_predictions(root: Path, lock: dict, array: dict, future: np.ndarray,
                        scaler: dict, *, config: dict, train_manifest: pd.DataFrame) -> dict:
    import joblib
    import torch
    from simshift_q.models.feature_patchtst import FeatureFusionPatchTST
    from simshift_q.models.physical_v4 import CountForecastHead
    from simshift_q.models.feature_training import predict_feature_model

    X = array['X']
    channels=tuple(lock['history_channels'])
    matrix=tabular_features(X,future,channels)
    out={}
    for name in ('ridge','histgb','lightgbm'):
        model=joblib.load(root/BUNDLE_DIR/f'{name}.joblib') # trusted local bundle only
        if name=='ridge':
            pred=model.predict(matrix)
        elif name=='lightgbm':
            frame=pd.DataFrame(matrix)
            pred=np.column_stack([reg.predict(frame) for reg in model])
        else:
            pred=np.column_stack([reg.predict(matrix) for reg in model])
        out[name]=physical_counts(pred,scaler,future)
    base=FeatureFusionPatchTST(
        lookback=int(scaler['lookback_bins']),horizon=int(scaler['horizon_bins']),
        n_channels=len(channels),n_future_features=3,**config['model'])
    model=CountForecastHead(base,scaler['target_mean'],scaler['target_std'],nonnegative=True)
    model.load_state_dict(torch.load(root/V9_CHECKPOINT,map_location='cpu',weights_only=True),strict=True)
    pred=predict_feature_model(model,X[:,:,list(channels)],future,device=torch.device('cpu'))
    out['frozen_patchtst_v9']=physical_counts(pred,scaler,future)
    target_channel=scaler['input_columns'].index(scaler['target_column'])
    fallback=float(lock['active_fallback_train_only'])
    pred=schedule_gated_average(X,future,scaler,
        target_channel=target_channel,active_fallback=fallback,average_bins=4)
    out['schedule_gated_average']=physical_counts(pred,scaler,future)
    if set(out)!=set(MODEL_NAMES):
        raise AssertionError('Missing frozen model')
    return out


def paired_seed_bootstrap(scores: pd.DataFrame, *, reference='frozen_patchtst_v9',
                          iterations=2000, seed=31) -> pd.DataFrame:
    """Resample whole scenario families within cohort; never overlapping windows."""
    required={'run_id','seed','cohort','model','mae'}
    if not required.issubset(scores):
        raise ValueError('Missing paired result columns')
    pv=scores.pivot(index=['cohort','seed','run_id'],columns='model',values='mae')
    if reference not in pv or pv.isna().any().any():
        raise ValueError('Missing model predictions on a complete paired run')
    # Equal weight per seed-defined family, retaining all condition pairs.
    family=pv.groupby(level=['cohort','seed'],sort=True).mean()
    rng=np.random.default_rng(seed)
    rows=[]
    for name in family.columns:
        if name==reference:
            continue
        diff=family[reference] - family[name]
        groups=[v.to_numpy(float) for _,v in diff.groupby(level='cohort')]
        if not groups or any(len(g)<2 for g in groups):
            raise ValueError('Need at least two independent families per cohort')
        trials=np.empty(iterations,float)
        for j in range(iterations):
            trials[j]=np.mean(np.concatenate([g[rng.integers(len(g),size=len(g))]
                                                for g in groups]))
        rows.append({'candidate':name,'reference':reference,
            'gain_mae':float(diff.mean()),
            'ci_lower_95':float(np.quantile(trials,0.025)),
            'ci_upper_95':float(np.quantile(trials,0.975)),
            'scenario_family_win_fraction':float((diff>0).mean()),
            'scenario_families':int(len(diff)),
            'n_bootstrap':int(iterations)})
    return pd.DataFrame(rows).sort_values('gain_mae',ascending=False)


def evaluate_v12(root: Path) -> dict[str,pd.DataFrame]:
    root=Path(root).resolve()
    lock=verify_bundle(root)
    cfg=load_config(root)
    specs=make_v12_specs(root,prohibited_seeds=historic_seeds(root))
    manifest_path=root/TEST_DIR/'test_run_manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError('Full V12 test manifest missing; run generate first')
    manifest=pd.read_csv(manifest_path)
    verify_manifest(manifest,specs)
    for row in manifest.itertuples(index=False):
        if not (root/row.raw_csv).is_file():
            raise FileNotFoundError(f'Missing simulation trace: {row.raw_csv}')
    scaler=json.loads((root/V9_SCALER).read_text(encoding='utf-8'))
    arr,index=transform_v9_test(manifest,root,scaler)
    pilot=yaml.safe_load((root/cfg['base_config']).read_text(encoding='utf-8'))
    V=make_future_schedule(index,manifest,horizon=int(scaler['horizon_bins']),
        time_bin_ms=float(pilot['simulation']['time_bin_ms']),
        duration_ms=float(pilot['simulation']['duration_ms']))
    training_config=yaml.safe_load((root/cfg['training_config']).read_text(encoding='utf-8'))
    pred=_frozen_predictions(root,lock,arr,V,scaler,config=training_config,
        train_manifest=pd.DataFrame())
    actual=arr['y']*float(scaler['target_std'])+float(scaler['target_mean'])
    scores=pd.concat([run_level_scores(actual,output,index,manifest,V,model=name)
        for name,output in pred.items()],ignore_index=True)
    # Assign predeclared cohort once per run; no model-specific labels.
    cohorts=manifest.set_index('run_id').cohort
    scores['cohort']=scores.run_id.map(cohorts)
    summary=summary_table(scores)
    by_cohort=pd.concat([summary_table(part).assign(cohort=cohort)
                        for cohort,part in scores.groupby('cohort')],ignore_index=True)
    pair=paired_seed_bootstrap(scores,iterations=int(cfg['statistics']['bootstrap_repetitions']),
                                seed=int(cfg['statistics']['bootstrap_seed']))
    # Full steps preserve a reproducible audit trail of source predictions.
    flat=[]
    for name,forecast in pred.items():
        flat.append(pd.DataFrame(dict(
            model=name,run_id=np.repeat(index.run_id.to_numpy(),actual.shape[1]),
            forecast_origin_bin=np.repeat(index.forecast_origin_bin.to_numpy(),actual.shape[1]),
            horizon_step=np.tile(np.arange(1,actual.shape[1]+1),len(actual)),
            actual=actual.reshape(-1),predicted=forecast.reshape(-1),
            scheduled_active=V[:,:,0].reshape(-1))))
    output=root/OUT_DIR
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'V12 scores already exist: {output}. No silent test reruns/overwrites')
    output.mkdir(parents=True,exist_ok=True)
    result={'summary':summary,'by_cohort':by_cohort,'run_scores':scores,
            'paired_gains':pair,'predictions':pd.concat(flat,ignore_index=True)}
    for key,table in result.items():
        table.to_csv(output/f'{key}.csv',index=False)
    provenance={
        'status':'single_predeclared_test_evaluation',
        'not_sota_leaderboard':'No Chronos/TimesFM/TFT baselines included',
        'freeze_plan_sha256':lock['plan_sha256'],
        'freeze_file_sha256':hash_file(root/BUNDLE_DIR/'freeze.json'),
        'test_manifest_sha256':hash_file(manifest_path),
        'n_runs':len(manifest),'n_scenario_families':int(manifest.seed.nunique()),
        'n_windows':len(index),'models':list(pred),
        'model_selection':'V9 development validation only; no V12 tuning permitted',
        'bootstrap_unit':'seed-defined scenario family; stratified by predeclared cohort',
        'model_artifact_warning':'joblib and PyTorch checkpoints must be trusted before loading',
    }
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    return result
