"""V14-A2: version-locked SeQUeNCe DEVELOPMENT dataset generation.

V14 data are TRAIN / VALIDATION only. V13 test evidence is never loaded here.
All new artifacts live in V14-specific paths. No model training or test scoring.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13_confirmation import _feature_trace, verify_runner
from simshift_q.benchmarks.v14_audit import draft_plan, preflight, PLAN_CONFIG
from simshift_q.data.expansion import save_feature_trace
from simshift_q.data.memory_v6 import manifest_memory_row
from simshift_q.simulation.batch_runner import run_or_load
from simshift_q.simulation.trace_export import validate_trace

EXPECTED_PLAN_SHA256 = '64ecc84229b8506a1ecf639b97531c331f04ac453bc7c607839a9f385b6e9a24'
DATA_DIR = Path('data/v14_development')
REPORT_DIR = Path('results/benchmarks/v14_development_data')
LOCK_FILE = Path('results/benchmarks/v14_generation_lock/lock.json')
COHORTS = ('train', 'validation_in_range', 'validation_shift')
COUNTS = {'train': 576, 'validation_in_range': 96, 'validation_shift': 96}
# Lock code AND the simulator/feature-generator semantics, not only the YAML plan.
LOCKED_SOURCES = (
    str(PLAN_CONFIG), 'configs/pilot.yaml',
    'src/simshift_q/benchmarks/v14_audit.py',
    'src/simshift_q/benchmarks/v14_generation.py',
    'scripts/run_v14_data.py', 'docs/V14A2_DATA_GENERATION_PROTOCOL.md',
    'src/simshift_q/benchmarks/v12.py',
    'src/simshift_q/benchmarks/v13_confirmation.py',
    'src/simshift_q/simulation/batch_runner.py',
    'src/simshift_q/simulation/sequence_runner.py',
    'src/simshift_q/simulation/trace_export.py',
    'src/simshift_q/data/expansion.py',
    'src/simshift_q/data/coherence_v9.py',
    'src/simshift_q/data/robustness.py',
    'src/simshift_q/data/memory_v6.py',
)


def _json_load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _save_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise FileExistsError(f'Protected V14 data/lock differs: {path}')
        return
    with path.open('x', encoding='utf-8') as handle:
        handle.write(content)


def _plan(root: Path) -> tuple[list[dict], pd.DataFrame, str]:
    # draft_plan is outcome-blind. Use the *same* seeded settings and original
    # digest algorithm used in V14-A, including the simulator config per run.
    planned, digest, _ = draft_plan(root)
    if digest != EXPECTED_PLAN_SHA256:
        raise AssertionError('V14 plan changed. Do not regenerate or update the digest.')
    if len(planned) != 768 or planned.seed.nunique() != 64:
        raise AssertionError('V14 development plan is not 768 runs / 64 families')
    if planned.groupby('cohort').size().to_dict() != COUNTS:
        raise AssertionError('V14 cohort sizes changed')
    # Rebuild specs without a separate random sampling implementation.
    from simshift_q.benchmarks.v14_audit import _balanced_family_settings
    from simshift_q.benchmarks.v12 import _build_cohort_specs
    import yaml
    cfg = yaml.safe_load((root/PLAN_CONFIG).read_text(encoding='utf-8'))
    base = yaml.safe_load((root/cfg['base_config']).read_text(encoding='utf-8'))
    specs = []
    for cohort, group in cfg['cohorts'].items():
        items = _build_cohort_specs(base, cfg['experiment_prefix'], cohort, group,
                                  list(map(float,group['signaling_delays_ms'])),
                                  list(map(float,group['coherence_times_s'])))
        balanced = _balanced_family_settings(group)
        for spec in items:
            spec['split'] = group['split']
            link, memory, start, end = balanced[spec['seed']]
            spec.update(quantum_link_length_km=link, request_memory_size=memory,
                        request_start_ms=start, request_end_ms=end)
            spec['config']['simulation'].update(quantum_link_length_km=link,
                request_memory_size=memory, request_start_ms=start, request_end_ms=end)
        specs.extend(items)
    # Must compare every planned field; unexpected dictionary-key drift fails shut.
    recovered = pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])
    pd.testing.assert_frame_equal(recovered.reset_index(drop=True),
                                  planned.reset_index(drop=True),
                                  check_dtype=True, check_exact=True)
    return specs, planned, digest


def _run_data_exists(root: Path, specs: list[dict]) -> bool:
    if (root/DATA_DIR).exists() or (root/REPORT_DIR).exists():
        return True
    raw = root/'data/raw'
    return any((raw/f'{s["run_id"]}.csv').exists() or
               (raw/f'{s["run_id"]}.json').exists() for s in specs)


def seal(root: Path) -> dict:
    """Seal development-data plan and generator before any V14 outcomes exist."""
    root = Path(root).resolve()
    if (root/LOCK_FILE).exists():
        raise FileExistsError('V14 generation is already sealed; use verify, not seal')
    historical = verify_runner(root)
    specs, _, digest = _plan(root)
    if _run_data_exists(root, specs):
        raise AssertionError('V14 traces/outputs already exist; cannot retroactively seal')
    audit = preflight(root)
    if audit['v14']['plan_sha256'] != digest:
        raise AssertionError('V14 audit differs from planned scenarios')
    lock = {
        'status': 'V14_DEV_DATA_GENERATOR_LOCKED_BEFORE_DATA_GENERATION',
        'dataset_role': 'TRAIN_AND_VALIDATION_ONLY_NOT_A_TEST',
        'scenario_plan_sha256': digest,
        'v13_runner_lock_sha256': hash_file(root/'results/benchmarks/v13_runner_lock/runner_lock.json'),
        'v13_freeze_sha256': hash_file(root/'results/benchmarks/v13_frozen/freeze.json'),
        'planned_runs': len(specs), 'independent_families': 64,
        'cohort_runs': COUNTS, 'expected_bins_per_run': 50,
        'source_sha256': {p:hash_file(root/p) for p in LOCKED_SOURCES},
    }
    _save_once(root/LOCK_FILE, json.dumps(lock, sort_keys=True, indent=2)+'\n')
    return lock


def verify(root: Path) -> dict:
    root = Path(root).resolve()
    verify_runner(root)
    path=root/LOCK_FILE
    if not path.is_file():
        raise FileNotFoundError('V14 generator not sealed. Run seal before generate')
    lock=_json_load(path)
    if lock.get('status') != 'V14_DEV_DATA_GENERATOR_LOCKED_BEFORE_DATA_GENERATION' or \
        lock.get('dataset_role') != 'TRAIN_AND_VALIDATION_ONLY_NOT_A_TEST' or \
        lock.get('scenario_plan_sha256') != EXPECTED_PLAN_SHA256 or \
        lock.get('cohort_runs') != COUNTS or lock.get('planned_runs') != 768 or \
        lock.get('independent_families') != 64 or \
        lock.get('v13_runner_lock_sha256') != hash_file(root/'results/benchmarks/v13_runner_lock/runner_lock.json') or \
        lock.get('v13_freeze_sha256') != hash_file(root/'results/benchmarks/v13_frozen/freeze.json'):
        raise AssertionError('V14 generation lock/provenance differs')
    if set(lock.get('source_sha256',{})) != set(LOCKED_SOURCES):
        raise AssertionError('V14 generation source list differs')
    for relative, digest in lock['source_sha256'].items():
        path=root/relative
        if not path.is_file() or hash_file(path) != digest:
            raise AssertionError(f'V14 generator/source modified after sealing: {relative}')
    _plan(root)
    return lock


def _expected_manifest(specs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])


def check_manifest(frame: pd.DataFrame, specs: list[dict]) -> None:
    """Reject split leakage, missing runs, changed configs, paths, or trace lengths."""
    expected = _expected_manifest(specs)
    if len(frame)!=768 or frame.run_id.duplicated().any():
        raise AssertionError('V14 dataset incomplete or duplicated')
    if not set(expected).issubset(frame) or not {'raw_csv','raw_metadata_json',
            'n_bins','total_delivered_pairs','simulator_version'}.issubset(frame):
        raise AssertionError('V14 manifest lacks expected columns')
    for col in expected.columns:
        left=frame[col].to_numpy()
        right=expected[col].to_numpy()
        if pd.api.types.is_numeric_dtype(expected[col]):
            if not np.isfinite(pd.to_numeric(frame[col],errors='coerce')).all() or \
               not np.allclose(left.astype(float),right.astype(float),rtol=0,atol=1e-9):
                raise AssertionError(f'V14 manifest changed planned metadata: {col}')
        elif not np.array_equal(left,right):
            raise AssertionError(f'V14 manifest changed planned metadata: {col}')
    if set(frame.split) != {'train','validation'} or \
       set(frame.cohort) != set(COHORTS) or \
       frame.groupby('cohort').size().to_dict() != COUNTS or \
       not (frame.n_bins.astype(int)==50).all() or \
       frame.total_delivered_pairs.isna().any() or \
       (frame.total_delivered_pairs.astype(float)<0).any():
        raise AssertionError('Unexpected split/length/targets in V14 manifest')
    if frame.raw_csv.astype(str).str.replace('\\','/',regex=False).to_list() != [
       (DATA_DIR/'features'/f'{s["run_id"]}.csv').as_posix() for s in specs]:
        raise AssertionError('V14 derived trace paths differ from plan')
    if frame.raw_metadata_json.to_list() != [f'data/raw/{s["run_id"]}.json' for s in specs]:
        raise AssertionError('V14 raw metadata paths differ from plan')
    groups={c:set(frame.loc[frame.cohort==c,'seed']) for c in COHORTS}
    if any(groups[a]&groups[b] for a,b in
           (('train','validation_in_range'),('train','validation_shift'),
            ('validation_in_range','validation_shift'))):
        raise AssertionError('Scenario-family seed leakage between V14 cohorts')


def _manifest_path(cohort: str) -> Path:
    return DATA_DIR / f'{cohort}_run_manifest.csv'


def _files_to_hash(specs: list[dict]) -> list[str]:
    rel=[_manifest_path(c).as_posix() for c in COHORTS]
    for spec in specs:
        name=spec['run_id']
        rel.extend((f'data/raw/{name}.csv',f'data/raw/{name}.json',
                    (DATA_DIR/'features'/f'{name}.csv').as_posix()))
    return sorted(set(rel))


def generate(root: Path, *, limit: int | None = None) -> dict:
    """Generate/resume V14 DEVELOPMENT traces; commit manifests only when complete."""
    root = Path(root).resolve()
    verify(root)
    specs,_,_= _plan(root)
    if limit is not None and (limit<1 or limit>=768):
        raise ValueError('Optional limit must be 1..767; omit for full dataset')
    ledger_path=root/DATA_DIR/'trace_files_sha256.json'
    if ledger_path.is_file():
        if limit is not None:
            raise FileExistsError('Dataset already completed; do not partially regenerate')
        verify_traces(root)
        return {'completed_in_this_invocation':0,'complete':True,'trace_files':2307,
                'message':'Already generated; read-only verification succeeded'}
    selected=specs if limit is None else specs[:limit]
    feature_dir=root/DATA_DIR/'features'
    progress=root/DATA_DIR/'manifest.partial.csv'
    rows=[]
    for i,spec in enumerate(selected,1):
        trace,meta,cached=run_or_load(spec,root)
        derived=_feature_trace(trace,spec)
        dest=save_feature_trace(derived,spec,feature_dir)
        row=manifest_memory_row(spec,meta,dest,root)
        rows.append(row)
        progress.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(progress,index=False)
        if i==1 or i%12==0 or i==len(selected):
            print(f'  {i:3d}/768 V14 development runs; cohort={spec["cohort"]}; '
                  f'seed={spec["seed"]}; delivered={meta["total_delivered_pairs"]}; cached={cached}',flush=True)
    if limit is not None:
        return {'completed_in_this_invocation':len(rows),'complete':False,
                'message':'PARTIAL development infrastructure run; no manifests or models finalized'}
    frame=pd.DataFrame(rows)
    check_manifest(frame,specs)
    for cohort in COHORTS:
        cohort_data=frame.loc[frame.cohort==cohort].copy()
        _save_once(root/_manifest_path(cohort),cohort_data.to_csv(index=False))
    digest={p:hash_file(root/p) for p in _files_to_hash(specs)}
    _save_once(ledger_path,json.dumps(digest,sort_keys=True,indent=2)+'\n')
    progress.unlink(missing_ok=True)
    return {'completed_in_this_invocation':768,'complete':True,
            'trace_files':len(digest)}


def verify_traces(root: Path) -> pd.DataFrame:
    """Integrity-check all 768 traces and 3 split manifests before model fitting."""
    root=Path(root).resolve()
    verify(root)
    specs,_,_= _plan(root)
    ledger_path=root/DATA_DIR/'trace_files_sha256.json'
    if not ledger_path.is_file():
        raise FileNotFoundError('No completed V14 development trace ledger')
    ledger=_json_load(ledger_path)
    paths=_files_to_hash(specs)
    if set(ledger)!=set(paths):
        raise AssertionError('Incomplete/extra files in V14 trace hash ledger')
    for relative in paths:
        path=root/relative
        if not path.is_file() or hash_file(path)!=ledger[relative]:
            raise AssertionError(f'V14 trace artifact changed: {relative}')
    frame=pd.concat([pd.read_csv(root/_manifest_path(cohort)) for cohort in COHORTS],
                    ignore_index=True)
    check_manifest(frame,specs)
    for spec,row in zip(specs,frame.itertuples(index=False)):
        meta=_json_load(root/row.raw_metadata_json)
        if meta.get('run_id')!=spec['run_id'] or meta.get('config')!=spec['config'] or \
           int(meta.get('time_bin_count',-1))!=50 or \
           int(meta.get('total_delivered_pairs',-1))!=int(row.total_delivered_pairs):
            raise AssertionError(f'V14 raw metadata changed: {spec["run_id"]}')
        raw=pd.read_csv(root/'data/raw'/f'{spec["run_id"]}.csv')
        validate_trace(raw,expected_bins=50)
        if int(raw.new_delivered_pairs.sum())!=int(row.total_delivered_pairs):
            raise AssertionError(f'V14 delivery count differs from trace: {spec["run_id"]}')
        features=pd.read_csv(root/row.raw_csv)
        if len(features)!=50 or not {'classical_delay_ms_known','log10_coherence_ms_known',
                    'scheduled_request_active','new_delivered_pairs'}.issubset(features):
            raise AssertionError(f'V14 model features incomplete: {spec["run_id"]}')
        if not np.allclose(features.classical_delay_ms_known,spec['classical_delay_ms'],rtol=0,atol=1e-8) or \
           not np.allclose(features.log10_coherence_ms_known,
                           np.log10(1000.0*spec['coherence_time_s']),rtol=0,atol=1e-5) or \
           not np.array_equal(features.new_delivered_pairs.to_numpy(),raw.new_delivered_pairs.to_numpy()):
            raise AssertionError(f'V14 features/labels inconsistent: {spec["run_id"]}')
    return frame


def data_report(root: Path) -> tuple[pd.DataFrame, Path]:
    """Generate descriptive cohort-level data QA only: NO model training/scoring."""
    root=Path(root).resolve()
    frame=verify_traces(root)
    stats=frame.groupby('cohort',sort=False).agg(
        runs=('run_id','size'),families=('seed','nunique'),
        zero_runs=('total_delivered_pairs',lambda x:int((x==0).sum())),
        mean_delivered_pairs=('total_delivered_pairs','mean'),
        median_delivered_pairs=('total_delivered_pairs','median'),
    ).reset_index()
    stats['fraction_zero']=stats.zero_runs/stats.runs
    _save_once(root/REPORT_DIR/'cohort_quality.csv',stats.to_csv(index=False))
    report=[
        '# V14-A2 — Expanded DEVELOPMENT dataset quality', '',
        'Status: SeQUeNCe development-data provenance verified. NOT a test. No models fitted.', '',
        f'Plan SHA256: `{EXPECTED_PLAN_SHA256}`', '',
        '48 independent train families, 8 in-range validation, 8 shifted validation; 12 paired runs each.',
        'Only V14 development metadata and outcome counts are summarized; no V12/V13 labels used.', '',
        '| Cohort | Runs | Families | Zero runs | Mean pairs | Median pairs | Zero fraction |',
        '|---|---:|---:|---:|---:|---:|---:|',
        *[f'| {r.cohort} | {r.runs} | {r.families} | {r.zero_runs} | '
          f'{r.mean_delivered_pairs:.4f} | {r.median_delivered_pairs:.4f} | '
          f'{r.fraction_zero:.4f} |' for r in stats.itertuples(index=False)], '',
        'Train-only preprocessing and family-level validation are required in V14-B.',
        'V14-C ablations should separate history, scheduling, and known configuration.',
        'A new independent held-out test must be separately specified and frozen after selection.', '',
    ]
    _save_once(root/REPORT_DIR/'REPORT.md','\n'.join(report))
    return stats,root/REPORT_DIR/'REPORT.md'
