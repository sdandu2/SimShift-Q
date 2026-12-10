"""V13-D prospective evaluation freeze; does not generate or score test data.

Seal V9-trained candidate checkpoints, risk calibrator, data normalizer,
predeclared model choices, simulator scenario plan, source and data provenance.
All operations are offline, output-only, and fail closed on drift or existing
V13 test traces. The model-evaluation runner is a separate future milestone.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import tempfile

import yaml

from simshift_q.benchmarks.v02 import load_v9_development
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import (
    AUDIT_DIR, DEV_DIR, TEST_DRAFT_CONFIG, build_confirmation_plan,
)
from simshift_q.benchmarks.v13_reliability import OUTPUT_DIR as RELIABILITY_DIR
from simshift_q.evaluation.v2_experiment import train_active_mean_rate

FROZEN_DIR = Path('results/benchmarks/v13_frozen')
PROTOCOL = Path('configs/v13_frozen_protocol.yaml')
V9_CHECKPOINT = Path('results/checkpoints/coherence_aware_v9_seed31_20261030T161143Z/coherence_aware.pt')
V9_SCALER = Path('data/processed/dataset_v9_coherence_aware/scaler.json')
SOURCE_FILES = (
    'src/simshift_q/benchmarks/v02.py',
    'src/simshift_q/benchmarks/v12.py',
    'src/simshift_q/benchmarks/v13.py',
    'src/simshift_q/benchmarks/v13_reliability.py',
    'src/simshift_q/benchmarks/v13_freeze.py',
    'src/simshift_q/data/preprocessing.py',
    'src/simshift_q/data/coherence_windows_v9.py',
    'src/simshift_q/data/coherence_v9.py',
    'src/simshift_q/data/expansion.py',
    'src/simshift_q/simulation/sequence_runner.py',
    'src/simshift_q/simulation/batch_runner.py',
    'src/simshift_q/models/feature_patchtst.py',
    'src/simshift_q/models/feature_training.py',
    'src/simshift_q/models/physical_v4.py',
    'src/simshift_q/evaluation/v2_experiment.py',
    'scripts/run_v13.py',
    'scripts/run_v13_reliability.py',
    'scripts/freeze_v13.py',
    'configs/pilot.yaml',
    'configs/coherence_v9.yaml',
    'configs/v13_development.yaml',
    'configs/v13_reliability.yaml',
    'configs/v13_confirmation_draft.yaml',
    'configs/v13_frozen_protocol.yaml',
)
MODEL_FILES = (
    f'{DEV_DIR}/models/histgb_condition.joblib',
    f'{DEV_DIR}/models/lightgbm_condition.joblib',
    f'{DEV_DIR}/models/ridge_condition.joblib',
    f'{DEV_DIR}/models/patchtst_condition.pt',
    f'{RELIABILITY_DIR}/risk_model_train_only.joblib',
    str(V9_CHECKPOINT),
    str(V9_SCALER),
)
OUTPUT_FILES = (
    f'{AUDIT_DIR}/training_audit.json',
    f'{AUDIT_DIR}/confirmation_plan.json',
    f'{AUDIT_DIR}/planned_scenarios.csv',
    f'{DEV_DIR}/provenance.json',
    f'{DEV_DIR}/summary.csv',
    f'{DEV_DIR}/sha256.json',
    f'{RELIABILITY_DIR}/provenance.json',
    f'{RELIABILITY_DIR}/summary.csv',
    f'{RELIABILITY_DIR}/sha256.json',
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _check_digest_file(folder: Path) -> None:
    digests = _read_json(folder/'sha256.json')
    if not digests or not isinstance(digests, dict):
        raise AssertionError(f'Invalid archived digest ledger: {folder}')
    for rel, digest in digests.items():
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise AssertionError('Unsafe relative path in checksum ledger')
        p = folder / rel
        if not p.is_file() or hash_file(p) != digest:
            raise AssertionError(f'Changed archived V13 development artifact: {p}')


def _test_data_absent(root: Path, specs: list[dict]) -> None:
    # We do not inspect any V13 test outcomes, even if accidentally generated.
    # Existence is all that is checked; fail closed rather than analyzing them.
    if any((root/'data/raw'/f'{s["run_id"]}.csv').exists() for s in specs):
        raise AssertionError('V13 test traces already exist; cannot claim pre-test freeze')
    for rel in ('data/processed/dataset_v13_confirmation',
                'data/processed/dataset_v13_ood',
                'results/benchmarks/v13_confirmation_test',
                'results/benchmarks/v13_ood_test'):
        if (root/rel).exists():
            raise AssertionError(f'Potential V13 test outcome location exists: {rel}')


def preflight(root: Path) -> dict:
    """Revalidate archived development inputs and planned scenarios; no test results."""
    root = Path(root).resolve()
    cfg = yaml.safe_load((root/PROTOCOL).read_text(encoding='utf-8'))
    if (cfg['status'] != 'ready_for_freeze_no_v13_test_generated'
            or cfg['model_decisions']['primary'] != 'histgb_condition__attenuate_0p5'
            or cfg['model_decisions']['zero_risk']['primary_attenuation_strength'] != 0.5
            or cfg['model_decisions']['zero_risk']['reliability_sensitivity_strength'] != 1.0
            or cfg['model_decisions']['zero_risk']['eligibility_min_active_future_bins'] != 2
            or cfg['analysis']['primary_cohort'] != 'joint_shift'
            or int(cfg['analysis']['bootstrap_resamples']) != 2000):
        raise AssertionError('V13 frozen protocol does not match reviewed development decision')
    for rel in (*SOURCE_FILES, *MODEL_FILES, *OUTPUT_FILES):
        if not (root/rel).is_file():
            raise FileNotFoundError(f'Missing frozen input: {rel}')
    for rel in (DEV_DIR, RELIABILITY_DIR):
        _check_digest_file(root/rel)
    audit = _read_json(root/AUDIT_DIR/'training_audit.json')
    for rel, digest in audit['input_sha256'].items():
        if hash_file(root/rel) != digest:
            raise AssertionError(f'Historical V9 audit input drift: {rel}')
    dev = _read_json(root/DEV_DIR/'provenance.json')
    if dev.get('quick_smoke') or dev.get('v13_test_plan_sha256') != audit['test_plan_sha256']:
        raise AssertionError('The full V13 development models or test design do not match the audit')
    risk = _read_json(root/RELIABILITY_DIR/'provenance.json')
    if risk.get('development_run_count') != 24 or risk.get('base_prediction_sha256') != hash_file(root/DEV_DIR/'predictions.csv'):
        raise AssertionError('V13 risk fit does not match full V13 development')
    for rel, digest in risk['source_hashes'].items():
        if hash_file(root/rel) != digest:
            raise AssertionError(f'Risk model source changed: {rel}')
    plan = _read_json(root/AUDIT_DIR/'confirmation_plan.json')
    specs, plan_sha = build_confirmation_plan(root)
    if (plan_sha != plan['test_plan_sha256'] or plan_sha != audit['test_plan_sha256']
            or len(specs) != 480 or len({x['seed'] for x in specs}) != 40):
        raise AssertionError('Unfrozen scenario grid is inconsistent')
    _test_data_absent(root, specs)
    return {'plan_sha256':plan_sha,
            'n_runs':480,'n_families':40,
            'n_joint_shift':240, 'n_parameter_shift':240,
            'candidate':cfg['model_decisions']['primary']}


def freeze_v13(root: Path) -> dict:
    """Create frozen bundle once; refuses to overwrite or inspect V13 tests."""
    root = Path(root).resolve()
    dest = root/FROZEN_DIR
    if dest.exists():
        raise FileExistsError(f'Freeze directory exists; refuse to overwrite: {dest}')
    info = preflight(root)
    data = load_v9_development(root)
    cold_start_rate = float(train_active_mean_rate(data.manifests['train'], root))
    if not (0 <= cold_start_rate < 100000):
        raise AssertionError('Nonfinite or invalid training-only baseline rate')
    versions = {}
    for pkg in ('numpy','pandas','scikit-learn','lightgbm','torch','joblib','simshift-q'):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = 'not installed'
    stage_parent = dest.parent
    stage_parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.v13_freeze_stage_',dir=stage_parent))
    try:
        for rel in MODEL_FILES:
            path = staging/'artifacts'/Path(rel).name
            if path.exists():
                raise AssertionError('Ambiguous model artifact basename')
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/rel,path)
        artifact_digests = {p.relative_to(staging).as_posix():hash_file(p)
                            for p in sorted((staging/'artifacts').iterdir()) if p.is_file()}
        source_digests={rel:hash_file(root/rel) for rel in SOURCE_FILES}
        original_digests={rel:hash_file(root/rel) for rel in (*MODEL_FILES,*OUTPUT_FILES)}
        selection = yaml.safe_load((root/PROTOCOL).read_text(encoding='utf-8'))
        lock = {
            'status':'FROZEN_BEFORE_V13_TESTS',
            'not_a_test_result':True,
            'selection':selection,
            'scenario_plan_sha256':info['plan_sha256'],
            'scenario_count':480,'scenario_family_count':40,
            'train_only_cold_start_rate':cold_start_rate,
            'source_sha256':source_digests,
            'original_artifacts_sha256':original_digests,
            'bundle_artifacts_sha256':artifact_digests,
            'software_versions':versions,
            'warning':'Code for prospective V13 generation/evaluation is a FUTURE stage: lock that code separately before generating test data.',
        }
        (staging/'freeze.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        staging.rename(dest)
        return lock
    except Exception:
        shutil.rmtree(staging,ignore_errors=True)
        raise


def verify_v13(root: Path) -> dict:
    root=Path(root).resolve()
    path=root/FROZEN_DIR/'freeze.json'
    if not path.is_file():
        raise FileNotFoundError('V13 has not been frozen; run python scripts/freeze_v13.py freeze')
    lock=_read_json(path)
    if lock.get('status') != 'FROZEN_BEFORE_V13_TESTS':
        raise AssertionError('Invalid V13 freeze status')
    for rel, digest in lock['source_sha256'].items():
        if not (root/rel).is_file() or hash_file(root/rel) != digest:
            raise AssertionError(f'Frozen V13 source drift: {rel}')
    for rel,digest in lock['original_artifacts_sha256'].items():
        if not (root/rel).is_file() or hash_file(root/rel) != digest:
            raise AssertionError(f'Frozen V13 original artifact drift: {rel}')
    for rel,digest in lock['bundle_artifacts_sha256'].items():
        if not (root/FROZEN_DIR/rel).is_file() or hash_file(root/FROZEN_DIR/rel) != digest:
            raise AssertionError(f'Frozen V13 checkpoint copy drift: {rel}')
    specs, plan_sha = build_confirmation_plan(root)
    if plan_sha != lock['scenario_plan_sha256'] or len(specs) != lock['scenario_count']:
        raise AssertionError('Frozen V13 scenario plan drift')
    return lock
