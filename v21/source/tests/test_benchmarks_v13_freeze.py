"""V13-D tests: fail closed on archive/source drift, test existence and reruns."""
from pathlib import Path
import shutil
import json

import pytest

from simshift_q.benchmarks.v13_freeze import (
    PROTOCOL, _check_digest_file, _test_data_absent,
    preflight, freeze_v13, verify_v13, FROZEN_DIR,
)


def test_fixed_policy_metadata():
    import yaml
    config = yaml.safe_load((Path(__file__).resolve().parents[1]/PROTOCOL).read_text())
    assert config['model_decisions']['primary'] == 'histgb_condition__attenuate_0p5'
    assert config['analysis']['primary_cohort'] == 'joint_shift'
    assert config['analysis']['bootstrap_resamples'] == 2000
    assert config['model_decisions']['zero_risk']['primary_attenuation_strength'] == 0.5
    assert config['model_decisions']['zero_risk']['reliability_sensitivity_strength'] == 1.0


def test_refuses_present_test_outcome(tmp_path):
    path = tmp_path/'data'/'raw'/'future_test.csv'
    path.parent.mkdir(parents=True)
    path.write_text('secret,outcomes\n1,2\n', encoding='utf-8')
    with pytest.raises(AssertionError,match='already exist'):
        _test_data_absent(tmp_path,[{'run_id':'future_test'}])


def test_refuses_modified_digest(tmp_path):
    folder = tmp_path/'archive'
    folder.mkdir()
    (folder/'data.csv').write_text('original',encoding='utf-8')
    from simshift_q.benchmarks.v12 import hash_file
    (folder/'sha256.json').write_text(json.dumps({'data.csv':hash_file(folder/'data.csv')}))
    _check_digest_file(folder)
    (folder/'data.csv').write_text('changed',encoding='utf-8')
    with pytest.raises(AssertionError,match='Changed archived'):
        _check_digest_file(folder)


def test_refuses_outside_digest_path(tmp_path):
    folder=tmp_path/'archive'
    folder.mkdir()
    (folder/'sha256.json').write_text(json.dumps({'../outside':'a'}))
    with pytest.raises(AssertionError,match='Unsafe'):
        _check_digest_file(folder)


def _ignore_v13_runtime_for_refreeze(project_root: Path):
    """Build an unfrozen temporary fixture without touching real research artifacts.

    The live project intentionally contains a sealed V13-D bundle and, later,
    V13-E generated traces. An end-to-end *freeze creation* test must not copy
    these runtime outputs into its synthetic clean-room project.
    """
    project_root = project_root.resolve()

    def ignored(directory, children):
        relative = Path(directory).resolve().relative_to(project_root)
        skipped = {'__pycache__', '.pytest_cache', '.git', '.venv', 'venv'}
        if relative == Path('results/benchmarks'):
            skipped |= {'v13_frozen', 'v13_runner_lock',
                        'v13_confirmation_test', 'v13_ood_test'}
        elif relative == Path('data'):
            skipped |= {'v13_confirmation'}
        elif relative == Path('data/processed'):
            skipped |= {'dataset_v13_confirmation', 'dataset_v13_ood'}
        elif relative == Path('data/raw'):
            skipped |= {name for name in children
                        if name.startswith('n3_v13_confirmation_')}
        return skipped.intersection(children)

    return ignored


def test_full_freeze_end_to_end(tmp_path):
    original=Path(__file__).resolve().parents[1]
    # Preserve all historical V9 development inputs, but do not import an
    # already completed freeze or future V13 test traces into the fixture.
    # The actual project is never modified by this test.
    dest=tmp_path/'repo'
    shutil.copytree(original,dest,ignore=_ignore_v13_runtime_for_refreeze(original))
    info=preflight(dest)
    assert info['n_runs']==480 and info['n_families']==40
    lock=freeze_v13(dest)
    assert len(lock['bundle_artifacts_sha256'])==7
    assert verify_v13(dest)['scenario_plan_sha256']==info['plan_sha256']
    with pytest.raises(FileExistsError,match='refuse to overwrite'):
        freeze_v13(dest)
    # Alter only copy, and check fail-closed behavior.
    filename = dest/'configs'/'v13_frozen_protocol.yaml'
    filename.write_text(filename.read_text()+'\n# corrupted\n')
    with pytest.raises(AssertionError,match='source drift'):
        verify_v13(dest)
