"""V14-C regression tests; V9 fixtures are used only as synthetic code smoke data."""
from __future__ import annotations
import json
from pathlib import Path, PureWindowsPath, PurePosixPath
import shutil
import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v14_ablations import (
    VARIANTS,PATCH_VARIANTS,CLASSICAL,ModelInputs,ablate_features,
    read_ablation_config,make_inputs,paired_removal_effects,
    paired_architecture_effects,develop_ablations,save_ablation_results,
)
from simshift_q.benchmarks.v14_matched import prepare_matched
from simshift_q.benchmarks.v13 import feature_selection,condition_inputs


def _fixture(root):
    folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv')
    v=pd.read_csv(folder/'validation_run_manifest.csv')
    frames=[]
    for source,seed,split,cohort in ((t,14000,'train','train'),
                                     (t,14002,'validation','validation_in_range'),
                                     (v,15000,'validation','validation_shift')):
        picked=source.loc[source.seed==seed].iloc[[0]].copy()
        picked['split']=split; picked['cohort']=cohort; frames.append(picked)
    return prepare_matched(root,pd.concat(frames,ignore_index=True),strict=False)


def test_masked_groups_keep_schedule_and_training_normalization():
    rng=np.random.default_rng(31)
    h=rng.normal(size=(6,16,5)).astype('float32')
    f=rng.normal(size=(6,5,7)).astype('float32')
    f[:,:,3:]=f[:,0:1,3:]
    out={v:ablate_features(h,f,v) for v in VARIANTS}
    for group,values in out.items():
        assert values.history.shape==(6,16,5)
        assert values.future.shape==(6,5,7)
        assert values.matrix.shape==(6,99)
        assert np.array_equal(values.future[:,:,:3],f[:,:,:3])
    assert np.array_equal(out['full'].history,h)
    assert np.array_equal(out['full'].future,f)
    assert np.all(out['schedule_only'].history==0)
    assert np.all(out['schedule_only'].future[:,:,3:]==0)
    assert np.all(out['history_plus_schedule'].future[:,:,3:]==0)
    assert np.array_equal(out['history_plus_schedule'].history,h)
    assert np.all(out['configuration_plus_schedule'].history==0)
    assert np.array_equal(out['configuration_plus_schedule'].future[:,:,3:],f[:,:,3:])
    assert np.all(out['no_delivery_history'].history[:,:,[0,4]]==0)
    assert np.array_equal(out['no_delivery_history'].history[:,:,1:4],h[:,:,1:4])
    assert np.all(out['no_router_memory_history'].history[:,:,1:4]==0)
    assert np.array_equal(out['no_router_memory_history'].history[:,:,[0,4]],h[:,:,[0,4]])
    assert np.all(out['no_coherence_configuration'].future[:,:,4]==0)
    assert np.array_equal(out['no_coherence_configuration'].future[:,:,3],f[:,:,3])
    assert np.array_equal(out['no_coherence_configuration'].future[:,:,5:],f[:,:,5:])
    for variant,values in out.items():
        assert np.array_equal(values.matrix[:,80:95],f[:,:,:3].reshape(6,-1))
        assert np.array_equal(values.matrix[:,95:],values.future[:,0,3:])


def test_ablations_reject_invalid_input_and_unsteady_configuration():
    h=np.zeros((2,16,5),dtype='float32');f=np.zeros((2,5,7),dtype='float32')
    assert ablate_features(h,f,'full').matrix.shape==(2,99)
    with pytest.raises(ValueError):ablate_features(h,f,'not_selected')
    with pytest.raises(ValueError):ablate_features(h[:,:15],f,'full')
    f[1,2,3]=1
    with pytest.raises(AssertionError):ablate_features(h,f,'full')


def test_fixture_prepare_and_feature_interface_parity():
    root=Path(__file__).resolve().parents[1]
    data=_fixture(root)
    cfg,baseline=read_ablation_config(root)
    inputs=make_inputs(data)
    assert set(inputs)=={'train','validation'}
    assert tuple(cfg['variants'])==VARIANTS
    h,f,tab=condition_inputs(data.arrays['train']['X'],data.future['train'],
                              feature_selection(data,baseline))
    assert np.allclose(inputs['train']['full'].matrix,tab,rtol=0,atol=1e-6)
    assert np.isfinite(inputs['validation']['schedule_only'].matrix).all()


def test_family_bootstrap_does_not_resample_windows():
    rows=[]
    for cohort in ('validation_in_range','validation_shift'):
        for seed in (51,52):
            for j in range(3):
                for model,value in [('histgb_condition__full',1.),
                                    ('histgb_condition__history_plus_schedule',1.5),
                                    ('patchtst_condition__full',0.7),
                                    ('patchtst_condition__history_plus_schedule',1.2)]:
                    rows.append({'cohort':cohort,'seed':seed,'run_id':f'{cohort}_{seed}_{j}',
                                 'model':model,'mae':value})
    scores=pd.DataFrame(rows)
    removal=paired_removal_effects(scores,n_boot=200,seed=31)
    assert len(removal)==4
    assert np.allclose(removal.masked_minus_full_mae,.5)
    assert np.allclose(removal.ci_lower_95,.5)
    assert (removal.families==2).all()
    architecture=paired_architecture_effects(scores,n_boot=200,seed=31)
    assert len(architecture)==4
    assert np.allclose(architecture.histgb_minus_patchtst_mae,.3)
    assert (architecture.families==2).all()


def test_bootstrap_detects_missing_pair():
    rows=[]
    for c in ('validation_in_range','validation_shift'):
        for model in ('histgb_condition__full','histgb_condition__history_plus_schedule'):
            rows.append({'cohort':c,'seed':1,'run_id':f'{c}_a','model':model,'mae':1.})
    score=pd.DataFrame(rows)
    score=score[~((score.cohort=='validation_in_range') &
                  (score.model=='histgb_condition__history_plus_schedule'))]
    with pytest.raises(AssertionError):paired_removal_effects(score,n_boot=200,seed=31)


def test_quick_training_evaluates_both_dev_cohorts():
    root=Path(__file__).resolve().parents[1]
    result=develop_ablations(_fixture(root),quick=True)
    assert set(result['cohort'].cohort)=={'validation_in_range','validation_shift'}
    assert set(result['models'])=={
        f'{model}__{variant}' for model in (*CLASSICAL,'patchtst_condition')
        for variant in ('full','history_plus_schedule','configuration_plus_schedule')}
    assert (result['scores'].n_forecast_windows==30).all()
    assert (result['predictions'].predicted>=0).all()
    assert (result['predictions'].loc[result['predictions'].scheduled_active==0,'predicted'].abs()<1e-5).all()
    assert len(result['checkpoints'])==3
    assert set(result['architecture_effects'].variant)=={
        'full','history_plus_schedule','configuration_plus_schedule'}


def test_save_is_new_directory_only(tmp_path):
    root=Path(__file__).resolve().parents[1]
    result=develop_ablations(_fixture(root),quick=True)
    for path in ('configs/v14_matched_development.yaml',
                 'configs/v14_feature_ablations.yaml',
                 'src/simshift_q/benchmarks/v14_matched.py',
                 'src/simshift_q/benchmarks/v14_ablations.py'):
        dest=tmp_path/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
    for path in ('data/v14_development/trace_files_sha256.json',
                 'results/benchmarks/v14_generation_lock/lock.json'):
        dest=tmp_path/path;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps({'test_fixture':True}),encoding='utf-8')
    output=save_ablation_results(tmp_path,result)
    assert (output/'cohort.csv').is_file()
    assert (output/'removal_effects.csv').is_file()
    assert (output/'architecture_effects.csv').is_file()
    assert (output/'models/patchtst_condition__full.pt').exists()
    assert (output/'REPORT.md').exists()
    with pytest.raises(FileExistsError):save_ablation_results(tmp_path,result)


@pytest.mark.parametrize('path_type', [PureWindowsPath, PurePosixPath])
def test_baseline_config_path_is_platform_independent(monkeypatch, path_type):
    import simshift_q.benchmarks.v14_ablations as module
    root=Path(__file__).resolve().parents[1]
    monkeypatch.setattr(module, 'BASE_CONFIG', path_type('configs/v14_matched_development.yaml'))
    cfg,_=read_ablation_config(root)
    assert cfg['baseline_config']=='configs/v14_matched_development.yaml'


def test_baseline_config_path_still_rejects_wrong_file(monkeypatch):
    import simshift_q.benchmarks.v14_ablations as module
    root=Path(__file__).resolve().parents[1]
    monkeypatch.setattr(module, 'BASE_CONFIG', PureWindowsPath('configs/other.yaml'))
    with pytest.raises(AssertionError, match='protocol changed'):
        read_ablation_config(root)
