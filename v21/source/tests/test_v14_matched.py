"""Regression checks for V14-B matched-information DEVELOPMENT training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v14_matched import (
    CONFIG_PATH, EXPECTED_COLUMNS, MatchedData, validate_development_manifest,
    prepare_matched, validation_masks, paired_family_gains,
    score_development, develop, save_development,
)


def _mock_manifest():
    rows=[]
    for cohort,seed,split in [('train',101,'train'),
                              ('validation_in_range',201,'validation'),
                              ('validation_shift',301,'validation')]:
        for delay in (0.1,0.4):
            rows.append({'run_id':f'{cohort}_{delay}', 'seed':seed,'split':split,
                         'cohort':cohort,'raw_csv':f'data/v14_development/features/{cohort}_{delay}.csv',
                         'n_bins':50,'total_delivered_pairs':12,
                         'request_start_ms':90,'request_end_ms':210,
                         'classical_delay_ms':delay,'coherence_time_s':.003,
                         'request_memory_size':5,'quantum_link_length_km':1.5})
    return pd.DataFrame(rows)


def test_splits_reject_family_leakage():
    frame=_mock_manifest()
    validate_development_manifest(frame,strict=False)
    frame.loc[frame.cohort=='validation_shift','seed']=101
    with pytest.raises(AssertionError,match='overlap'):
        validate_development_manifest(frame,strict=False)


def test_splits_reject_test_and_missing_cohorts():
    frame=_mock_manifest()
    frame.loc[frame.cohort=='validation_shift','split']='test'
    with pytest.raises(AssertionError):
        validate_development_manifest(frame,strict=False)
    frame=_mock_manifest()
    frame=frame[frame.cohort!='validation_shift']
    with pytest.raises(AssertionError):
        validate_development_manifest(frame,strict=False)


def test_no_negative_or_bad_request_window():
    frame=_mock_manifest()
    frame.loc[0,'total_delivered_pairs']=-3
    with pytest.raises(AssertionError):
        validate_development_manifest(frame,strict=False)
    frame=_mock_manifest()
    frame.loc[0,'request_end_ms']=50
    with pytest.raises(AssertionError):
        validate_development_manifest(frame,strict=False)


def test_family_bootstrap_not_window_bootstrap():
    rows=[]
    for cohort in ('validation_in_range','validation_shift'):
        for seed in (21,22):
            for k in range(3):
                for model,mae in [('patchtst_condition',2.),('histgb_condition',1.0)]:
                    rows.append({'cohort':cohort,'seed':seed,'run_id':f'{cohort}_{seed}_{k}',
                                 'model':model,'mae':mae})
    gains=paired_family_gains(pd.DataFrame(rows),base='patchtst_condition',
                              comparison='histgb_condition',n_boot=200,seed=31)
    assert len(gains)==2
    assert (gains.family_count==2).all()
    assert (gains.mean_run_mae_gain==1.).all()
    assert (gains.family_win_fraction==1.).all()
    assert (gains.ci_lower_95==1.).all()


def _v9_fixture(root):
    # Genuine V9 feature traces are used ONLY as synthetic split/inference fixtures.
    # These are never labeled as V14 evaluation results.
    folder=root/'data/processed/dataset_v9_coherence_aware'
    train=pd.read_csv(folder/'train_run_manifest.csv')
    validation=pd.read_csv(folder/'validation_run_manifest.csv')
    choices=[(train,14000,'train','train'),
             (train,14002,'validation','validation_in_range'),
             (validation,15000,'validation','validation_shift')]
    rows=[]
    for frame,seed,split,cohort in choices:
        row=frame.loc[frame.seed==seed].iloc[[0]].copy()
        row['split']=split;row['cohort']=cohort
        rows.append(row)
    return pd.concat(rows,ignore_index=True)


def test_V9_fixture_leakage_and_equal_information():
    root=Path(__file__).resolve().parents[1]
    data=prepare_matched(root,_v9_fixture(root),strict=False)
    assert set(data.arrays)=={'train','validation'}
    assert data.arrays['train']['X'].shape[1:] == (16,len(EXPECTED_COLUMNS))
    assert data.arrays['validation']['y'].shape[1] == 5
    assert data.scaler['fit_split']=='train'
    assert np.isfinite(data.arrays['train']['X']).all()
    masks=validation_masks(data)
    assert masks['validation_in_range'].sum()==30
    assert masks['validation_shift'].sum()==30
    assert not (masks['validation_in_range']&masks['validation_shift']).any()
    assert (data.indexes['validation'].first_target_bin==data.indexes['validation'].forecast_origin_bin+1).all()
    # schedule is available at time of origin, not observed from future labels.
    assert np.array_equal(np.unique(data.future['validation'][:,:,0]),np.array([0.,1.]))


def test_quick_training_smoke_with_V9_fixture(tmp_path):
    root=Path(__file__).resolve().parents[1]
    data=prepare_matched(root,_v9_fixture(root),strict=False)
    result=develop(data,quick=True)
    assert set(result['by_cohort'].cohort)=={'validation_in_range','validation_shift'}
    assert set(result['by_cohort'].model)=={
        'ridge_condition','histgb_condition','lightgbm_condition',
        'patchtst_condition','schedule_gated_average'}
    assert (result['run_scores'].n_forecast_windows==30).all()
    assert np.isfinite(result['by_cohort'].mean_run_mae).all()
    assert (result['predictions'].predicted>=0).all()
    assert (np.abs(result['predictions'].loc[result['predictions'].scheduled_active==0,'predicted'])<1e-6).all()
    assert result['best_epoch'] in (1,2)


def test_matched_model_input_parity_and_static_consistency():
    from simshift_q.benchmarks.v13 import feature_selection, condition_inputs
    from simshift_q.benchmarks.v14_matched import load_configuration
    root=Path(__file__).resolve().parents[1]
    data=prepare_matched(root,_v9_fixture(root),strict=False)
    selection=feature_selection(data,load_configuration(root))
    history,future,tabular=condition_inputs(data.arrays['train']['X'],data.future['train'],selection)
    assert history.shape==(30,16,5)
    assert future.shape==(30,5,7)
    assert tabular.shape==(30,16*5+5*3+4)
    altered=data.arrays['train']['X'].copy()
    altered[0,0,selection['static_ix'][0]]+=.5
    with pytest.raises(AssertionError,match='Configuration'):
        condition_inputs(altered,data.future['train'],selection)


def test_score_rejects_inactive_positive_forecasts():
    root=Path(__file__).resolve().parents[1]
    data=prepare_matched(root,_v9_fixture(root),strict=False)
    pred=np.zeros_like(data.arrays['validation']['y'],dtype=np.float32)
    inactive=np.argwhere(data.future['validation'][:,:,0]==0)
    assert len(inactive)
    i,j=inactive[0];pred[i,j]=1.
    with pytest.raises(AssertionError,match='inactive'):
        score_development(data,{'bad':pred})


def test_result_writer_refuses_overwrite(tmp_path):
    import shutil
    from simshift_q.benchmarks.v14_matched import OUT_DIR
    root=Path(__file__).resolve().parents[1]
    data=prepare_matched(root,_v9_fixture(root),strict=False)
    result=develop(data,quick=True)
    for rel in (CONFIG_PATH,Path('src/simshift_q/benchmarks/v14_matched.py')):
        dest=tmp_path/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/rel,dest)
    for rel in ('data/v14_development/trace_files_sha256.json',
                'results/benchmarks/v14_generation_lock/lock.json'):
        dest=tmp_path/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text('{"fixture": true}',encoding='utf-8')
    result_dir=save_development(tmp_path,result,quick=True)
    assert (result_dir/'by_cohort.csv').exists()
    assert (result_dir/'patchtst_learning_curve.csv').exists()
    assert (result_dir/'models/patchtst_condition.pt').exists()
    assert (result_dir/'models/lightgbm_condition.joblib').exists()
    assert (result_dir/'REPORT.md').is_file()
    assert (result_dir/'provenance.json').is_file()
    with pytest.raises(FileExistsError):
        save_development(tmp_path,result,quick=True)
