"""V12 read-only diagnostics tests; all fixture values are synthetic, not research findings."""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v12_diagnostics import (
    MODELS, REFERENCE, analyze_v12, load_v12_outputs, paired_family_intervals,
    select_forecast_examples, sha256_file, zero_delivery_diagnostics,
)


def fake_v12_archive(root:Path)->Path:
    root.mkdir(parents=True,exist_ok=True)
    output=root/'results/benchmarks/v12_ood_test'
    output.mkdir(parents=True,exist_ok=True)
    manifest_path=root/'data/processed/dataset_v12_ood/test_run_manifest.csv'
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    freeze=root/'results/benchmarks/v12_frozen/freeze.json'
    freeze.parent.mkdir(parents=True,exist_ok=True)
    freeze.write_text('{"frozen":"synthetic"}',encoding='utf-8')
    manifest=[];scores=[];pred=[]
    coef={'histgb':.78,'lightgbm':.81,'ridge':.9,REFERENCE:1.0,'schedule_gated_average':1.3}
    for co_i,cohort in enumerate(['parameter_shift','joint_shift']):
        for si in range(2):
            seed=25000+1000*co_i+si
            for ci,delay in enumerate([.15,.35]):
                run=f'{cohort}_{seed}_{ci}'
                zero=si==0
                manifest.append(dict(run_id=run,seed=seed,cohort=cohort,
                    classical_delay_ms=delay,coherence_time_s=.0025 if ci==0 else 10.0,
                    request_memory_size=3+co_i,quantum_link_length_km=1.0+co_i,
                    request_start_ms=70,request_end_ms=200,
                    total_delivered_pairs=0 if zero else 50))
                for model in MODELS:
                    errs=[];y=[];yp=[];active=[]
                    for origin in [16,17]:
                        for step in range(1,6):
                            scheduled=0 if step==5 else 1
                            actual=0 if zero or not scheduled else float(2+(step%2))
                            predicted=0 if not scheduled else (coef[model]*.2 if zero else
                                           float(actual+coef[model]*.6))
                            pred.append(dict(run_id=run,model=model,forecast_origin_bin=origin,
                                        horizon_step=step,actual=actual,predicted=predicted,
                                        scheduled_active=scheduled))
                            y.append(actual);yp.append(predicted);active.append(scheduled)
                    y=np.array(y);yp=np.array(yp);active=np.array(active,dtype=bool)
                    dif=yp-y
                    scores.append(dict(model=model,run_id=run,seed=seed,cohort=cohort,
                        classical_delay_ms=delay,coherence_time_s=.0025 if ci==0 else 10.,
                        total_delivered_pairs=0 if zero else 50,
                        throughput_regime='zero' if zero else 'functioning',
                        mae=float(abs(dif).mean()),active_mae=float(abs(dif[active]).mean()),
                        rmse=float(np.sqrt(np.mean(dif**2))),bias=float(dif.mean()),
                        n_forecast_windows=2))
    manifest=pd.DataFrame(manifest);manifest.to_csv(manifest_path,index=False)
    s=pd.DataFrame(scores);s.to_csv(output/'run_scores.csv',index=False)
    pd.DataFrame(pred).to_csv(output/'predictions.csv',index=False)
    summary=s.groupby('model',as_index=False).mae.mean().rename(columns={'mae':'mean_run_mae'})
    summary.to_csv(output/'summary.csv',index=False)
    by=s.groupby(['cohort','model'],as_index=False).mae.mean().rename(columns={'mae':'mean_run_mae'})
    by.to_csv(output/'by_cohort.csv',index=False)
    pd.DataFrame([dict(candidate='histgb',reference=REFERENCE,gain_mae=.1)]).to_csv(
        output/'paired_gains.csv',index=False)
    meta=dict(n_runs=len(manifest),n_scenario_families=manifest.seed.nunique(),
              test_manifest_sha256=sha256_file(manifest_path),
              freeze_file_sha256=sha256_file(freeze),freeze_plan_sha256='fixture-only')
    (output/'provenance.json').write_text(json.dumps(meta),encoding='utf-8')
    return output


def test_pipeline_writes_tables_figures_and_read_only_report(tmp_path):
    orig=fake_v12_archive(tmp_path/'repo')
    root=tmp_path/'repo'
    before={p.name:sha256_file(p) for p in orig.iterdir()}
    result=analyze_v12(root,n_bootstrap=100)
    after={p.name:sha256_file(p) for p in orig.iterdir()}
    assert before==after
    assert result['runs']==8
    assert result['families']==4
    assert result['charts']>=8
    out=result['directory']
    assert (out/'REPORT.md').exists()
    assert (out/'example_selection.csv').exists()
    assert len(list(out.glob('*.png')))>=8
    selection=pd.read_csv(out/'example_selection.csv')
    assert set(selection.throughput_regime)=={'zero','functioning'}
    assert len(selection)==4
    text=(out/'REPORT.md').read_text(encoding='utf-8')
    assert 'post-hoc' in text.lower()
    assert 'not' in text.lower()
    with pytest.raises(FileExistsError,match='already exists'):
        analyze_v12(root,n_bootstrap=100)


def test_fails_if_target_data_changes_by_model(tmp_path):
    output=fake_v12_archive(tmp_path/'repo')
    frame=pd.read_csv(output/'predictions.csv')
    frame.loc[0,'actual']=500.0
    frame.to_csv(output/'predictions.csv',index=False)
    with pytest.raises(AssertionError,match='identical targets'):
        load_v12_outputs(tmp_path/'repo')


def test_fails_if_horizon_step_duplicate(tmp_path):
    output=fake_v12_archive(tmp_path/'repo')
    frame=pd.read_csv(output/'predictions.csv')
    frame=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
    frame.to_csv(output/'predictions.csv',index=False)
    with pytest.raises(AssertionError,match='Duplicate prediction'):
        load_v12_outputs(tmp_path/'repo')


def test_fails_if_frozen_provenance_modified(tmp_path):
    fake_v12_archive(tmp_path/'repo')
    root=tmp_path/'repo'
    (root/'results/benchmarks/v12_frozen/freeze.json').write_text('different')
    with pytest.raises(AssertionError,match='frozen-model provenance'):
        load_v12_outputs(root)


def test_fails_if_inactive_prediction_positive(tmp_path):
    output=fake_v12_archive(tmp_path/'repo')
    frame=pd.read_csv(output/'predictions.csv')
    ix=frame.index[frame.scheduled_active==0][0]
    frame.loc[ix,'predicted']=.9
    frame.to_csv(output/'predictions.csv',index=False)
    with pytest.raises(AssertionError,match='scheduled-inactive'):
        load_v12_outputs(tmp_path/'repo')


def test_resamples_only_scenario_families(tmp_path):
    fake_v12_archive(tmp_path/'repo')
    data,_=load_v12_outputs(tmp_path/'repo')
    result=paired_family_intervals(data['scores'],comparisons=(('histgb',REFERENCE),),
                                   n_bootstrap=100,seed=31)
    assert set(result.cohort)=={'all','parameter_shift','joint_shift'}
    assert result.loc[result.cohort=='all','scenario_families'].iloc[0]==4
    assert (result.gain_mae>0).all()


def test_zero_detection_is_per_run_not_per_step(tmp_path):
    fake_v12_archive(tmp_path/'repo')
    data,_=load_v12_outputs(tmp_path/'repo')
    runs,summ=zero_delivery_diagnostics(data,threshold=.2)
    assert runs.run_id.nunique()==4
    assert set(summ.cohort)=={'all','parameter_shift','joint_shift'}
    row=summ.query('model == "histgb" and cohort == "all"').iloc[0]
    assert row.zero_runs==4
    assert row.mean_run_false_delivery_rate==pytest.approx(0.0)
    other=summ.query('model == "schedule_gated_average" and cohort == "all"').iloc[0]
    assert other.mean_run_false_delivery_rate==pytest.approx(1.0)


def test_rejects_output_inside_frozen_results(tmp_path):
    fake_v12_archive(tmp_path/'repo')
    with pytest.raises(ValueError,match='separate'):
        analyze_v12(tmp_path/'repo',output=Path('results/benchmarks/v12_ood_test/new'),n_bootstrap=100)


def test_rejects_missing_frozen_outputs(tmp_path):
    with pytest.raises(FileNotFoundError,match='Missing frozen V12'):
        analyze_v12(tmp_path/'missing',n_bootstrap=100)
