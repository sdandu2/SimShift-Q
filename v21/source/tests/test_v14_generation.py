"""V14-A2 development-data lock, isolation, and integrity regression tests."""
from pathlib import Path
import json

import pandas as pd
import pytest

from simshift_q.benchmarks import v14_generation as m

ROOT=Path(__file__).resolve().parents[1]


def _planned_frame():
    specs,_,digest=m._plan(ROOT)
    frame=m._expected_manifest(specs)
    frame['n_bins']=50
    frame['total_delivered_pairs']=0
    frame['simulator_version']='synthetic-test-only'
    frame['raw_csv']=[(m.DATA_DIR/'features'/f'{s["run_id"]}.csv').as_posix() for s in specs]
    frame['raw_metadata_json']=[f'data/raw/{s["run_id"]}.json' for s in specs]
    return specs,frame,digest


def test_plan_stays_unchanged_at_v14_a_hash():
    specs,frame,digest=_planned_frame()
    assert len(specs)==768 and digest==m.EXPECTED_PLAN_SHA256
    assert len(m._files_to_hash(specs))==2307
    m.check_manifest(frame,specs)


def test_no_new_test_seeds_are_planned():
    specs,frame,_=_planned_frame()
    assert set(frame.split)=={'train','validation'}
    assert frame.groupby('cohort').size().to_dict()==m.COUNTS
    assert frame.query("cohort == 'train'").seed.nunique()==48
    assert frame.query("cohort != 'train'").seed.nunique()==16
    assert all(len(part)==12 for _,part in frame.groupby('seed'))


@pytest.mark.parametrize('column,value',[
    ('cohort','train'),('split','test'),('seed',999),
    ('quantum_link_length_km',999),('classical_delay_ms',999),
    ('raw_csv','../../bad.csv'),('n_bins',49),('total_delivered_pairs',-1),
])
def test_manifest_rejects_a_changed_field(column,value):
    specs,frame,_=_planned_frame()
    frame.at[0,column]=value
    # cohort and split could have accidentally not changed if same value:
    if column=='cohort': frame.at[0,column]='validation_shift'
    with pytest.raises(AssertionError):
        m.check_manifest(frame,specs)


def test_manifest_rejects_missing_or_duplicate_run():
    specs,frame,_=_planned_frame()
    with pytest.raises(AssertionError,match='incomplete'):
        m.check_manifest(frame.iloc[:-1],specs)
    frame.at[1,'run_id']=frame.at[0,'run_id']
    with pytest.raises(AssertionError,match='duplicated'):
        m.check_manifest(frame,specs)


def test_seal_never_overwrites_old_lock(tmp_path):
    path=tmp_path/m.LOCK_FILE
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    with pytest.raises(FileExistsError,match='already sealed'):
        m.seal(tmp_path)


def test_seal_refuses_retrospective_generation(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'verify_runner',lambda _: {'status':'ok'})
    monkeypatch.setattr(m,'_plan',lambda _: ([{'run_id':'fake'}],None,m.EXPECTED_PLAN_SHA256))
    monkeypatch.setattr(m,'_run_data_exists',lambda *_:True)
    with pytest.raises(AssertionError,match='retroactively seal'):
        m.seal(tmp_path)


def test_partial_generation_never_finalizes_manifests_or_ledger(monkeypatch,tmp_path):
    spec={'run_id':'synthetic','cohort':'train','seed':29000,'classical_delay_ms':0.1,
          'coherence_time_s':0.001, 'config':{'simulation':{}}}
    monkeypatch.setattr(m,'verify',lambda _: {})
    monkeypatch.setattr(m,'_plan',lambda _: ([spec],pd.DataFrame(),m.EXPECTED_PLAN_SHA256))
    monkeypatch.setattr(m,'run_or_load',lambda *_:(pd.DataFrame({'new_delivered_pairs':[0]}),
          {'total_delivered_pairs':0},False))
    monkeypatch.setattr(m,'_feature_trace',lambda trace,spec:trace)
    def dummy_save(trace,spec,directory):
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(spec['run_id']+'.csv')
        trace.to_csv(path,index=False)
        return path
    monkeypatch.setattr(m,'save_feature_trace',dummy_save)
    monkeypatch.setattr(m,'manifest_memory_row',lambda *args:{'run_id':'synthetic','seed':29000})
    status=m.generate(tmp_path,limit=1)
    assert not status['complete']
    assert (tmp_path/m.DATA_DIR/'manifest.partial.csv').exists()
    assert not (tmp_path/m.DATA_DIR/'trace_files_sha256.json').exists()
    assert not any((tmp_path/m._manifest_path(c)).exists() for c in m.COHORTS)


def test_missing_completed_hash_ledger_fails_closed(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'verify',lambda _: {})
    monkeypatch.setattr(m,'_plan',lambda _: ([{'run_id':'synthetic'}],None,m.EXPECTED_PLAN_SHA256))
    with pytest.raises(FileNotFoundError,match='No completed'):
        m.verify_traces(tmp_path)


def test_hash_tampering_detected_before_reading_any_trace(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'verify',lambda _: {})
    monkeypatch.setattr(m,'_plan',lambda _: ([{'run_id':'synthetic'}],None,m.EXPECTED_PLAN_SHA256))
    monkeypatch.setattr(m,'_files_to_hash',lambda _:['data/v14_development/features/test.csv'])
    path=tmp_path/'data/v14_development/features/test.csv'
    path.parent.mkdir(parents=True)
    path.write_text('tampered content')
    ledger=tmp_path/m.DATA_DIR/'trace_files_sha256.json'
    ledger.write_text(json.dumps({'data/v14_development/features/test.csv':'0'*64}))
    with pytest.raises(AssertionError,match='changed'):
        m.verify_traces(tmp_path)


def test_report_is_descriptive_and_has_no_extra_format_dependencies(monkeypatch,tmp_path):
    specs,frame,_=_planned_frame()
    frame.loc[0,'total_delivered_pairs']=2
    monkeypatch.setattr(m,'verify_traces',lambda _: frame)
    stats,path=m.data_report(tmp_path)
    assert len(stats)==3 and path.exists()
    report=path.read_text(encoding='utf-8')
    assert 'NOT a test' in report
    assert '48 independent train families' in report
    assert '| Cohort | Runs' in report
    assert not (tmp_path/'results/benchmarks/v13_confirmation_test').exists()
