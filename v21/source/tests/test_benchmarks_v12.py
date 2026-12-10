"""V12 protocol tests; synthetic fixtures only, no new simulator results."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v12 import (
    audit_v12_specs, make_v12_specs, load_config,
    paired_seed_bootstrap, verify_manifest, evaluate_v12,
)

ROOT = Path(__file__).resolve().parents[1]


def test_predeclared_v12_has_complete_paired_grid():
    specs=make_v12_specs(ROOT)
    cfg=load_config(ROOT)
    assert len(specs) == 360
    assert len({s['seed'] for s in specs}) == 30
    assert set(s['cohort'] for s in specs) == {'parameter_shift','joint_shift'}
    frame=audit_v12_specs(specs,cfg)
    assert (frame.groupby('seed').size() == 12).all()
    assert frame['run_id'].is_unique


def test_v12_seeds_must_be_new():
    with pytest.raises(AssertionError,match='historical'):
        make_v12_specs(ROOT,prohibited_seeds={25001,26001})


def test_paired_conditions_cannot_be_removed_or_tampered():
    specs=make_v12_specs(ROOT)
    cfg=load_config(ROOT)
    with pytest.raises(AssertionError,match='Incomplete paired'):
        audit_v12_specs(specs[:-1],cfg)
    changed=deepcopy(specs)
    changed[1]['request_memory_size']+=1
    with pytest.raises(AssertionError,match='Paired scenario changed'):
        audit_v12_specs(changed,cfg)


def test_v12_manifest_audit_checks_full_plan_and_no_reordering():
    specs=make_v12_specs(ROOT)
    frame=pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])
    frame['raw_csv']=['data/processed/dataset_v12_ood/features/'+s['run_id']+'.csv' for s in specs]
    frame['total_delivered_pairs']=0
    frame['n_bins']=50
    verify_manifest(frame,specs)
    with pytest.raises(AssertionError):
        verify_manifest(frame.iloc[:-1],specs)
    bad=frame.copy()
    bad.loc[0,'coherence_time_s']=0.0009
    with pytest.raises(AssertionError,match='coherence_time_s'):
        verify_manifest(bad,specs)
    stale=frame.copy()
    stale.loc[0,'raw_csv']='data/raw/from_v11.csv'
    with pytest.raises(AssertionError,match='trace paths'):
        verify_manifest(stale,specs)


def test_paired_seed_bootstrap_groups_overlapping_windows_by_run_family():
    rows=[]
    for cohort,seeds in [('parameter_shift',[1,2,3]),('joint_shift',[4,5])]:
        for seed in seeds:
            for j in range(4):
                for model,mae in [('frozen_patchtst_v9',1.0),('histgb',0.8)]:
                    rows.append(dict(cohort=cohort,seed=seed,run_id=f'{cohort}_{seed}_{j}',
                                     model=model,mae=mae))
    result=paired_seed_bootstrap(pd.DataFrame(rows),iterations=200,seed=31)
    row=result.iloc[0]
    assert row['gain_mae']==pytest.approx(.2)
    assert row['ci_lower_95']==pytest.approx(.2)
    assert row['ci_upper_95']==pytest.approx(.2)
    assert row['scenario_families']==5


def test_unfrozen_evaluation_rejects_missing_bundle(tmp_path):
    # No way to evaluate an arbitrary trace without an explicit frozen bundle.
    with pytest.raises(FileNotFoundError,match='Freeze models first'):
        evaluate_v12(tmp_path)


def test_smoke_seeds_are_separate_from_test():
    smoke=make_v12_specs(ROOT,smoke=True)
    full=make_v12_specs(ROOT)
    assert len(smoke)==2
    assert {s['seed'] for s in smoke}.isdisjoint({s['seed'] for s in full})
    assert {s['split'] for s in smoke}=={'smoke'}
