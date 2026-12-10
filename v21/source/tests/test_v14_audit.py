"""V14-A metadata and anti-contamination tests; no simulation required."""
from pathlib import Path

import pandas as pd
import pytest

from simshift_q.benchmarks.v14_audit import (
    _write_once, audit_v9, draft_plan, render_report,
)

ROOT = Path(__file__).resolve().parents[1]


def test_archived_train_and_validation_are_distinct():
    data = audit_v9(ROOT)
    assert data['train']['families'] == 4 and data['train']['runs'] == 48
    assert data['validation']['families'] == 2 and data['validation']['runs'] == 24
    assert data['train']['forecast_windows'] == 1440
    assert data['train']['quantum_link_lengths_km'] == [1., 1.5]
    assert data['validation']['quantum_link_lengths_km'] == [2.]


def test_complete_planned_family_grids_and_splits():
    planned, digest, _ = draft_plan(ROOT)
    assert len(planned) == 768 and len(digest) == 64
    assert planned.run_id.is_unique
    assert planned.seed.nunique() == 64
    assert planned.groupby('cohort').seed.nunique().to_dict() == {
        'train': 48, 'validation_in_range': 8, 'validation_shift': 8,
    }
    assert planned.groupby('seed').size().eq(12).all()
    train = planned.query("cohort == 'train'").drop_duplicates('seed')
    assert len(set(zip(train.quantum_link_length_km, train.request_memory_size))) == 42
    assert train.quantum_link_length_km.value_counts().nunique() == 1
    assert set(planned.loc[planned.cohort == 'train', 'split']) == {'train'}
    assert set(planned.loc[planned.cohort != 'train', 'split']) == {'validation'}


def test_deterministic_metadata_and_no_future_outcomes():
    first, a, _ = draft_plan(ROOT)
    second, b, _ = draft_plan(ROOT)
    assert a == b
    pd.testing.assert_frame_equal(first, second)
    assert not {'total_delivered_pairs', 'predicted', 'actual', 'raw_csv',
                'future_delivery_count'} & set(first)


def test_reserved_seed_fails_closed():
    with pytest.raises(AssertionError, match='collides'):
        draft_plan(ROOT, extra_reserved={29000})


def test_known_simulation_config_is_in_range():
    planned, _, _ = draft_plan(ROOT)
    assert (planned.request_end_ms < 250).all()
    assert (planned.request_end_ms > planned.request_start_ms).all()
    assert planned.request_memory_size.between(2, 8).all()
    assert planned.quantum_link_length_km.between(.75, 3.25).all()


def test_readonly_audit_report_is_clear():
    data = audit_v9(ROOT)
    frame, digest, _ = draft_plan(ROOT)
    report = render_report(data, frame, digest)
    assert 'metadata-only' in report
    assert digest in report
    assert 'Do not' in report


def test_audit_writes_once(tmp_path):
    path = tmp_path / 'safe.txt'
    _write_once(path, 'unchanged')
    _write_once(path, 'unchanged')
    with pytest.raises(FileExistsError, match='will not overwrite'):
        _write_once(path, 'modified')
