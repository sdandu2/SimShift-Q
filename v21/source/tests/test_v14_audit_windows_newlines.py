"""Regression checks for the Windows V14-A2 preflight/seal failure.

No simulator calls, model fits, or V13 test-result reads.
"""
from pathlib import Path

import pytest

from simshift_q.benchmarks import v14_audit as m

ROOT = Path(__file__).resolve().parents[1]


def test_existing_windows_crlf_compares_without_rewrite(tmp_path):
    path = tmp_path / 'planned_scenarios.csv'
    existing = b'run_id,seed\r\nexample,29000\r\n'
    path.write_bytes(existing)
    m._write_once(path, 'run_id,seed\nexample,29000\n')
    assert path.read_bytes() == existing


def test_existing_double_translated_crcrlf_compares_without_rewrite(tmp_path):
    path = tmp_path / 'planned_scenarios.csv'
    existing = b'run_id,seed\r\r\nexample,29000\r\r\n'
    path.write_bytes(existing)
    m._write_once(path, 'run_id,seed\r\nexample,29000\r\n')
    assert path.read_bytes() == existing


def test_new_audit_writes_portable_lf_and_still_rejects_changed_rows(tmp_path):
    path = tmp_path / 'planned_scenarios.csv'
    m._write_once(path, 'run_id,seed\r\nexample,29000\r\n')
    assert path.read_bytes() == b'run_id,seed\nexample,29000\n'
    with pytest.raises(FileExistsError, match='will not overwrite'):
        m._write_once(path, 'run_id,seed\nexample,29001\n')


def test_full_preflight_reuses_existing_double_translated_audit(monkeypatch, tmp_path):
    """Reproduce: run audit; simulate historical Windows bytes; run again."""
    monkeypatch.setattr(m, 'OUTPUT', tmp_path / 'v14_preflight')
    first = m.preflight(ROOT)
    path = m.OUTPUT / 'planned_scenarios.csv'
    original = path.read_bytes()
    # Reconstruct bytes from the old Windows text writer: pandas CRLF +
    # Python newline translation resulted in CRCRLF on disk.
    legacy_bytes = original.replace(b'\n', b'\r\r\n')
    path.write_bytes(legacy_bytes)
    second = m.preflight(ROOT)
    assert first == second
    assert path.read_bytes() == legacy_bytes
    assert first['v14']['plan_sha256'] == '64ecc84229b8506a1ecf639b97531c331f04ac453bc7c607839a9f385b6e9a24'
