"""Untouched paired scenario grid for the final memory-boundary evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simshift_q.data.regime_v10 import make_regime_test_specs


def make_final_specs(base: dict, v9_config: dict, config: dict, *, prohibited_seeds=()) -> list[dict]:
    """Create only TEST scenarios and verify whole-scenario separation and pairing."""
    specs = make_regime_test_specs(base, v9_config, config, prohibited_seeds=prohibited_seeds)
    if not specs:
        raise ValueError('No final test scenarios')
    audit_final_specs(specs, config, prohibited_seeds=prohibited_seeds)
    return specs


def audit_final_specs(specs: list[dict], config: dict, *, prohibited_seeds=()) -> None:
    """Reject repeated or mismatched conditions, seeds, and paired scenario settings."""
    if not specs:
        raise ValueError('Empty test plan')
    meta = pd.DataFrame([{k:v for k,v in s.items() if k != 'config'} for s in specs])
    if meta.run_id.duplicated().any() or set(meta.split) != {'test'}:
        raise AssertionError('Final plan must contain unique test-only runs')
    seeds = set(int(s) for s in meta.seed)
    if seeds & set(map(int, prohibited_seeds)):
        raise AssertionError('Scenario seeds overlap previous experiments')
    expected_seeds = set(range(int(config['test']['first_seed']),
        int(config['test']['first_seed']) + int(config['test']['n_scenarios'])))
    if seeds != expected_seeds:
        raise AssertionError('Missing or extra scenario seeds')
    dvals = set(map(float,config['test']['signaling_delays_ms']))
    cvals = set(map(float,config['test']['coherence_times_s']))
    if not dvals or not cvals or len(dvals) != len(config['test']['signaling_delays_ms']) or len(cvals) != len(config['test']['coherence_times_s']):
        raise ValueError('Invalid condition grid')
    n_pairs = len(dvals) * len(cvals)
    for seed, group in meta.groupby('seed'):
        if len(group) != n_pairs or set(map(tuple,group[['classical_delay_ms','coherence_time_s']].to_numpy(float))) != {(d,c) for d in dvals for c in cvals}:
            raise AssertionError(f'Incomplete paired grid for seed {seed}')
        for col in ['request_start_ms','request_end_ms','request_memory_size','quantum_link_length_km','scenario_id']:
            if group[col].nunique() != 1:
                raise AssertionError(f'Scenario settings changed across paired runs: {col}')
        if not np.isfinite(group[['classical_delay_ms','coherence_time_s']].to_numpy(float)).all():
            raise AssertionError('Nonfinite scenario values')


def audit_final_manifest(manifest: pd.DataFrame, config: dict, *, prohibited_seeds=()) -> None:
    """Check the saved manifest without access to outcomes of any evaluated model."""
    expected_seeds = set(range(int(config['test']['first_seed']),int(config['test']['first_seed'])+int(config['test']['n_scenarios'])))
    if set(manifest.seed) != expected_seeds or set(manifest.seed) & set(prohibited_seeds):
        raise AssertionError('Test seed mismatch')
    if manifest.run_id.duplicated().any() or set(manifest.split) != {'test'}:
        raise AssertionError('Manifest has duplicate/missing test runs')
    conditions = {(float(d),float(c)) for d in config['test']['signaling_delays_ms'] for c in config['test']['coherence_times_s']}
    for seed, g in manifest.groupby('seed'):
        observed = set(map(tuple,g[['classical_delay_ms','coherence_time_s']].to_numpy(float)))
        if observed != conditions or len(g) != len(conditions):
            raise AssertionError(f'Incomplete condition grid for {seed}')
        for col in ['request_start_ms','request_end_ms','request_memory_size','quantum_link_length_km']:
            if g[col].nunique() != 1:
                raise AssertionError(f'Scenario configuration changed within seed: {col}')
