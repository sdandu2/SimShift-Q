"""Predeclared, paired and independent memory-shift validation/confirmation plans."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd

from simshift_q.data.memory_v7 import make_coherence_sweep


def make_zero_reliability_specs(base: dict, design: dict, *, banned_seeds=()) -> tuple[list[dict], list[dict]]:
    """Create disjoint validation and confirmation cohorts with complete condition grids."""
    if design['validation']['first_seed'] == design['confirmation']['first_seed']:
        raise ValueError('Validation and confirmation must have disjoint seeds')
    result = {}
    prohibited = set(map(int, banned_seeds))
    for cohort in ('validation', 'confirmation'):
        frame = deepcopy(design)
        frame['first_seed'] = int(design[cohort]['first_seed'])
        frame['n_scenarios'] = int(design[cohort]['n_scenarios'])
        frame['experiment_prefix'] = f"{design['experiment_prefix']}_{cohort}"
        frame['coherence_times_s'] = design['coherence_times_s']
        frame['signaling_delays_ms'] = design['signaling_delays_ms']
        planned = make_coherence_sweep(base, frame, banned_seeds=prohibited)
        for spec in planned:
            spec['cohort'] = cohort
            spec['split'] = cohort
            spec['regime'] = 'memory_shift'
        result[cohort] = planned
        prohibited.update(int(spec['seed']) for spec in planned)
    audit_zero_reliability_specs(result['validation'], result['confirmation'], design)
    return result['validation'], result['confirmation']


def audit_zero_reliability_specs(validation: list[dict], confirmation: list[dict], design: dict) -> None:
    def make_df(specs):
        return pd.DataFrame([{k:v for k,v in s.items() if k != 'config'} for s in specs])
    a,b = make_df(validation),make_df(confirmation)
    if a.empty or b.empty or a.run_id.duplicated().any() or b.run_id.duplicated().any():
        raise AssertionError('Empty or duplicate run plan')
    if set(a.seed) & set(b.seed) or set(a.run_id) & set(b.run_id):
        raise AssertionError('Validation and confirmation cannot share seeds or run IDs')
    expected = {(float(d),float(c)) for d in design['signaling_delays_ms'] for c in design['coherence_times_s']}
    for name, df in [('validation',a),('confirmation',b)]:
        if df.seed.nunique() != int(design[name]['n_scenarios']):
            raise AssertionError(f'Incorrect {name} scenario count')
        for seed, group in df.groupby('seed'):
            actual=set(zip(group.classical_delay_ms,group.coherence_time_s))
            if actual != expected or len(group) != len(expected):
                raise AssertionError(f'Incomplete conditions for seed {seed}')
            for field in ('request_start_ms','request_end_ms','request_memory_size',
                          'quantum_link_length_km','scenario_id'):
                if group[field].nunique() != 1:
                    raise AssertionError(f'Paired scenario differs for {seed}: {field}')
