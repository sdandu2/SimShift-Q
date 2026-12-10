"""Disjoint, matched coherence/delay scenarios for the coherence-aware study."""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import pandas as pd

from simshift_q.data.expansion import _delay_token
from simshift_q.data.memory_v6 import memory_token


def make_v9_specs(base: dict, design: dict) -> list[dict]:
    options = design['scenario_design']
    windows = [(int(a), int(b)) for a in options['request_start_ms']
               for b in options['request_end_ms'] if int(b)-int(a) >= int(options['min_request_duration_ms'])]
    if not windows:
        raise ValueError('No valid request schedules')
    specs = []
    for split in ('train', 'validation', 'test'):
        settings = design['splits'][split]
        delays = list(map(float, settings['signaling_delays_ms']))
        coherence = list(map(float, settings['coherence_times_s']))
        if (not delays or not coherence or len(set(delays)) != len(delays)
                or len(set(coherence)) != len(coherence)
                or min(delays + coherence) <= 0):
            raise ValueError('Invalid condition grid')
        for seed in range(int(settings['first_seed']), int(settings['first_seed'])+int(settings['n_scenarios'])):
            rng = np.random.default_rng(int(options['design_seed']) + seed)
            start, end = windows[int(rng.integers(len(windows)))]
            size = int(rng.choice(options['request_memory_size']))
            link = float(rng.choice(options['quantum_link_length_km']))
            for delay in delays:
                for lifetime in coherence:
                    simcfg = deepcopy(base)
                    simcfg['experiment_name'] = (f"{design['experiment_prefix']}_{split}_"
                        f"{_delay_token(delay)}_{memory_token(lifetime)}")
                    simcfg['random_seed'] = seed
                    simcfg['simulation'].update(dict(classical_delay_ms=delay, coherence_time_s=lifetime,
                        request_start_ms=start, request_end_ms=end, request_memory_size=size,
                        quantum_link_length_km=link, audit_expirations=True))
                    specs.append(dict(run_id=f"{simcfg['experiment_name']}_seed{seed}",
                        scenario_id=f'{split}_seed{seed}', seed=seed, split=split, cohort=split,
                        regime='coherence_shift', classical_delay_ms=delay, coherence_time_s=lifetime,
                        request_start_ms=start, request_end_ms=end, request_memory_size=size,
                        quantum_link_length_km=link, config=simcfg))
    audit_v9_specs(specs, design)
    return specs


def audit_v9_specs(specs: list[dict], design: dict) -> None:
    if not specs:
        raise AssertionError('Empty plan')
    frame = pd.DataFrame([{k: v for k,v in s.items() if k != 'config'} for s in specs])
    if frame.run_id.duplicated().any():
        raise AssertionError('Duplicate run IDs')
    splits = {k:set(frame.loc[frame.split==k,'seed']) for k in ('train','validation','test')}
    if any(splits[a]&splits[b] for a,b in (('train','validation'),('train','test'),('validation','test'))):
        raise AssertionError('Seeds shared across train, validation, and test')
    for split, group in frame.groupby('split'):
        settings = design['splits'][split]
        expected = {(float(d),float(c)) for d in settings['signaling_delays_ms']
                    for c in settings['coherence_times_s']}
        if group.seed.nunique() != int(settings['n_scenarios']):
            raise AssertionError('Incorrect seed count')
        for seed, run_group in group.groupby('seed'):
            actual = set(zip(run_group.classical_delay_ms,run_group.coherence_time_s))
            if actual != expected or len(run_group) != len(expected):
                raise AssertionError(f'Missing paired conditions for {split}/{seed}')
            for col in ('request_start_ms','request_end_ms','request_memory_size',
                        'quantum_link_length_km','scenario_id'):
                if run_group[col].nunique() != 1:
                    raise AssertionError(f'Paired scenario differs in {col}')
    train = design['splits']['train']; test = design['splits']['test']
    if not (set(map(float, test['coherence_times_s'])) - set(map(float,train['coherence_times_s']))):
        raise AssertionError('No unseen test coherence values')
    if not (set(map(float,test['signaling_delays_ms'])) - set(map(float,train['signaling_delays_ms']))):
        raise AssertionError('No unseen test delay')


def add_coherence_feature(trace: pd.DataFrame, coherence_time_s: float) -> pd.DataFrame:
    if not np.isfinite(coherence_time_s) or coherence_time_s <= 0:
        raise ValueError('Coherence must be positive')
    result=trace.copy()
    result['log10_coherence_ms_known'] = np.float32(np.log10(1000.0*coherence_time_s))
    return result
