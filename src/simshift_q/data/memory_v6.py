"""Predeclared, paired SeQUeNCe memory-lifetime experiments."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd


def memory_token(seconds: float) -> str:
    """Unique filename-safe token for predeclared millisecond-scale lifetimes."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Coherence time must be positive and finite')
    value = int(round(seconds * 1_000_000))
    if value < 1 or not np.isclose(value / 1_000_000, seconds, rtol=0, atol=1e-10):
        raise ValueError('Coherence time requires integer microsecond precision')
    return f'coh{value:08d}us'


def memory_plan(base: dict, design: dict, *, banned_seeds=()) -> tuple[list[dict], list[dict]]:
    """Build the pilot and predeclared evaluation plan without looking at outcomes."""
    prefix = str(design['experiment_prefix'])
    start_options = [int(x) for x in design['request_start_ms']]
    end_options = [int(x) for x in design['request_end_ms']]
    windows = [(a, b) for a in start_options for b in end_options
               if b - a >= int(design['min_request_duration_ms'])]
    sizes = [int(x) for x in design['request_memory_size']]
    links = [float(x) for x in design['quantum_link_length_km']]
    pilot_coh = [float(x) for x in design['pilot_coherence_s']]
    eval_coh = [float(x) for x in design['evaluation_coherence_s']]
    pilot_delays = [float(x) for x in design['pilot_delays_ms']]
    eval_delays = [float(x) for x in design['evaluation_delays_ms']]
    if not windows or not sizes or not links or any(x < 1 for x in sizes) or any(x <= 0 for x in links):
        raise ValueError('Invalid request settings')
    if len(set(pilot_coh)) != len(pilot_coh) or len(set(eval_coh)) != len(eval_coh):
        raise ValueError('Repeated coherence conditions')
    if not set(eval_coh).issubset(set(pilot_coh)) or 10.0 not in eval_coh:
        raise ValueError('Evaluation conditions must be fixed subset of pilot, including 10-second reference')
    for cohort in (pilot_coh, eval_coh):
        for lifetime in cohort:
            memory_token(lifetime)
    for cohort in (pilot_delays, eval_delays):
        if not cohort or len(set(cohort)) != len(cohort) or min(cohort) <= 0:
            raise ValueError('Invalid delay settings')
    pilot_seeds = list(range(int(design['pilot_first_seed']),
                             int(design['pilot_first_seed']) + int(design['pilot_scenarios'])))
    eval_seeds = list(range(int(design['test_first_seed']),
                            int(design['test_first_seed']) + int(design['test_scenarios'])))
    if (not pilot_seeds or not eval_seeds or set(pilot_seeds) & set(eval_seeds)
            or (set(pilot_seeds) | set(eval_seeds)) & set(banned_seeds)):
        raise ValueError('Scenario seeds overlap prior experiments or each other')
    results = []
    for cohort, seeds, coherence, delays in (
        ('pilot', pilot_seeds, pilot_coh, pilot_delays),
        ('test', eval_seeds, eval_coh, eval_delays),
    ):
        for seed in seeds:
            rng = np.random.default_rng(int(design['design_seed']) + seed)
            start, end = windows[int(rng.integers(len(windows)))]
            size = sizes[int(rng.integers(len(sizes)))]
            link = links[int(rng.integers(len(links)))]
            for delay in delays:
                for lifetime in coherence:
                    config = deepcopy(base)
                    config['experiment_name'] = f'{prefix}_{cohort}_cc{int(round(delay * 1000)):04d}us_{memory_token(lifetime)}'
                    config['random_seed'] = seed
                    config['simulation'].update({
                        'request_start_ms': start, 'request_end_ms': end,
                        'request_memory_size': size, 'quantum_link_length_km': link,
                        'classical_delay_ms': delay, 'coherence_time_s': lifetime,
                        'audit_expirations': True,
                    })
                    results.append(dict(
                        run_id=f"{config['experiment_name']}_seed{seed}",
                        cohort=cohort, split='pilot' if cohort == 'pilot' else 'test',
                        regime='reference' if lifetime == 10.0 else 'memory_shift',
                        seed=seed, scenario_id=f'{cohort}_seed{seed}',
                        classical_delay_ms=delay, coherence_time_s=lifetime,
                        request_start_ms=start, request_end_ms=end,
                        request_memory_size=size, quantum_link_length_km=link,
                        config=config,
                    ))
    audit_memory_plan(results, design)
    return ([v for v in results if v['cohort'] == 'pilot'],
            [v for v in results if v['cohort'] == 'test'])


def audit_memory_plan(specs: list[dict], design: dict) -> None:
    fields = [k for k in specs[0] if k != 'config']
    frame = pd.DataFrame([{k: s[k] for k in fields} for s in specs])
    if frame.run_id.duplicated().any() or set(frame.cohort) != {'pilot', 'test'}:
        raise AssertionError('Duplicate/missing memory experiments')
    if set(frame.loc[frame.cohort == 'pilot', 'seed']) & set(frame.loc[frame.cohort == 'test', 'seed']):
        raise AssertionError('Pilot/test seeds overlap')
    for (cohort, seed, delay), group in frame.groupby(['cohort', 'seed', 'classical_delay_ms']):
        expected = set(map(float, design['pilot_coherence_s'] if cohort == 'pilot'
                           else design['evaluation_coherence_s']))
        if set(group.coherence_time_s) != expected:
            raise AssertionError('Incomplete paired memory conditions')
        for key in ('request_start_ms', 'request_end_ms', 'request_memory_size',
                    'quantum_link_length_km', 'scenario_id'):
            if group[key].nunique() != 1:
                raise AssertionError(f'Paired conditions changed {key}')
    for (cohort, seed, lifetime), group in frame.groupby(['cohort', 'seed', 'coherence_time_s']):
        expected = set(map(float, design['pilot_delays_ms'] if cohort == 'pilot'
                           else design['evaluation_delays_ms']))
        if set(group.classical_delay_ms) != expected:
            raise AssertionError('Incomplete delay conditions')


def manifest_memory_row(spec: dict, meta: dict, feature_trace_path: Path, root: Path) -> dict:
    return dict(
        **{key: spec[key] for key in ('run_id', 'seed', 'scenario_id', 'split',
               'regime', 'cohort', 'coherence_time_s', 'classical_delay_ms',
               'request_start_ms', 'request_end_ms', 'request_memory_size',
               'quantum_link_length_km')},
        n_bins=int(meta['time_bin_count']),
        total_delivered_pairs=int(meta['total_delivered_pairs']),
        expiration_events=int(meta['expiration_events_total'])
        if meta['expiration_events_total'] is not None else -1,
        simulator_version=meta['simulator_version'],
        raw_csv=Path(feature_trace_path).relative_to(root).as_posix(),
        raw_metadata_json=f"data/raw/{spec['run_id']}.json",
    )


def pilot_sensitivity(pilot_manifest: pd.DataFrame) -> pd.DataFrame:
    """Compare actual run-level counts against the paired 10-second control."""
    keys = ['seed', 'classical_delay_ms']
    base = pilot_manifest.loc[np.isclose(pilot_manifest.coherence_time_s, 10.0),
                              keys + ['total_delivered_pairs']].rename(columns={
                                  'total_delivered_pairs': 'reference_pairs'})
    out = pilot_manifest.merge(base, on=keys, how='left', validate='many_to_one')
    if out.reference_pairs.isna().any():
        raise AssertionError('Missing paired 10-second pilot control')
    out['paired_delivery_change'] = out.total_delivered_pairs - out.reference_pairs
    out['relative_change'] = np.where(out.reference_pairs > 0,
                                      out.paired_delivery_change / out.reference_pairs,
                                      np.nan)
    return out
