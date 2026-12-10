"""Fresh paired three-node SeQUeNCe coherence sensitivity sweep."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
from simshift_q.data.expansion import _delay_token
from simshift_q.data.memory_v6 import memory_token


def make_coherence_sweep(base: dict, design: dict, *, banned_seeds=()) -> list[dict]:
    """Set every parameter before observing new simulation outcomes."""
    levels = [float(x) for x in design['coherence_times_s']]
    delays = [float(x) for x in design['signaling_delays_ms']]
    if (len(set(levels)) != len(levels) or len(levels) < 3
            or len(set(delays)) != len(delays) or len(delays) < 2
            or any(not np.isfinite(x) or x <= 0 for x in levels + delays)
            or 10.0 not in levels):
        raise ValueError('Require distinct positive coherence/delay conditions and 10-second control')
    if len({_delay_token(x) for x in delays}) != len(delays):
        raise ValueError('Delay token collision')
    if len({memory_token(x) for x in levels}) != len(levels):
        raise ValueError('Memory lifetime token collision')
    starts = [int(x) for x in design['request_start_ms']]
    ends = [int(x) for x in design['request_end_ms']]
    windows = [(a,b) for a in starts for b in ends
               if b-a >= int(design['min_request_duration_ms'])]
    memories = [int(x) for x in design['request_memory_size']]
    links = [float(x) for x in design['quantum_link_length_km']]
    n = int(design['n_scenarios'])
    first = int(design['first_seed'])
    seeds = list(range(first, first+n))
    if (not windows or not memories or not links or min(memories) < 1
            or min(links) <= 0 or n < 2):
        raise ValueError('Invalid scenario options or insufficient independent seeds')
    if set(seeds) & set(banned_seeds):
        raise ValueError('Fresh sensitivity sweep seeds overlap previously used scenarios')
    result = []
    for seed in seeds:
        rng = np.random.default_rng(int(design['design_seed'])+seed)
        start,end = windows[int(rng.integers(len(windows)))]
        size = memories[int(rng.integers(len(memories)))]
        link = links[int(rng.integers(len(links)))]
        for delay in delays:
            for seconds in levels:
                cfg = deepcopy(base)
                cfg['random_seed'] = seed
                cfg['experiment_name'] = (f"{design['experiment_prefix']}_sweep_"
                                          f"{_delay_token(delay)}_{memory_token(seconds)}")
                cfg['simulation'].update(dict(request_start_ms=start,
                    request_end_ms=end, request_memory_size=size,
                    quantum_link_length_km=link, classical_delay_ms=delay,
                    coherence_time_s=seconds, audit_expirations=True))
                result.append(dict(run_id=f"{cfg['experiment_name']}_seed{seed}",
                    cohort='sweep', split='sweep', regime='reference' if seconds == 10 else 'memory_shift',
                    seed=seed, scenario_id=f'sweep_seed{seed}', classical_delay_ms=delay,
                    coherence_time_s=seconds, request_start_ms=start, request_end_ms=end,
                    request_memory_size=size, quantum_link_length_km=link, config=cfg))
    audit_coherence_sweep(result, design)
    return result


def audit_coherence_sweep(specs: list[dict], design: dict) -> None:
    df = pd.DataFrame([{k: v for k, v in s.items() if k != 'config'} for s in specs])
    if df.empty or df.run_id.duplicated().any() or df.seed.nunique() != int(design['n_scenarios']):
        raise AssertionError('Missing or duplicate sweep runs')
    expected = {(float(d),float(c)) for d in design['signaling_delays_ms']
                for c in design['coherence_times_s']}
    for seed, group in df.groupby('seed'):
        if set(zip(group.classical_delay_ms, group.coherence_time_s)) != expected or len(group) != len(expected):
            raise AssertionError(f'Incomplete paired conditions for seed {seed}')
        for key in ('request_start_ms','request_end_ms','request_memory_size',
                    'quantum_link_length_km','scenario_id'):
            if group[key].nunique() != 1:
                raise AssertionError(f'Paired scenario changed {key}')
