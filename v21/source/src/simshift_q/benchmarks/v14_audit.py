"""V14-A: read-only V9 limitations audit and metadata-only training expansion.

Never imports/calls SeQUeNCe, never reads V12/V13 test outcomes or fits a model.
Preserves earlier checkpoints, traces, freeze/provenance and research results.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from simshift_q.benchmarks.v12 import _build_cohort_specs, hash_file, plan_digest

PLAN_CONFIG = Path('configs/v14_training_expansion_draft.yaml')
V9_DIR = Path('data/processed/dataset_v9_coherence_aware')
OUTPUT = Path('results/benchmarks/v14_preflight')
EXPECTED_COHORT_SIZES = {'train': 48, 'validation_in_range': 8, 'validation_shift': 8}


def _read_manifest(root: Path, split: str) -> pd.DataFrame:
    path = root / V9_DIR / f'{split}_run_manifest.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing archived V9 {split} manifest: {path}')
    data = pd.read_csv(path)
    required = {'run_id', 'seed', 'split', 'total_delivered_pairs',
                'quantum_link_length_km', 'request_memory_size',
                'classical_delay_ms', 'coherence_time_s', 'n_bins'}
    if not required.issubset(data) or data.empty or data.run_id.duplicated().any():
        raise ValueError(f'Malformed V9 {split} manifest')
    if set(data.split) != {split} or data.seed.isna().any() or data.n_bins.ne(50).any():
        raise AssertionError(f'V9 {split} has unexpected metadata or binning')
    return data


def audit_v9(root: Path) -> dict:
    """Audit only the original train and validation manifests; no test labels."""
    root = Path(root)
    train = _read_manifest(root, 'train')
    val = _read_manifest(root, 'validation')
    if set(train.seed) & set(val.seed) or set(train.run_id) & set(val.run_id):
        raise AssertionError('Train/validation must be disjoint by seed and run')
    out = {}
    for label, data, expected_seeds in (
        ('train', train, 4), ('validation', val, 2),
    ):
        n = data.seed.nunique()
        if n != expected_seeds or len(data) != expected_seeds * 12:
            raise AssertionError(f'Unexpected V9 {label} scenario structure')
        if not data.groupby('seed').size().eq(12).all():
            raise AssertionError(f'Incomplete historical V9 family in {label}')
        out[label] = {
            'families': int(n),
            'runs': int(len(data)),
            'forecast_windows': int(len(data) * 30),
            'zero_run_count': int((data.total_delivered_pairs == 0).sum()),
            'zero_run_fraction': float((data.total_delivered_pairs == 0).mean()),
            'quantum_link_lengths_km': sorted(map(float, data.quantum_link_length_km.unique())),
            'request_memory_sizes': sorted(map(int, data.request_memory_size.unique())),
            'signaling_delays_ms': sorted(map(float, data.classical_delay_ms.unique())),
            'coherence_times_s': sorted(map(float, data.coherence_time_s.unique())),
            'forecast_time_resolution_ms': 5,
            'simulation_duration_ms': 250,
            'history_ms': 80,
            'forecast_horizon_ms': 25,
        }
    return out


def _historical_seed_ids(root: Path) -> set[int]:
    """Read only metadata; include V12 & V13 manifests and frozen plan seeds."""
    found: set[int] = set()
    for path in (root / 'data').rglob('*manifest.csv'):
        if 'v14_' in str(path.relative_to(root)).lower():
            continue
        cols = pd.read_csv(path, usecols=lambda c: c == 'seed')
        if 'seed' in cols:
            found.update(map(int, cols.seed.dropna()))
    # Explicitly reserve V13 scenario seeds even if its traces are archived elsewhere.
    v13_plan = root / 'configs/v13_confirmation_draft.yaml'
    if not v13_plan.is_file():
        raise FileNotFoundError(v13_plan)
    old = yaml.safe_load(v13_plan.read_text(encoding='utf-8'))
    for cohort in old['cohorts'].values():
        a = int(cohort['first_seed'])
        found.update(range(a, a + int(cohort['n_scenarios'])))
    return found



def _balanced_family_settings(group: dict) -> dict[int, tuple[float, int, int, int]]:
    """Seeded, near-factorial coverage independent of simulator outcomes.

    The 48-family training design covers *every* allowed link × memory pair
    at least once (42 cells), with one additional pair per link value.
    Eight-family validation sets cycle across all listed link and memory levels.
    Request windows are sampled evenly across permissible start/end pairs.
    """
    n = int(group['n_scenarios'])
    rng = np.random.default_rng(int(group['design_seed']))
    links = list(map(float, group['quantum_link_length_km']))
    sizes = list(map(int, group['request_memory_size']))
    if len(set(links)) != len(links) or len(set(sizes)) != len(sizes):
        raise ValueError('Duplicate link/memory candidate in V14 balanced design')
    if n >= len(links) * len(sizes):
        pairs = list(product(links, sizes))
        extras = n - len(pairs)
        for i in range(extras):
            pairs.append((links[i % len(links)], sizes[i % len(sizes)]))
    else:
        link_cycle = (links * ((n + len(links) - 1) // len(links)))[:n]
        size_cycle = (sizes * ((n + len(sizes) - 1) // len(sizes)))[:n]
        rng.shuffle(link_cycle); rng.shuffle(size_cycle)
        pairs = list(zip(link_cycle, size_cycle))
    rng.shuffle(pairs)
    windows = [(int(start), int(end)) for start in group['request_start_ms']
               for end in group['request_end_ms']
               if int(end) - int(start) >= int(group['min_request_duration_ms'])]
    if not windows:
        raise ValueError('No valid request windows in V14 balanced design')
    chosen_windows = (windows * ((n + len(windows) - 1) // len(windows)))[:n]
    rng.shuffle(chosen_windows)
    return {int(group['first_seed']) + i: (*pairs[i], *chosen_windows[i]) for i in range(n)}

def draft_plan(root: Path, *, extra_reserved: set[int] | None = None) -> tuple[pd.DataFrame, str, dict]:
    """Build 768 metadata rows; 0 simulations, 0 generated traces, 0 test labels."""
    root = Path(root).resolve()
    path = root / PLAN_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (cfg.get('status') != 'draft_metadata_only_no_simulations'
            or set(cfg.get('cohorts', {})) != set(EXPECTED_COHORT_SIZES)):
        raise ValueError('Invalid V14 metadata-only proposal')
    base = yaml.safe_load((root / cfg['base_config']).read_text(encoding='utf-8'))
    fc = cfg['forecasting']
    if (float(base['simulation']['time_bin_ms']) != 5
            or float(base['simulation']['duration_ms']) != 250
            or [int(fc[k]) for k in ('history_bins', 'horizon_bins', 'windows_per_run_expected')]
            != [16, 5, 30]):
        raise AssertionError('Unexpected source simulation/forecast window definition')
    specs = []
    for name, group in cfg['cohorts'].items():
        if int(group['n_scenarios']) != EXPECTED_COHORT_SIZES[name]:
            raise AssertionError('V14 cohort family count changed unexpectedly')
        split = group['split']
        if split != ('train' if name == 'train' else 'validation'):
            raise AssertionError(f'Incorrect V14 split for {name}')
        delay = list(map(float, group['signaling_delays_ms']))
        coherence = list(map(float, group['coherence_times_s']))
        if (len(set(delay)) != 3 or len(set(coherence)) != 4 or len(delay) != 3
                or len(coherence) != 4 or min(delay + coherence) <= 0
                or not np.isfinite(delay + coherence).all()):
            raise AssertionError('V14 requires a complete 3×4 condition grid')
        items = _build_cohort_specs(base, cfg['experiment_prefix'], name,
                                    group, delay, coherence)
        balanced = _balanced_family_settings(group)
        for item in items:
            item['split'] = split
            link, memory, start, end = balanced[item['seed']]
            item.update(quantum_link_length_km=link, request_memory_size=memory,
                        request_start_ms=start, request_end_ms=end)
            sim = item['config']['simulation']
            sim.update(quantum_link_length_km=link, request_memory_size=memory,
                       request_start_ms=start, request_end_ms=end)
            if not (0 < sim['request_start_ms'] < sim['request_end_ms'] < 250):
                raise AssertionError('Request time exceeds SeQUeNCe simulation bounds')
        specs.extend(items)
    rows = pd.DataFrame([{k: v for k, v in s.items() if k != 'config'} for s in specs])
    if len(rows) != 768 or rows.run_id.duplicated().any() or rows.seed.nunique() != 64:
        raise AssertionError('Incomplete or duplicated V14 expansion plan')
    if not set(rows.seed).isdisjoint(_historical_seed_ids(root) | (extra_reserved or set())):
        raise AssertionError('V14 seed collides with past experiments or reserved seeds')
    for cohort, part in rows.groupby('cohort'):
        families = part.drop_duplicates('seed')
        group = cfg['cohorts'][cohort]
        if (families.quantum_link_length_km.nunique() != len(group['quantum_link_length_km'])
                or families.request_memory_size.nunique() != len(group['request_memory_size'])):
            raise AssertionError(f'Incomplete static configuration coverage: {cohort}')
        if cohort == 'train':
            combos = set(zip(families.quantum_link_length_km, families.request_memory_size))
            expected = set(product(map(float, group['quantum_link_length_km']),
                                   map(int, group['request_memory_size'])))
            if not expected.issubset(combos):
                raise AssertionError('Training families must cover every link×memory combination')
    for (cohort, seed), family in rows.groupby(['cohort', 'seed']):
        corresponding = cfg['cohorts'][cohort]
        expected = {(float(d), float(c))
                    for d in corresponding['signaling_delays_ms']
                    for c in corresponding['coherence_times_s']}
        observed = set(zip(family.classical_delay_ms, family.coherence_time_s))
        if len(family) != 12 or expected != observed:
            raise AssertionError(f'Incomplete paired grid for {cohort} {seed}')
        for key in ('request_start_ms', 'request_end_ms',
                    'request_memory_size', 'quantum_link_length_km'):
            if family[key].nunique() != 1:
                raise AssertionError(f'Nonpaired scenario setting: {key}')
    return rows, plan_digest(specs), cfg


def _canonical_newlines(value: str) -> str:
    """Compare audit content across Linux and Windows without hiding data edits.

    pandas.to_csv() defaults to CRLF on Windows. V14-A's original text-mode
    writer could translate CRLF a second time to CRCRLF. Normalize only newline
    representation, preserving every other character and every data row.
    """
    return value.replace('\r\r\n', '\n').replace('\r\n', '\n').replace('\r', '\n')


def _write_once(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canonical = _canonical_newlines(value)
    if path.is_file():
        # newline='' is essential: universal newline translation would turn
        # a historical CRCRLF into two LF characters before we can recognize it.
        with path.open('r', encoding='utf-8', newline='') as fh:
            existing = fh.read()
        if _canonical_newlines(existing) != canonical:
            raise FileExistsError(f'Existing V14 audit differs; will not overwrite {path}')
        return  # Historical audit artifacts are never silently rewritten.
    # Write platform-independent LF to avoid text-mode double translation.
    with path.open('x', encoding='utf-8', newline='') as fh:
        fh.write(canonical)


def render_report(v9: dict, planned: pd.DataFrame, digest: str) -> str:
    stages = planned.groupby(['cohort', 'split'], sort=False).agg(
        families=('seed', 'nunique'), runs=('run_id', 'size')).reset_index()
    lines = [
        '# SimShift-Q V14-A — Read-only limitations audit', '',
        '**Status:** metadata-only development proposal; NOT frozen, NOT generated, NOT a test.', '',
        '## Historical V9 training foundation', '',
        f"- Training: **{v9['train']['families']} independent families**, "
        f"{v9['train']['runs']} runs, {v9['train']['forecast_windows']} overlapping windows.",
        f"- Validation: **{v9['validation']['families']} independent families**, "
        f"{v9['validation']['runs']} runs, {v9['validation']['forecast_windows']} overlapping windows.",
        f"- Training link lengths: {v9['train']['quantum_link_lengths_km']} km; "
        f"validation: {v9['validation']['quantum_link_lengths_km']} km.",
        f"- Zero-throughput runs: train {v9['train']['zero_run_count']}/{v9['train']['runs']}, "
        f"validation {v9['validation']['zero_run_count']}/{v9['validation']['runs']}.",
        '- Observation: 16 × 5 ms = 80 ms; forecast: 5 × 5 ms = 25 ms; simulation: 250 ms.', '',
        '## Proposed new DEVELOPMENT data', '',
        '| Cohort | Split | Independent families | Paired simulation runs |',
        '|---|---|---:|---:|',
    ]
    for row in stages.itertuples(index=False):
        lines.append(f'| {row.cohort} | {row.split} | {row.families} | {row.runs} |')
    lines += ['', f'- **Total: {len(planned)} metadata-only planned runs; {planned.seed.nunique()} families.**',
              f'- Draft scenario-plan SHA256: `{digest}`',
              '- Conditions are paired within each seed-defined family.',
        '- Training covers all 42 allowed link-length × memory-allocation pairs; each link length occurs in eight families.',
              '- All seeds must remain disjoint from earlier V9–V13 manifests and V13 plan.',
              '', '## Critical implementation boundaries', '',
              '1. **Do not** generate these simulations until design review and a versioned data-generation lock.',
              '2. Fit new normalizers on V14 **train** only; never refit archived V9 or V13 scalers.',
              '3. Use complete scenario families as evaluation, bootstrap, and model-selection units.',
              '4. Present active-only MAE, functioning/zero-run MAE and reliability with overall MAE.',
              '5. In V14-B, match information and training budgets before architecture comparisons.',
              '   Ablate configuration-only, history-only, schedule-only and full-information models.',
              '6. Keep V12/V13 results read-only and outside V14 candidate training and tuning.',
              '7. This is all still a three-router, single-request, 250-ms simulator design.',
              '8. Reserve a separate, **not-yet-defined** new-seed test after V14 model selection.',
              '', '## Reproduction', '',
              'Run `python scripts/audit_v14.py` from the project root.',
              'This audit only reads historical metadata and writes V14 planning artifacts.', '',
    ]
    return '\n'.join(lines)


def preflight(root: Path) -> dict:
    root = Path(root).resolve()
    v9 = audit_v9(root)
    frame, digest, cfg = draft_plan(root)
    out = root / OUTPUT
    inputs = [root / PLAN_CONFIG, root / cfg['base_config'],
              root / 'configs/v13_confirmation_draft.yaml',
              root / V9_DIR / 'train_run_manifest.csv',
              root / V9_DIR / 'validation_run_manifest.csv']
    metadata = {
        'status': 'V14_AUDIT_ONLY_NO_SIMULATION_NO_FIT_NO_TEST',
        'v9': v9,
        'v14': {'plan_sha256': digest, 'runs': int(len(frame)),
                'families': int(frame.seed.nunique()),
                'train_families': int(frame.loc[frame.split == 'train', 'seed'].nunique()),
                'validation_families': int(frame.loc[frame.split == 'validation', 'seed'].nunique())},
        'input_sha256': {str(path.relative_to(root)).replace('\\', '/'): hash_file(path)
                         for path in inputs},
    }
    _write_once(out / 'planned_scenarios.csv', frame.to_csv(index=False))
    _write_once(out / 'audit.json', json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    _write_once(out / 'REPORT.md', render_report(v9, frame, digest))
    return metadata
