"""Export verified V17-B summary tables to a versioned read-only UI data contract."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
from verify_v18_release import verify, PROVENANCE

TABLES = {
    'summary': ('summary.csv', {'mean'}, {'physical_groups'}),
    'paired': ('paired.csv', {'gain', 'ci_low', 'ci_high'}, {'physical_groups', 'wins'}),
    'physical_mean_losses': ('physical_mean_losses.csv', {'value'}, set()),
    'physical_seed_losses': ('physical_seed_losses.csv', {'value'}, set()),
    'risk_operating_points': ('risk_operating_points.csv', {'threshold', 'sensitivity', 'fpr', 'precision', 'ap', 'auroc', 'brier', 'log_loss'}, {'windows', 'positives', 'tp', 'fp', 'fn', 'tn'}),
}


def number(value, cast):
    if value is None or value.strip().lower() in ('', 'nan', 'na', 'null', 'inf', '-inf'):
        return None
    result = cast(value)
    return result if math.isfinite(result) else None


def build(archive):
    primary = verify(archive)
    with zipfile.ZipFile(archive) as z:
        p = json.loads(z.read('provenance.json'))
        data = {'schema_version': '1.0', 'mode': 'frozen_independent_confirmation',
                'verification_scope': 'archive output and recorded source integrity only',
                'primary': primary, 'provenance_sha256': PROVENANCE,
                'reference_lock_sha256': p['reference_lock_sha256'], 'plan_sha256': p['plan_sha256'],
                'complete_sha256': p['complete_sha256'], 'selection': p['selection'],
                'training_seeds': p['training_seeds'], 'risk_thresholds': p['risk_thresholds'],
                'tables': {}}
        for key, (name, floats, ints) in TABLES.items():
            with z.open(name) as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8'))
                rows = []
                if not (floats | ints).issubset(reader.fieldnames or []):
                    raise ValueError('Unexpected CSV schema: ' + name)
                for row in reader:
                    for k in floats: row[k] = number(row[k], float)
                    for k in ints: row[k] = number(row[k], int)
                    rows.append(row)
                data['tables'][key] = {'source': name, 'source_sha256': p['output_sha256'][name], 'row_count': len(rows), 'rows': rows}
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    payload = (json.dumps(build(args.archive), ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode('utf-8')
    target = args.out.resolve()
    if target == args.archive.resolve():
        raise ValueError('Output cannot replace source archive')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError('Output exists with different content; choose a new path')
    else:
        with target.open('xb') as f: f.write(payload)
    print('V18 UI DATA EXPORT VERIFIED:', target, 'SHA256:', hashlib.sha256(payload).hexdigest())


if __name__ == '__main__':
    main()
