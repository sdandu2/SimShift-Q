"""Metadata-only V14-A limitations audit; does not call the simulator."""
from pathlib import Path
from simshift_q.benchmarks.v14_audit import OUTPUT, preflight

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    info = preflight(root)
    print('V14-A LIMITATIONS PREFLIGHT — METADATA ONLY')
    for split in ('train', 'validation'):
        item = info['v9'][split]
        print(f"Archived V9 {split}: {item['families']} families, {item['runs']} runs, "
              f"{item['forecast_windows']} overlapping windows, "
              f"link lengths {item['quantum_link_lengths_km']} km")
    new = info['v14']
    print(f"Proposed V14 development: {new['train_families']} train families + "
          f"{new['validation_families']} validation families, "
          f"{new['runs']} planned runs; plan SHA256 {new['plan_sha256']}")
    print(f'Report: {root / OUTPUT / "REPORT.md"}')
    print('NOT FROZEN. No V14 simulations generated, no models trained, no V13 test evidence read.')
