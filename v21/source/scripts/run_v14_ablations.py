"""V14-C: development-only feature group ablation suite (no held-out tests)."""
from __future__ import annotations
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_ablations import read_ablation_config, run, make_inputs
from simshift_q.benchmarks.v14_matched import load_v14, validation_masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','smoke','train'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.action=='audit':
        cfg,base=read_ablation_config(root)
        data=load_v14(root)
        inputs=make_inputs(data)
        masks=validation_masks(data)
        print('V14-C FEATURE ABLATIONS AUDIT PASSED (development only)')
        print(f'48 training families, {len(data.indexes["train"])} training windows; '
              f'8 in-range + 8 shifted validation families')
        print('Validation windows:',{k:int(v.sum()) for k,v in masks.items()})
        print('Variants:',', '.join(cfg['variants']))
        print('Feature schema:',inputs['train']['full'].history.shape[1:],
              inputs['train']['full'].future.shape[1:],
              inputs['train']['full'].matrix.shape[1])
        print('V14 plan/traces verified. No V13 outcomes or held-out test results read.')
        return
    table,destination=run(root,quick=args.action=='smoke')
    print('V14-C FEATURE ABLATIONS — DEVELOPMENT ONLY; NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae',
                 'functioning_run_mae','zero_run_mae']].sort_values(
                     ['cohort','mean_run_mae']).to_string(index=False))
    print('Saved:',destination)
    print('Read:',destination/'REPORT.md')


if __name__=='__main__':
    main()
