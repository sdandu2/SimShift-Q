"""V14-B development-only classical + PatchTST comparison."""
from __future__ import annotations
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_matched import run, load_v14, validation_masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','smoke','train'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.action=='audit':
        data=load_v14(root)
        groups=validation_masks(data)
        print('V14-B input audit passed: train windows',len(data.indexes['train']),
              '| in-range validation windows',int(groups['validation_in_range'].sum()),
              '| shifted validation windows',int(groups['validation_shift'].sum()))
        print('All 768 V14 trace hashes verified; TRAIN-only normalization; no test data read')
        return
    table, path=run(root,quick=args.action=='smoke')
    print('V14-B MATCHED-INPUT DEVELOPMENT — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae',
                 'functioning_run_mae','zero_run_mae']].to_string(index=False))
    print('Saved:',path)

if __name__=='__main__':
    main()
