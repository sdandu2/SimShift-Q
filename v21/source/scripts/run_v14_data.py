"""V14-A2 version-locked DEVELOPMENT data runner: plan, seal, verify, generate, check, report."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_generation import (
    EXPECTED_PLAN_SHA256, _plan, seal, verify, generate, verify_traces, data_report,
)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan','seal','verify','generate','check-traces','report'))
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--limit',type=int,help='Generation-only partial run (1..767); not a dataset')
    args=p.parse_args()
    if args.limit is not None and args.stage!='generate':
        p.error('--limit applies only to generate')
    root=args.root.resolve()
    if args.stage=='plan':
        _,frame,digest=_plan(root)
        print(f'V14 DEVELOPMENT plan verified: {len(frame)} runs / {frame.seed.nunique()} families; SHA256 {digest}')
        print('No simulations run. This is TRAIN/VALIDATION, not held-out testing.')
    elif args.stage=='seal':
        lock=seal(root)
        print('V14 DEVELOPMENT generator SEALED before new traces:',lock['scenario_plan_sha256'])
    elif args.stage=='verify':
        lock=verify(root)
        print('V14 DEVELOPMENT generator and V13 integrity locks VERIFIED:',lock['scenario_plan_sha256'])
    elif args.stage=='generate':
        result=generate(root,limit=args.limit)
        print('V14 generation status:',result)
    elif args.stage=='check-traces':
        frame=verify_traces(root)
        print(f'V14 data VERIFIED: {len(frame)} runs / {frame.seed.nunique()} families / 2307 protected files')
    else:
        stats,report=data_report(root)
        print('V14 DEVELOPMENT COHORT QA (not held-out test results)')
        print(stats.round(4).to_string(index=False))
        print('Report:',report)


if __name__=='__main__':
    main()
