"""V13-E locked 480-run independent confirmation: seal / verify / generate / evaluate."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v13_confirmation import (
    EXPECTED_PLAN_SHA256, seal_runner, verify_runner, generate, verify_traces, evaluate,
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','seal','verify','generate','check-traces','evaluate'))
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--limit',type=int,help='Optional generate-only subset size for resumable dry run; cannot be evaluated')
    args=parser.parse_args()
    root=args.root.resolve()
    if args.limit is not None and args.stage!='generate':
        parser.error('--limit is only allowed for generate')
    if args.stage=='plan':
        from simshift_q.benchmarks.v13_freeze import verify_v13
        from simshift_q.benchmarks.v13_confirmation import _specs
        verify_v13(root); specs=_specs(root)
        print(f'Plan verified: {len(specs)} runs, {len({s["seed"] for s in specs})} families, SHA256 {EXPECTED_PLAN_SHA256}')
        print('No simulations performed. Run `seal` before `generate`.')
    elif args.stage=='seal':
        lock=seal_runner(root)
        print('V13-E runner sealed BEFORE test generation; SHA256:',lock['scenario_plan_sha256'])
    elif args.stage=='verify':
        lock=verify_runner(root)
        print('V13-D freeze + V13-E runner source verified:',lock['scenario_plan_sha256'])
    elif args.stage=='generate':
        status=generate(root,limit=args.limit)
        print('V13 generation status:',status)
        if not status['complete']:
            print('This is an incomplete infrastructure run. Run generate without --limit to finish; DO NOT evaluate it.')
    elif args.stage=='check-traces':
        manifest=verify_traces(root)
        print(f'All {len(manifest)} V13 traces checked against frozen manifest and hash ledger.')
    else:
        output=evaluate(root)
        print('V13 SINGLE FROZEN CONFIRMATION — 480 runs / 40 scenario families')
        print(output['summary'].round(4).to_string(index=False))
        print('\nPREDECLARED JOINT-SHIFT PAIRED GAINS (positive favors candidate)')
        print(output['paired'].round(4).to_string(index=False))
        print('Saved:',output['results_directory'])


if __name__=='__main__':main()
