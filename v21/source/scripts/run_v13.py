"""V13 Phase A/B: audited V9 development and draft of a fresh 480-run design.

No V13 simulation generation or held-out evaluation is included in this patch.
"""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v13 import audit_v9_and_plan, save_confirmation_plan, evaluate_v13_development


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['audit','plan','smoke','dev'])
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=ap.parse_args()
    root=args.root.resolve()
    if args.stage=='audit':
        audit=audit_v9_and_plan(root)
        print('V13 TRAINING AUDIT PASSED; V9 train',audit['samples']['train'],
              'V9 validation',audit['samples']['validation'])
        print('No V13 test outcomes read; source hashes saved in results/benchmarks/v13_preflight/')
    elif args.stage=='plan':
        design=save_confirmation_plan(root)
        print('V13 DRAFT PLAN:',design['n_runs'],'runs /',design['n_scenario_families'],
              'families; SHA256:',design['test_plan_sha256'])
        print('Not frozen: no V13 test simulations should be generated yet')
    else:
        quick=args.stage=='smoke'
        result=evaluate_v13_development(root,quick=quick)
        print('\nV13 V9 DEVELOPMENT '+('SMOKE' if quick else 'FULL')+' — NOT HELD-OUT RESULTS')
        print(result.round(4).to_string(index=False))
        print('Saved:',root/('results/benchmarks/v13_v9_development_smoke' if quick
                              else 'results/benchmarks/v13_v9_development'))

if __name__=='__main__':main()
