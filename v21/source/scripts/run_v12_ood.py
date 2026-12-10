"""Freeze, smoke-test, generate and evaluate the preregistered V12 OOD benchmark."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v12 import (
    freeze_models, generate_v12, evaluate_v12, verify_bundle,
    make_v12_specs, historic_seeds,
)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['plan','freeze','smoke','generate','evaluate','audit'])
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=ap.parse_args()
    root=args.root.resolve()
    if args.stage=='plan':
        specs=make_v12_specs(root,prohibited_seeds=historic_seeds(root))
        print(f'Proposed V12 plan: {len(specs)} runs across {len({s["seed"] for s in specs})} '
              'scenario families; no simulations or training run')
    elif args.stage=='freeze':
        lock=freeze_models(root)
        print(f'V12 freeze complete. Plan SHA256: {lock["plan_sha256"]}')
    elif args.stage=='audit':
        obj=verify_bundle(root)
        print('Freeze integrity VERIFIED; plan:',obj['plan_sha256'])
    elif args.stage=='smoke':
        df=generate_v12(root,smoke=True)
        print('SMOKE complete:',len(df),'runs; none count toward V12 test metrics')
    elif args.stage=='generate':
        df=generate_v12(root)
        print('V12 test traces complete:',len(df),'runs across',df.seed.nunique(),'families')
    else:
        result=evaluate_v12(root)
        print('\nV12 SINGLE FROZEN EVALUATION — 30 families / 360 runs')
        print(result['summary'].round(4).to_string(index=False))
        print('\nPAIRED FAMILY-BOOTSTRAP DIFFERENCES VS PATCHTST (positive = candidate better)')
        print(result['paired_gains'].round(4).to_string(index=False))
        print('\nSaved:',root/'results/benchmarks/v12_ood_test')


if __name__=='__main__':
    main()
