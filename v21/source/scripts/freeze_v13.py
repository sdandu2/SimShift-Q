"""Create and verify the V13 model/protocol freeze; never run test simulations."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v13_freeze import preflight,freeze_v13,verify_v13


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('preflight','freeze','verify'))
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    method={'preflight':preflight,'freeze':freeze_v13,'verify':verify_v13}[args.stage]
    result=method(args.root)
    if args.stage=='preflight':
        print(f"V13 PREFLIGHT PASSED: {result['n_runs']} planned runs / {result['n_families']} independent families")
        print('Primary candidate:',result['candidate'])
        print('Test plan SHA256:',result['plan_sha256'])
    else:
        print('V13',args.stage.upper(),'VERIFIED')
        print('Plan SHA256:',result['scenario_plan_sha256'])
        print('Primary:',result['selection']['model_decisions']['primary'])
        print('Model files:',len(result['bundle_artifacts_sha256']))
        print('NO V13 test simulations were generated or evaluated')


if __name__=='__main__':
    main()
