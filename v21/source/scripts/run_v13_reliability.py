"""V13-C: build risk-calibrated V9 development diagnostics. Never touches V13 test."""
from pathlib import Path
import argparse
from simshift_q.benchmarks.v13_reliability import v13_reliability_development


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    scores=v13_reliability_development(args.root)
    print('V13-C V9 DEVELOPMENT ONLY — NOT V13 TEST EVIDENCE')
    print(scores[['model','mean_run_mae','functioning_run_mae','zero_run_mae']].round(4).to_string(index=False))
    print('Read:',args.root/'results/benchmarks/v13_v9_reliability_dev/REPORT.md')

if __name__=='__main__':main()
