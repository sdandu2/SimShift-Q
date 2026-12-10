"""Train a separate risk-only transformer and calibrate on held training families."""
import argparse
from pathlib import Path
import torch
from simshift_q.benchmarks import v15_calibration as C

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('audit','smoke','train'));a=p.parse_args();torch.set_num_threads(4)
    result,out=C.run(Path(__file__).resolve().parents[1],a.action)
    if result is not None:
        print(result['cohort'][['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
        print('\nRISK METRICS (eligible overlapping windows)\n',result['risk_metrics'].to_string(index=False));print('\nFAMILY-PAIRED BRIER GAINS\n',result['risk_paired_gains'].to_string(index=False));print('Saved:',out)
if __name__=='__main__':main()
