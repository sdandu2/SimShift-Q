"""Compose verified D1 checkpoints, with no retraining or calibration."""
import argparse
from pathlib import Path
import torch
from simshift_q.benchmarks import v15_modular as M

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('audit','evaluate'));a=p.parse_args();torch.set_num_threads(4)
    r,out=M.run(Path(__file__).resolve().parents[1],audit=a.action=='audit')
    print('V15-D2 CHECKPOINT REPLAY VERIFIED — DEVELOPMENT ONLY',r['replay'])
    if out is not None:
        print(r['cohort'][['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False));print('Saved:',out)
if __name__=='__main__':main()
