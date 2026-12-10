"""Evaluate direct noncrossing quantile transformer forecasts."""
import argparse
from pathlib import Path
import torch
from simshift_q.benchmarks import v15_quantiles as Q

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('audit','smoke','train'));a=p.parse_args();torch.set_num_threads(4)
    r,out=Q.run(Path(__file__).resolve().parents[1],a.action)
    if r is not None:
        print(r['cohort'].sort_values(['cohort','mean_run_mae']).to_string(index=False));print('\nACTIVE INTERVAL METRICS\n',r['interval_metrics'].to_string(index=False));print('\nFAMILY PAIRED INTERVAL GAINS\n',r['interval_paired'].to_string(index=False));print('Saved:',out)
if __name__=='__main__':main()
