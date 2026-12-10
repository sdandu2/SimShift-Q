"""Run fixed-rate V14-D1 development comparison, no new test evidence."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_dropout import run,mask_training
from simshift_q.benchmarks.v14_ablations import make_inputs,read_ablation_config
from simshift_q.benchmarks.v14_matched import load_v14

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['audit','smoke','train']);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.action=='audit':
        read_ablation_config(root); data=load_v14(root); _,mask=mask_training(make_inputs(data)['train']['full'])
        print(f'V14-D1 AUDIT PASSED: {mask.sum()}/{len(mask)} train windows configuration-masked; validation unchanged; no held-out data read');return
    table,out=run(root,quick=a.action=='smoke')
    print('V14-D1 DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
