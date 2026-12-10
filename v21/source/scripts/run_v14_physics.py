"""V14-D2 matched-width timing-ratio development experiment."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_physics import prepare,run,VARIANTS
from simshift_q.benchmarks.v14_matched import load_v14

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['audit','smoke','train']);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.action=='audit':
        data=load_v14(root);inputs,scaler=prepare(data)
        print('V14-D2 AUDIT PASSED — development only; train-only timing-ratio scaling')
        print('Variants:',', '.join(VARIANTS));print('Train windows:',len(inputs['train']['timing_ratios'].matrix));print('Physics feature names:',scaler['feature_names']);return
    table,out=run(root,quick=a.action=='smoke')
    print('V14-D2 DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
