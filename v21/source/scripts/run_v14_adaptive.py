"""V14-D4: adaptive reliability-aware forecasts, development only."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_adaptive import load_common,prepare,labels,family_ids,run

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['audit','smoke','train']);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.action=='audit':
        d=load_common(root);inputs,_=prepare(d);e,z=labels(d,'train')
        print('V14-D4 AUDIT — DEVELOPMENT ONLY; common D3 origins')
        print('Training windows:',len(e),'eligible:',int(e.sum()),'eligible positive:',int((e & (z==0)).sum()),'families:',len(set(family_ids(d,'train')[e])))
        print('Risk features:',{k:x.shape for k,x in inputs['train']['risk'].items()});return
    table,risk,out=run(root,quick=a.action=='smoke')
    print('V14-D4 DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print('\nELIGIBLE-WINDOW RISK METRICS (pooled, overlapping windows)');print(risk.to_string(index=False))
    print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
