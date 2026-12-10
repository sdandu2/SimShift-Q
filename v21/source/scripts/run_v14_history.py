"""V14-D3 development: history length comparison on common forecast origins."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v14_history import load_common,history_inputs,run,LENGTHS

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['audit','smoke','train']);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.action=='audit':
        d=load_common(root)
        print('V14-D3 COMMON-ORIGIN AUDIT — DEVELOPMENT ONLY')
        print('Common origins: 24–45 inclusive; 22 windows per run; history bins:',LENGTHS)
        for s in ('train','validation'):
            print(s,len(d.indexes[s]),'windows', [history_inputs(d,l,s)[2].shape for l in LENGTHS])
        return
    table,out=run(root,quick=a.action=='smoke')
    print('V14-D3 DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
