"""V15-A: matched lightweight temporal baselines; development only."""
import argparse
from pathlib import Path
from simshift_q.benchmarks.v15_lightweight import load_reference,inputs,run,ARCHITECTURES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','smoke','train'))
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if args.action=='audit':
        data,refs,lock=load_reference(root)
        print('V15-A AUDIT PASSED — DEVELOPMENT ONLY; frozen V14 references aligned')
        print('Models:',ARCHITECTURES,'References:',tuple(refs),'Protected reference files:',len(lock['files']))
        for s in ('train','validation'):
            x,f=inputs(data,s);print(s,'history',x.shape,'schedule',f.shape)
        return
    table,checkpoints,out=run(root,quick=args.action=='smoke')
    print('V15-A DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print(checkpoints.to_string(index=False));print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
