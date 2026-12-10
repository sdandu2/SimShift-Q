"""Export isolated model inputs or evaluate full zero-shot predictions."""
import argparse
from pathlib import Path
from simshift_q.benchmarks import v15_foundations as F

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['audit','export','evaluate']);a=p.parse_args();root=Path(__file__).resolve().parents[1];data,refs,qs=F.load(root);print('V15-C1 DEVELOPMENT ONLY — D4 references verified',len(refs)+len(qs),flush=True)
    if a.action=='export':print('Exported:',F.export(root,data))
    if a.action=='evaluate':
        new,meta=F.read_outputs(root,data);r=F.evaluate(data,refs,qs,new);out=F.save(root,r,meta);print(r['cohort'].sort_values(['cohort','mean_run_mae']).to_string(index=False));print('\nACTIVE INTERVAL METRICS\n',r['interval_metrics'].to_string(index=False));print('Saved:',out)
if __name__=='__main__':main()
