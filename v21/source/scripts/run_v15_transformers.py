"""V15-B matched transformer development, with explicit device diagnostics."""
import argparse,json
from pathlib import Path
import torch
from simshift_q.benchmarks.v15_transformers import load_reference,inputs,run,ARCHITECTURES,device_report,resolve_device

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('device','audit','smoke','train'))
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--cpu-threads',type=int,default=4)
    args=p.parse_args();root=Path(__file__).resolve().parents[1]
    if args.cpu_threads<1: p.error('--cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    print(json.dumps(device_report(),indent=2),flush=True)
    if args.action=='device':return
    device=resolve_device(args.device)
    if args.action=='audit':
        data,refs,lock=load_reference(root)
        print('V15-B AUDIT PASSED — DEVELOPMENT ONLY; V14 and V15-A references aligned')
        print('Models:',ARCHITECTURES,'References:',tuple(refs),'Protected reference files:',len(lock['files']))
        for s in ('train','validation'):
            x,f=inputs(data,s);print(s,'history',x.shape,'schedule',f.shape)
        return
    table,checkpoints,out=run(root,quick=args.action=='smoke',device=device)
    print('V15-B DEVELOPMENT ONLY — NOT HELD-OUT RESULTS')
    print(table[['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False))
    print(checkpoints.to_string(index=False));print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
