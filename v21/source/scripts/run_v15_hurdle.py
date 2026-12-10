"""V15-D1: development-only transformer hurdle comparison."""
import argparse,json
from pathlib import Path
import torch
from simshift_q.benchmarks import v15_hurdle as H
from simshift_q.benchmarks.v15_transformers import device_report,resolve_device

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('device','audit','smoke','train'));p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');p.add_argument('--cpu-threads',type=int,default=4);a=p.parse_args()
    if a.cpu_threads<1:p.error('CPU threads must be positive')
    torch.set_num_threads(a.cpu_threads);print(json.dumps(device_report(),indent=2),flush=True)
    if a.action=='device':return
    root=Path(__file__).resolve().parents[1];device=resolve_device(a.device)
    if a.action=='audit':
        d,refs,risk,lock=H.load_reference(root);e,z=H.labels(d,'train');print('V15-D1 AUDIT PASSED — DEVELOPMENT ONLY; reviewed V15-B and V14 reference aligned');print('Training windows:',len(e),'eligible:',e.sum(),'eligible positive:',(e&(z==0)).sum(),'references:',tuple(refs),'risk rows:',len(risk));return
    r,out=H.run(root,quick=a.action=='smoke',device=device);print('V15-D1 DEVELOPMENT ONLY — NOT HELD-OUT RESULTS');print(r['cohort'][['cohort','model','mean_run_mae','mean_run_active_mae','functioning_run_mae','zero_run_mae']].sort_values(['cohort','mean_run_mae']).to_string(index=False));print(r['risk_metrics'].to_string(index=False));print('Saved:',out);print('Report:',out/'REPORT.md')
if __name__=='__main__':main()
