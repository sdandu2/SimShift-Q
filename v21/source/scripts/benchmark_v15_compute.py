"""V15-E2: controlled warm CPU policy inference, no fitting or simulation."""
from __future__ import annotations
import argparse, hashlib, json, platform, shutil, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path('results/benchmarks/v15_compute_development')
C1=Path('results/benchmarks/v15_foundation_development')
E1=Path('results/benchmarks/v15_foundation_review')
BATCHES=(1,32)
REPEATS=3
WARMUP=5
SEED=31
N=128

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check_hashes(root,ledger):
    if not ledger:raise ValueError('Empty hash ledger')
    for rel,expected in ledger.items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=expected:raise ValueError(f'Hash mismatch: {rel}')

def fixed_indices(n):
    if n<N:raise ValueError('Not enough windows')
    return np.random.default_rng(SEED).choice(n,N,replace=False)

def history_features(x,s):
    return np.concatenate((x.reshape(len(x),-1),s.reshape(len(s),-1)),axis=1).astype(np.float32)

def check_replay(actual,expected,atol=2e-4):
    actual=np.asarray(actual);expected=np.asarray(expected)
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.allclose(actual,expected,rtol=0,atol=atol):raise AssertionError('Checkpoint or policy replay mismatch')
    return float(np.max(np.abs(actual-expected)))

def timed_calls(fn,indices,batch,repeats=REPEATS,warmup=WARMUP):
    """Time calls including feature preparation, conversion and postprocessing in fn."""
    if batch<1 or repeats<1 or warmup<0 or len(indices)%batch:raise ValueError('Invalid timing workload')
    chunks=[indices[i:i+batch] for i in range(0,len(indices),batch)]
    for i in range(warmup):fn(chunks[i%len(chunks)])
    rows=[]
    for repeat in range(repeats):
        for i,ix in enumerate(chunks):
            start=time.perf_counter_ns();result=fn(ix);elapsed=time.perf_counter_ns()-start
            if not np.isfinite(result).all():raise ValueError('Nonfinite timed result')
            rows.append(dict(repeat=repeat,batch_index=i,batch_size=batch,latency_ms=elapsed/1e6))
    return rows

def summarize(rows):
    df=pd.DataFrame(rows);out=[]
    for (name,batch),g in df.groupby(['model','batch_size'],sort=False):
        d=g.latency_ms.to_numpy();out.append(dict(model=name,batch_size=batch,calls=len(d),median_batch_ms=np.median(d),p95_batch_ms=np.quantile(d,.95),mean_batch_ms=d.mean(),windows_per_second=1000*batch/d.mean()))
    return pd.DataFrame(out)

def load(root):
    import torch,joblib
    from simshift_q.benchmarks import v15_foundations as F
    from simshift_q.benchmarks import v15_modular as M
    from simshift_q.benchmarks import v15_transformers as B
    from simshift_q.benchmarks import v15_lightweight as A
    from simshift_q.benchmarks import v14_adaptive as D
    from simshift_q.benchmarks.v13_reliability import predict_zero_risk
    from simshift_q.models.physical_v4 import CountForecastHead
    from simshift_q.models.lightweight_temporal import build_backbone as lightweight
    Q=F.Q;H=F.H
    # All existing reference and training-trace audits remain upstream of inference.
    data,refs,qs=F.load(root)
    p=json.loads((root/C1/'provenance.json').read_text(encoding='utf-8'))
    e=json.loads((root/E1/'provenance.json').read_text(encoding='utf-8'))
    if p['role']!='V15C1_DEVELOPMENT_ONLY' or e['role']!='V15E1_DEVELOPMENT_ONLY' or p['d4_sha256']!=sha(root/Q.OUT/'provenance.json') or e['c1_sha256']!=sha(root/C1/'provenance.json') or e['review_script_sha256']!=sha(root/'scripts/review_v15_foundations.py'):raise AssertionError('Reference provenance differs')
    check_hashes(root,p['source_sha256']);check_hashes(root/C1,p['output_sha256']);check_hashes(root/E1,e['output_sha256'])
    F.read_outputs(root,data)
    x,s=B.inputs(data,'validation');raw=F.history(data);scale=data.scaler;mean=float(scale['target_mean']);std=float(scale['target_std'])
    def read_model(model,path):
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True);return model.eval()
    directpath=root/B.OUT/'models/patchtst_shared.pt';direct=read_model(CountForecastHead(H.SharedPatch(),mean,std,True),directpath)
    tcnpath=root/A.OUT/'models/tcn.pt';tcn=read_model(CountForecastHead(lightweight('tcn'),mean,std,True),tcnpath)
    cond,joint=M.load_models(data,root/H.OUT);condpath=root/H.OUT/'models/conditional.pt';jointpath=root/H.OUT/'models/joint.pt'
    qpath=root/Q.OUT/'quantile.pt';quant=read_model(Q.QuantilePatch(std),qpath)
    dev=root/A.REF/'development/models';riskpath=dev/'risk_history.joblib';basepath=dev/'expert_history.joblib';pospath=dev/'expert_conditional_positive.joblib'
    # Trusted local artifacts, already verified by the frozen-reference audit.
    risk,cal=joblib.load(riskpath);base=joblib.load(basepath);pos=joblib.load(pospath)
    def neural(model,ix):
        with torch.inference_mode():z=model(torch.from_numpy(x[ix]),torch.from_numpy(s[ix])).numpy()
        return B.physical_counts(z,scale,s[ix])
    def risk_input(ix):return history_features(x[ix],s[ix])
    def risk_p(ix):return predict_zero_risk(risk,cal,risk_input(ix))[1]
    def tree(model,ix):
        h=risk_input(ix);h=np.concatenate((h,np.zeros((len(ix),4),dtype=np.float32)),axis=1)
        return D.predict_expert(model,h,scale,s[ix])
    def external(ix):return H.hurdle(neural(direct,ix),neural(cond,ix),risk_p(ix),D.known_eligibility(s[ix]),s[ix])
    def history_hurdle(ix):return H.hurdle(tree(base,ix),tree(pos,ix),risk_p(ix),D.known_eligibility(s[ix]),s[ix])
    def quantiles(ix):
        with torch.inference_mode():return quant(torch.from_numpy(x[ix]),torch.from_numpy(s[ix])).numpy()
    def joint_risk(ix):
        with torch.inference_mode():_,logit=joint(torch.from_numpy(x[ix]),torch.from_numpy(s[ix]));return logit.sigmoid().numpy()
    def count(*models):return sum(p.numel() for model in models for p in model.parameters())
    ledger=pd.read_csv(root/H.OUT/'risk_windows.csv');j=H.align_risk(data,ledger[ledger.risk_variant=='joint_raw'].assign(risk_variant='history'))
    h=H.align_risk(data,ledger)
    policies={
        'rolling_history_quantile':(lambda ix:F.rolling(raw[ix],s[ix]),F.aligned_q(data,pd.read_csv(root/C1/'quantiles.csv'),'rolling_history_quantile'),0,[],'quantiles'),
        'patchtst_shared':(lambda ix:neural(direct,ix),refs['patchtst_shared'],count(direct),[directpath],'point'),
        'patchtst_external_hurdle':(external,refs['patchtst_external_hurdle'],count(direct,cond),[directpath,condpath,riskpath],'point'),
        'patchtst_quantile':(quantiles,qs[Q.MODEL],count(quant),[qpath],'quantiles'),
        'tcn':(lambda ix:neural(tcn,ix),refs['tcn'],count(tcn),[tcnpath],'point'),
        'histgb_history_16':(lambda ix:tree(base,ix),refs['histgb_history_16'],0,[basepath],'point'),
        'hurdle_history':(history_hurdle,refs['hurdle_history'],0,[basepath,pospath,riskpath],'point'),
        'joint_transformer_risk':(joint_risk,j.raw_probability.to_numpy(),count(joint),[jointpath],'risk'),
        'history_risk':(risk_p,h.calibrated_probability.to_numpy(),0,[riskpath],'risk'),
    }
    # Rolling baseline from C1 must match the archived full point ledger too.
    point=pd.read_csv(root/C1/'predictions.csv');ix=data.indexes['validation'];order=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=B.KEYS)
    part=point[point.model=='rolling_history_quantile'].set_index(B.KEYS)
    if part.index.has_duplicates or len(part)!=len(order) or not part.index.difference(order).empty:raise AssertionError('Rolling ledger mismatch')
    check_replay(F.rolling(raw,s)[...,1],part.reindex(order).predicted.to_numpy().reshape(-1,5))
    return policies,len(x)

def run(root):
    import torch
    from threadpoolctl import threadpool_limits,threadpool_info
    root=Path(root).resolve();dest=root/OUT
    if dest.exists():raise FileExistsError(dest)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        policies,n=load(root);indices=fixed_indices(n);rows=[];inventory=[]
        for name,(fn,expected,params,paths,kind) in policies.items():
            # Complete replay using common batch size, then benchmark the same fixed sample.
            allpred=np.concatenate([fn(np.arange(i,min(i+32,n))) for i in range(0,n,32)])
            error=check_replay(allpred,expected,atol=2e-5 if kind=='risk' else 2e-4)
            check_replay(np.concatenate([fn(np.array([i])) for i in indices]),expected[indices],atol=2e-5 if kind=='risk' else 2e-4)
            inventory.append(dict(model=name,output_kind=kind,torch_parameters=params if params else None,checkpoint_bytes=sum(p.stat().st_size for p in set(paths)),replay_max_abs_error=error,checkpoint_files=';'.join(p.relative_to(root).as_posix() for p in paths)))
            for batch in BATCHES:
                rows.extend(dict(model=name,**r) for r in timed_calls(fn,indices,batch))
            print('Verified and timed:',name,flush=True)
        threads=threadpool_info()
    summary=summarize(rows);resource=pd.DataFrame(inventory);foundation=pd.read_csv(root/E1/'foundation_resources.csv')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15e2_',dir=dest.parent))
    try:
        for name,df in [('timings',pd.DataFrame(rows)),('latency_summary',summary),('local_resources',resource),('foundation_recorded',foundation),('sample_indices',pd.DataFrame({'window_index':indices}))]:df.to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        report='# V15-E2 — controlled local CPU inference, development only\n\nNo fitting or simulation. All local policies replay archived results before timing. Same 128 seed-31 validation windows, batch 1 and 32, five warmup calls and three repeats per batch size, four Torch/BLAS threads. Latencies are per batch; throughput is windows per second. Batch-32 p95 is descriptive only (12 measured calls). Includes array slicing, policy-specific feature assembly, tensor conversion, forward passes and count/schedule postprocessing; excludes trace reading, initial common normalization, checkpoint loading and disk output. The external and tree hurdles conservatively evaluate both experts on every call, including fallback windows; joint risk runs the full joint checkpoint. Torch parameter counts exclude classical estimators; checkpoint bytes are serialized disk size, not RAM/VRAM. Foundation timings are archived batch-32 inference, not directly comparable controlled measurements. No memory-usage or GPU claims.\n\n'+summary.to_string(index=False)+'\n\n'+resource.to_string(index=False)+'\n\nRecorded foundation inference (separate protocol):\n'+foundation.to_string(index=False)+'\n'
        (stage/'REPORT.md').write_text(report,encoding='utf-8')
        provenance=dict(role='V15E2_DEVELOPMENT_ONLY',training=False,seed=SEED,device='cpu',torch=str(torch.__version__),python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),numpy=np.__version__,threads=threads,script_sha256=sha(Path(__file__)),c1_sha256=sha(root/C1/'provenance.json'),e1_sha256=sha(root/E1/'provenance.json'),output_sha256={p.name:sha(p) for p in stage.iterdir()})
        (stage/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    print(report);print('Saved:',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);run(p.parse_args().root)
