"""Isolated zero-shot foundation inference. No validation outcomes are read."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, re, time
from pathlib import Path
from importlib.metadata import version
import numpy as np
MODELS={'chronos2':('amazon/chronos-2','chronos-forecasting','2.2.2'), 'timesfm25':('google/timesfm-2.5-200m-pytorch','timesfm','2.0.2')}

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def checked_context(path):
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!={'history'}:raise ValueError('Only delivery history allowed')
        x=f['history']
    if x.ndim!=2 or x.shape[1]!=16 or len(x)==0 or not np.isfinite(x).all() or (x<0).any() or not np.array_equal(x,np.rint(x)):raise ValueError('Invalid raw count history')
    return x.astype(np.float32)

def chronos_quantiles(model,x,batch):
    q,_=model.predict_quantiles(list(x),prediction_length=5,quantile_levels=[.1,.5,.9],batch_size=batch,cross_learning=False)
    out=[]
    for t in q:
        a=t.detach().cpu().float().numpy()
        if a.shape!=(1,5,3):raise ValueError(f'Unexpected Chronos shape {a.shape}')
        out.append(a[0])
    return np.stack(out)

def timesfm_quantiles(model,x,batch):
    _,q=model.forecast(horizon=5,inputs=list(x))
    q=np.asarray(q)
    if q.shape!=(len(x),5,10):raise ValueError(f'Unexpected TimesFM shape {q.shape}')
    return q[:,:,[1,5,9]]

def run(input_path,output,model_name,device,batch,smoke=False,revision=None):
    if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    from huggingface_hub import HfApi,snapshot_download
    torch.set_num_threads(4);torch.manual_seed(31)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    repo,pkg,expected=MODELS[model_name]
    if version(pkg)!=expected:raise RuntimeError(f'Expected {pkg}=={expected}, got {version(pkg)}')
    if output.exists():raise FileExistsError(output)
    x=checked_context(input_path)
    if smoke:x=x[:min(8,len(x))]
    # Resolve once, use immutable hub revision, record weights and runtime versions.
    rev=revision or HfApi().model_info(repo).sha
    if not re.fullmatch(r'[0-9a-f]{40}',rev or ''):raise ValueError('Expected immutable Hub commit SHA')
    snapshot=Path(snapshot_download(repo,revision=rev,allow_patterns=['*.json','*.safetensors','*.safetensors.index.json']))
    weights={p.relative_to(snapshot).as_posix():sha(p) for p in sorted(snapshot.rglob('*.safetensors'))}
    if not weights:raise RuntimeError('No safetensors weights downloaded')
    if model_name=='chronos2':
        from chronos import BaseChronosPipeline
        model=BaseChronosPipeline.from_pretrained(str(snapshot),device_map=device,torch_dtype=torch.float32,local_files_only=True)
        fn=chronos_quantiles; params=sum(p.numel() for p in model.model.parameters())
    else:
        import timesfm
        model=timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(snapshot),torch_compile=False)
        model.compile(timesfm.ForecastConfig(max_context=32,max_horizon=128,normalize_inputs=True,use_continuous_quantile_head=True,force_flip_invariance=True,infer_is_positive=True,fix_quantile_crossing=True,per_core_batch_size=batch))
        fn=timesfm_quantiles;params=sum(p.numel() for p in model.model.parameters())
    model.model.eval(); actual=str(next(model.model.parameters()).device)
    if actual.split(':')[0]!=device:raise RuntimeError(f'Requested {device}, model on {actual}')
    # Before full inference, check short-context compatibility and independent-window batching.
    probe=np.stack([np.arange(16,dtype=np.float32),np.tile(np.array([0.,3.,0.,1.],dtype=np.float32),4)])
    with torch.inference_mode():
        together=fn(model,probe,batch);alone=np.concatenate([fn(model,a[None,:],batch) for a in probe])
    if together.shape!=(2,5,3) or not np.isfinite(together).all() or not np.allclose(together,alone,atol=2e-3,rtol=2e-3):raise RuntimeError("Short-context / independent-batch preflight failed")
    print(f"{model_name}: real checkpoint smoke and independent-batch preflight passed",flush=True)
    chunks=[];start=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(x),batch):
            a=fn(model,x[i:i+batch],batch)
            if a.shape!=(len(x[i:i+batch]),5,3) or not np.isfinite(a).all():raise ValueError('Invalid foundation output')
            chunks.append(a.astype(np.float32))
            if i%(batch*20)==0:print(f'{model_name}: {min(i+batch,len(x))}/{len(x)}',flush=True)
    if device=='cuda':torch.cuda.synchronize()
    q=np.concatenate(chunks);seconds=time.perf_counter()-start
    output.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(model=model_name,repo=repo,revision=rev,weights_sha256=weights,input_sha256=sha(input_path),worker_sha256=sha(Path(__file__)),smoke=smoke,device=actual,parameters=params,batch_size=batch,forecast_seconds=seconds,python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,package=pkg,package_version=expected,dependencies={d.metadata['Name']:d.version for d in __import__('importlib.metadata',fromlist=['distributions']).distributions() if d.metadata['Name']})
    # Exclusive file creation, no overwrite. Raw outputs (no postprocessing).
    with output.open('xb') as f:np.savez_compressed(f,quantiles=q,metadata=np.array(json.dumps(meta,sort_keys=True)))
    print('Saved:',output)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',choices=MODELS);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--batch',type=int,default=32);p.add_argument('--smoke',action='store_true');p.add_argument('--revision');p.add_argument('--revision-from',type=Path);a=p.parse_args()
    if a.batch<1:raise ValueError('Batch must be positive')
    if a.revision_from:
        if a.revision:raise ValueError('Choose only one revision source')
        with np.load(a.revision_from,allow_pickle=False) as f:m=json.loads(f['metadata'].item())
        if m['model']!=a.model or m['input_sha256']!=sha(a.input) or m['smoke'] is not True:raise ValueError('Smoke provenance differs')
        a.revision=m['revision']
    run(a.input,a.output,a.model,a.device,a.batch,a.smoke,a.revision)
if __name__=='__main__':main()
