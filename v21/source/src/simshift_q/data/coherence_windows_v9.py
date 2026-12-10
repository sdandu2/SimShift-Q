"""Run-isolated forecast windows and training-only statistics for Dataset V9."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from simshift_q.data.preprocessing import window_one_run
from simshift_q.simulation.trace_export import validate_trace


def prepare_v9_windows(manifest: pd.DataFrame, root: Path, *, input_columns: list[str],
                       target_column: str, lookback: int, horizon: int, stride: int = 1):
    required={'run_id','split','seed','classical_delay_ms','coherence_time_s','raw_csv','n_bins'}
    if not required.issubset(manifest.columns) or manifest.run_id.duplicated().any():
        raise ValueError('Invalid manifest')
    if not {'train','validation'}.issubset(set(manifest.split)) or not set(manifest.split).issubset({'train','validation','test'}):
        raise ValueError('Expected train and validation splits')
    seeds={s:set(manifest.loc[manifest.split==s,'seed']) for s in ('train','validation','test')}
    if any(seeds[a] & seeds[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise AssertionError('Seed leakage')
    traces={}
    for r in manifest.itertuples(index=False):
        trace=pd.read_csv(Path(root)/r.raw_csv)
        validate_trace(trace,int(r.n_bins))
        if trace.run_id.nunique()!=1 or str(trace.run_id.iloc[0]) != str(r.run_id):
            raise AssertionError('Run ID provenance mismatch')
        traces[r.run_id]=trace
    train=manifest.loc[manifest.split=='train']
    feat=np.concatenate([traces[k][input_columns].to_numpy(float) for k in train.run_id])
    targets=np.concatenate([traces[k][target_column].to_numpy(float) for k in train.run_id])
    fmean=feat.mean(axis=0); fstd=feat.std(axis=0); fstd[fstd<1e-8]=1
    ymean=float(targets.mean()); ystd=float(targets.std()) or 1.
    arrays={}; indexes={}
    for split, group in manifest.groupby('split', sort=False):
        XX=[]; YY=[]; II=[]
        for r in group.itertuples(index=False):
            x,y,i=window_one_run(traces[r.run_id],input_columns=input_columns,
                                 target_column=target_column,lookback=lookback,
                                 horizon=horizon,stride=stride)
            i['seed']=int(r.seed); i['split']=split
            i['classical_delay_ms']=float(r.classical_delay_ms)
            i['coherence_time_s']=float(r.coherence_time_s)
            XX.append(x); YY.append(y);II.append(i)
        raw_x=np.concatenate(XX); raw_y=np.concatenate(YY)
        arrays[split]={'X':((raw_x-fmean)/fstd).astype(np.float32),
                       'y':((raw_y-ymean)/ystd).astype(np.float32)}
        indexes[split]=pd.concat(II,ignore_index=True)
        if not (indexes[split].first_target_bin == indexes[split].forecast_origin_bin+1).all():
            raise AssertionError('Target includes observed history')
    scaler=dict(input_columns=list(input_columns),target_column=target_column,
        feature_mean=fmean.tolist(),feature_std=fstd.tolist(),
        target_mean=ymean,target_std=ystd,fit_split='train',
        lookback_bins=int(lookback),horizon_bins=int(horizon),stride_bins=int(stride))
    return arrays,indexes,scaler


def transform_v9_test(manifest: pd.DataFrame, root: Path, scaler: dict):
    """Apply the existing training-only normalizer to untouched test runs."""
    if manifest.empty or set(manifest.split) != {'test'} or manifest.run_id.duplicated().any():
        raise ValueError('Expected test-only runs')
    xs=[]; ys=[]; indexes=[]
    for r in manifest.itertuples(index=False):
        trace=pd.read_csv(Path(root)/r.raw_csv)
        validate_trace(trace,int(r.n_bins))
        if trace.run_id.nunique()!=1 or trace.run_id.iloc[0]!=r.run_id:
            raise AssertionError('Trace provenance mismatch')
        x,y,index=window_one_run(trace,input_columns=scaler['input_columns'],
            target_column=scaler['target_column'], lookback=int(scaler['lookback_bins']),
            horizon=int(scaler['horizon_bins']),stride=int(scaler['stride_bins']))
        for key in ('seed','classical_delay_ms','coherence_time_s'):
            index[key]=getattr(r,key)
        index['split']='test'
        xs.append(x); ys.append(y); indexes.append(index)
    mean=np.asarray(scaler['feature_mean']); std=np.asarray(scaler['feature_std'])
    X=np.concatenate(xs);Y=np.concatenate(ys)
    return {'X':((X-mean)/std).astype(np.float32),
            'y':((Y-scaler['target_mean'])/scaler['target_std']).astype(np.float32)}, pd.concat(indexes,ignore_index=True)
