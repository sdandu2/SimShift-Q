"""V15-A development only: compare direct temporal forecasters on V14-D3 origins."""
from __future__ import annotations
import json
import platform
from pathlib import Path
import runpy
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import torch
from simshift_q.benchmarks.v14_history import load_common,history_inputs
from simshift_q.benchmarks.v14_matched import load_configuration,validation_masks,score_development,paired_family_gains
from simshift_q.benchmarks.v14_ablations import _validate_run_alignment
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v14_generation import LOCK_FILE,EXPECTED_PLAN_SHA256
from simshift_q.models.lightweight_temporal import ARCHITECTURES,build_backbone
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.feature_training import fit_feature_model,predict_feature_model

SEED=31
REF=Path('results/benchmarks/v14_reference_frozen')
REFERENCES=('histgb_history_16','hurdle_history')
OUT=Path('results/benchmarks/v15_lightweight_development')
LEDGER='data/v14_development/trace_files_sha256.json'
KEYS=['run_id','forecast_origin_bin','horizon_step']
SOURCES=('src/simshift_q/models/lightweight_temporal.py','src/simshift_q/benchmarks/v15_lightweight.py',
         'scripts/run_v15_lightweight.py','src/simshift_q/models/feature_training.py',
         'src/simshift_q/models/physical_v4.py','src/simshift_q/benchmarks/v14_history.py',
         'src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py',
         'src/simshift_q/benchmarks/v13.py','src/simshift_q/benchmarks/v02.py',
         'src/simshift_q/data/coherence_windows_v9.py','src/simshift_q/data/preprocessing.py',
         'src/simshift_q/evaluation/v2_experiment.py','configs/v14_matched_development.yaml',
         'scripts/freeze_v14_reference.py')


def inputs(data,split):
    x,f,_=history_inputs(data,16,split)
    if f[:,:,3:].any() or not np.array_equal(f[:,:,:3],data.future[split]):
        raise AssertionError('Configuration or unknown future information entered inputs')
    # Verify NLinear target anchor has the same normalization as its history channel.
    i=data.scaler['input_columns'].index('new_delivered_pairs')
    for field in ('mean','std'):
        if not np.isclose(data.scaler['feature_'+field][i],data.scaler['target_'+field],rtol=1e-10,atol=1e-10):
            raise AssertionError('Delivery history and target scale differ')
    return x,np.ascontiguousarray(f[:,:,:3])


def align_references(data,ledger):
    """Require exact keys/cohorts/schedule and matching actuals, regardless of row order."""
    ix=data.indexes['validation']; schedule=data.future['validation']
    y=data.arrays['validation']['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    mapping=data.manifests['validation'].set_index('run_id').cohort
    expected=pd.DataFrame(dict(run_id=np.repeat(ix.run_id.to_numpy(),5),
        forecast_origin_bin=np.repeat(ix.forecast_origin_bin.to_numpy(),5),horizon_step=np.tile(np.arange(1,6),len(ix)),
        cohort=np.repeat(ix.run_id.map(mapping).to_numpy(),5),actual=y.reshape(-1),scheduled_active=schedule[:,:,0].reshape(-1)))
    if expected.duplicated(KEYS).any():raise AssertionError('Duplicated current forecast origin')
    expected=expected.set_index(KEYS)
    out={}
    for name in REFERENCES:
        part=ledger[ledger.model==name].set_index(KEYS)
        if part.index.has_duplicates or len(part)!=len(expected) or not part.index.difference(expected.index).empty or not expected.index.difference(part.index).empty:
            raise AssertionError(f'Frozen reference keys differ: {name}')
        part=part.reindex(expected.index)
        if not np.array_equal(part.cohort,expected.cohort) or not np.array_equal(part.scheduled_active,expected.scheduled_active) or not np.allclose(part.actual,expected.actual,rtol=0,atol=2e-5):
            raise AssertionError(f'Frozen reference targets, cohorts or schedule differ: {name}')
        p=part.predicted.to_numpy(np.float32)
        if not np.isfinite(p).all() or (p<0).any() or (p[expected.scheduled_active.to_numpy()==0]!=0).any():
            raise AssertionError(f'Invalid frozen predictions: {name}')
        out[name]=p.reshape(len(ix),5)
    return out


def load_reference(root):
    root=Path(root).resolve()
    # Use the original freeze verifier without duplicating its integrity rules.
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'))
    lock=api['verify'](root)
    dev=root/REF/'development'
    p=json.loads((dev/'provenance.json').read_text(encoding='utf-8'))
    for key,rel in (('generation_lock_sha256',LOCK_FILE),('trace_ledger_sha256',LEDGER)):
        if hash_file(root/rel)!=p[key]:raise AssertionError(f'V14 reference source data changed: {rel}')
    api['check_hashes'](root,p['source_sha256'])
    data=load_common(root)
    old=json.loads((dev/'scaler.json').read_text(encoding='utf-8'))
    if old.keys()!=data.scaler.keys():raise AssertionError('Frozen scaler schema changed')
    for key in old:
        a,b=old[key],data.scaler[key]
        if key in ('feature_mean','feature_std','target_mean','target_std'):
            if not np.allclose(a,b,rtol=1e-9,atol=1e-9):raise AssertionError(f'Frozen scaler changed: {key}')
        elif a!=b:raise AssertionError(f'Frozen scaler changed: {key}')
    refs=align_references(data,pd.read_csv(dev/'predictions.csv'))
    scores,cohort,_,_=score_development(data,refs)
    old_scores=pd.read_csv(dev/'scores.csv').query('model in @REFERENCES')
    check=scores.merge(old_scores,on=['model','run_id','cohort','seed'],suffixes=('_now','_frozen'),validate='one_to_one')
    if len(check)!=len(scores) or len(check)!=len(old_scores) or not np.allclose(check.mae_now,check.mae_frozen,atol=2e-5,rtol=0):raise AssertionError('Frozen MAE reconstruction differs')
    return data,refs,lock


def _cpu_timing(model,x,f):
    """Model forward only on CPU, one thread; no IO/preprocessing or reference timing."""
    old=torch.get_num_threads();model.cpu().eval()
    rows=[]
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            for batch in (1,min(256,len(x))):
                xb,fb=torch.from_numpy(x[:batch]),torch.from_numpy(f[:batch])
                for _ in range(5):model(xb,fb)
                times=[]
                for _ in range(20):
                    start=time.perf_counter();model(xb,fb);times.append((time.perf_counter()-start)*1000)
                rows.append(dict(batch_size=batch,cpu_threads=1,median_forward_ms=float(np.median(times)),p95_forward_ms=float(np.quantile(times,.95)),repeats=len(times)))
    finally:torch.set_num_threads(old)
    return rows


def develop(data,refs,*,quick=False,device=None):
    if set(refs)!=set(REFERENCES):raise AssertionError('Missing matched frozen references')
    train=inputs(data,'train');valid=inputs(data,'validation');mask=validation_masks(data)['validation_in_range']
    cfg=load_configuration(data.root)['candidates']['patchtst_condition']
    params={k:cfg[k] for k in ('learning_rate','weight_decay','batch_size','max_epochs','patience')}
    if quick:params.update(max_epochs=2,patience=2)
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    models={};preds=dict(refs);curves=[];records=[];timings=[]
    for name in ARCHITECTURES:
        torch.manual_seed(SEED)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
        model=CountForecastHead(build_backbone(name),float(data.scaler['target_mean']),float(data.scaler['target_std']),nonnegative=True)
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter()
        print(f'V15-A {name}: training on {device}',flush=True)
        curve,best=fit_feature_model(model,*train,data.arrays['train']['y'],valid[0][mask],valid[1][mask],data.arrays['validation']['y'][mask],device=device,seed=SEED,**params)
        if device.type=='cuda':torch.cuda.synchronize(device)
        seconds=time.perf_counter()-start
        norm=predict_feature_model(model,*valid,device=device)
        preds[name]=physical_counts(norm,data.scaler,data.future['validation'])
        records.append(dict(model=name,best_epoch=int(best),epochs=len(curve),parameters=sum(p.numel() for p in model.parameters()),training_seconds=seconds,training_device=str(device),selection_cohort='validation_in_range'))
        curves.append(curve.assign(model=name))
        timings.extend(dict(model=name,**r) for r in _cpu_timing(model,*valid))
        models[name]=model.cpu()
    scores,cohort,ledger,horizon=score_development(data,preds);_validate_run_alignment(scores,set(preds))
    paired=pd.concat([paired_family_gains(scores,base=ref,comparison=name,n_boot=2000,seed=SEED) for ref in REFERENCES for name in ARCHITECTURES],ignore_index=True)
    origins=pd.concat([data.indexes[s].assign(cohort=data.indexes[s].run_id.map(data.manifests[s].set_index('run_id').cohort)) for s in ('train','validation')],ignore_index=True)
    return dict(models=models,scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,paired_gains=paired,
                learning_curve=pd.concat(curves,ignore_index=True),checkpoints=pd.DataFrame(records),cpu_timing=pd.DataFrame(timings),origins=origins,scaler=data.scaler,params=params,quick=quick)


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15a_',dir=dest.parent))
    try:
        (stage/'models').mkdir()
        for name,model in result['models'].items():torch.save(model.cpu().state_dict(),stage/'models'/f'{name}.pt')
        for name in ('scores','cohort','predictions','horizon_mae','paired_gains','learning_curve','checkpoints','cpu_timing','origins'):
            result[name].to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        (stage/'scaler.json').write_text(json.dumps(result['scaler'],indent=2,sort_keys=True)+'\n',encoding='utf-8')
        # Preserve numeric learning curves and a portable, noninteractive PNG.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
        for ax,(name,g) in zip(axes.flat,result['learning_curve'].groupby('model')):
            ax.plot(g.epoch,g.train_mse,label='Train');ax.plot(g.epoch,g.val_mse,label='In-range validation');ax.set(title=name,xlabel='Epoch',ylabel='Normalized MSE');ax.legend()
        fig.savefig(stage/'learning_curves.png',dpi=160);plt.close(fig)
        lines=['# V15-A: lightweight temporal forecasters (development only)','',
               'Four schedule-conditioned adaptations: DLinear (moving average 5), NLinear (last-delivery anchor), causal residual TCN (32 channels, dilations 1/2/4) and GRU (32 hidden units). Fixed seed 31; common 16-bin history, five-bin forecast, origins 24–45. Same normalized MSE training, nonnegative head and in-range checkpoint selection as V14 PatchTST. No configuration inputs. References are exact archived V14-E predictions, not retrained models.',
               'The smoke run trains for two epochs but compares against full frozen references; not an accuracy comparison. Full run uses the V14 neural budget (maximum 45 epochs, patience 9). No tuning sweep or claim of equal capacity. Shifted validation was repeatedly examined during development; no new independent evidence. Paired family intervals are exploratory, unadjusted.',
               'CPU timing measures only neural forward passes at one thread; excludes feature preparation, transfer and postprocessing. No classical model or full-system latency comparison yet. Timing and training times depend on hardware. DLinear/NLinear are schedule-conditioned multivariate adaptations, not published implementation reproductions.','',
               '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.6f} | {r.mean_run_active_mae:.6f} | {r.functioning_run_mae:.6f} | {r.zero_run_mae:.6f} |')
        lines+=['','See paired_gains.csv, checkpoints.csv, cpu_timing.csv, learning_curves.png and origins.csv.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        prov=dict(role='V15_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST',v14_plan_sha256=EXPECTED_PLAN_SHA256,seed=SEED,quick_smoke=result['quick'],history_bins=16,horizon_bins=5,forecast_origin_bins=[24,45],training_settings=result['params'],
                  reference_lock_sha256=hash_file(root/REF/'lock.json'),trace_ledger_sha256=hash_file(root/LEDGER),generation_lock_sha256=hash_file(root/LOCK_FILE),
                  software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),
                  source_sha256={p:hash_file(root/p) for p in SOURCES},output_sha256={p.relative_to(stage).as_posix():hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False):
    if destination(root,quick).exists():raise FileExistsError('Existing V15-A results; refuse overwrite')
    data,refs,_=load_reference(root)
    result=develop(data,refs,quick=quick)
    return result['cohort'],result['checkpoints'],save(root,result)
