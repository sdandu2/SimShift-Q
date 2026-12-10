"""V15-B: matched transformer adaptations with verified V14-E / V15-A references."""
from __future__ import annotations
import json,platform,runpy,shutil,tempfile,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from simshift_q.benchmarks.v15_lightweight import (load_reference as load_v14_reference, inputs, _cpu_timing,
    REFERENCES as V14_REFERENCES, REF, LEDGER, OUT as A_OUT, KEYS, SOURCES as A_SOURCES, SEED)
from simshift_q.models.lightweight_temporal import ARCHITECTURES as A_ARCHITECTURES
from simshift_q.models.transformer_temporal import ARCHITECTURES,build_backbone
from simshift_q.benchmarks.v14_matched import load_configuration,validation_masks,score_development,paired_family_gains
from simshift_q.benchmarks.v14_ablations import _validate_run_alignment
from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v14_generation import LOCK_FILE,EXPECTED_PLAN_SHA256
from simshift_q.models.physical_v4 import CountForecastHead
from simshift_q.models.feature_training import fit_feature_model,predict_feature_model

REFERENCES=(*V14_REFERENCES,*A_ARCHITECTURES)
OUT=Path('results/benchmarks/v15_transformer_development')
SOURCES=(*A_SOURCES,'src/simshift_q/models/transformer_temporal.py','src/simshift_q/models/feature_patchtst.py',
         'src/simshift_q/benchmarks/v15_transformers.py','scripts/run_v15_transformers.py')

def resolve_device(device=None):
    if device in (None,'auto'):device='cuda' if torch.cuda.is_available() else 'cpu'
    result=torch.device(device)
    if result.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in this Python environment. Run device audit or select cpu.')
    if result.type not in ('cpu','cuda'):raise ValueError('Expected cpu or cuda')
    return result

def device_report():
    import sys
    return dict(python=sys.executable,torch=str(torch.__version__),compiled_cuda=torch.version.cuda,
                cuda_available=torch.cuda.is_available(),device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cpu_threads=torch.get_num_threads())

def align_v15a(data,refs,ledger):
    if set(refs)!=set(V14_REFERENCES) or set(ledger.model)!=set(REFERENCES):
        raise AssertionError('Missing or unexpected V15-A references')
    ix=data.indexes['validation'];schedule=data.future['validation'];actual=data.arrays['validation']['y']*float(data.scaler['target_std'])+float(data.scaler['target_mean'])
    mapping=data.manifests['validation'].set_index('run_id').cohort
    expected=pd.DataFrame(dict(run_id=np.repeat(ix.run_id.to_numpy(),5),forecast_origin_bin=np.repeat(ix.forecast_origin_bin.to_numpy(),5),
        horizon_step=np.tile(np.arange(1,6),len(ix)),cohort=np.repeat(ix.run_id.map(mapping).to_numpy(),5),
        actual=actual.reshape(-1),scheduled_active=schedule[:,:,0].reshape(-1))).set_index(KEYS)
    if expected.index.has_duplicates:raise AssertionError('Duplicate current keys')
    out={}
    for name in REFERENCES:
        part=ledger[ledger.model==name].set_index(KEYS)
        if part.index.has_duplicates or len(part)!=len(expected) or not part.index.difference(expected.index).empty or not expected.index.difference(part.index).empty:
            raise AssertionError(f'V15-A prediction key mismatch: {name}')
        part=part.reindex(expected.index)
        if not np.array_equal(part.cohort,expected.cohort) or not np.array_equal(part.scheduled_active,expected.scheduled_active) or not np.allclose(part.actual,expected.actual,rtol=0,atol=2e-5):
            raise AssertionError(f'V15-A truth or schedule mismatch: {name}')
        p=part.predicted.to_numpy(np.float32).reshape(len(ix),5)
        if not np.isfinite(p).all() or (p<0).any() or (p[schedule[:,:,0]==0]!=0).any():raise AssertionError(f'Invalid V15-A prediction: {name}')
        if name in refs and not np.allclose(p,refs[name],rtol=0,atol=1e-6):raise AssertionError(f'V14 frozen forecast differs: {name}')
        out[name]=p
    return out

def load_reference(root):
    root=Path(root).resolve();data,refs,lock=load_v14_reference(root)
    folder=root/A_OUT;prov=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
    if (prov.get('role')!='V15_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST' or prov.get('quick_smoke') is not False or
        prov.get('seed')!=SEED or prov.get('history_bins')!=16 or prov.get('horizon_bins')!=5 or
        prov.get('forecast_origin_bins')!=[24,45] or prov.get('v14_plan_sha256')!=EXPECTED_PLAN_SHA256):
        raise AssertionError('Expected full V15-A development run, not smoke')
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'))
    if set(prov['source_sha256'])!=set(A_SOURCES):raise AssertionError('V15-A source ledger incomplete')
    if not {'predictions.csv','scores.csv','scaler.json'}.issubset(prov['output_sha256']):raise AssertionError('V15-A output ledger incomplete')
    api['check_hashes'](folder,prov['output_sha256']);api['check_hashes'](root,prov['source_sha256'])
    for key,path in [('reference_lock_sha256',REF/'lock.json'),('trace_ledger_sha256',LEDGER),('generation_lock_sha256',LOCK_FILE)]:
        if prov[key]!=hash_file(root/path):raise AssertionError(f'V15-A provenance mismatch: {key}')
    cfg=load_configuration(root)['candidates']['patchtst_condition']
    if prov['training_settings']!={k:cfg[k] for k in ('learning_rate','weight_decay','batch_size','max_epochs','patience')}:raise AssertionError('V15-A training budget differs')
    old=json.loads((folder/'scaler.json').read_text(encoding='utf-8'))
    if old.keys()!=data.scaler.keys():raise AssertionError('V15-A scaler schema differs')
    for k in old:
        if k in ('feature_mean','feature_std','target_mean','target_std'):
            if not np.allclose(old[k],data.scaler[k],atol=1e-9,rtol=1e-9):raise AssertionError(f'Scaler changed: {k}')
        elif old[k]!=data.scaler[k]:raise AssertionError(f'Scaler changed: {k}')
    refs=align_v15a(data,refs,pd.read_csv(folder/'predictions.csv'))
    scores=score_development(data,refs)[0];old_scores=pd.read_csv(folder/'scores.csv')
    check=scores.merge(old_scores,on=['model','run_id','cohort','seed'],suffixes=('_now','_archived'),validate='one_to_one')
    if len(check)!=len(scores) or len(check)!=len(old_scores) or not np.allclose(check.mae_now,check.mae_archived,atol=2e-5,rtol=0):
        raise AssertionError('V15-A archived scores differ')
    return data,refs,lock

def develop(data,refs,*,quick=False,device=None):
    if set(refs)!=set(REFERENCES):raise AssertionError('Missing matched frozen references')
    train=inputs(data,'train');valid=inputs(data,'validation');mask=validation_masks(data)['validation_in_range']
    cfg=load_configuration(data.root)['candidates']['patchtst_condition']
    params={k:cfg[k] for k in ('learning_rate','weight_decay','batch_size','max_epochs','patience')}
    if quick:params.update(max_epochs=2,patience=2)
    device=resolve_device(device)
    models={};preds=dict(refs);curves=[];records=[];timings=[]
    for name in ARCHITECTURES:
        torch.manual_seed(SEED)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
        model=CountForecastHead(build_backbone(name),float(data.scaler['target_mean']),float(data.scaler['target_std']),nonnegative=True)
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter()
        print(f'V15-B {name}: training on {device}',flush=True)
        curve,best=fit_feature_model(model,*train,data.arrays['train']['y'],valid[0][mask],valid[1][mask],data.arrays['validation']['y'][mask],device=device,seed=SEED,**params)
        if device.type=='cuda':torch.cuda.synchronize(device)
        seconds=time.perf_counter()-start
        norm=predict_feature_model(model,*valid,device=device)
        preds[name]=physical_counts(norm,data.scaler,data.future['validation'])
        records.append(dict(model=name,best_epoch=int(best),epochs=len(curve),parameters=sum(p.numel() for p in model.parameters()),training_seconds=seconds,training_device=str(device),cpu_threads=torch.get_num_threads(),selection_cohort='validation_in_range'))
        curves.append(curve.assign(model=name))
        timings.extend(dict(model=name,**r) for r in _cpu_timing(model,*valid))
        models[name]=model.cpu()
    scores,cohort,ledger,horizon=score_development(data,preds);_validate_run_alignment(scores,set(preds))
    pairs=[(ref,name) for ref in REFERENCES for name in ARCHITECTURES]
    pairs.extend(('patchtst_legacy',name) for name in ARCHITECTURES if name!='patchtst_legacy')
    paired=pd.concat([paired_family_gains(scores,base=ref,comparison=name,n_boot=2000,seed=SEED) for ref,name in pairs],ignore_index=True)
    origins=pd.concat([data.indexes[s].assign(cohort=data.indexes[s].run_id.map(data.manifests[s].set_index('run_id').cohort)) for s in ('train','validation')],ignore_index=True)
    return dict(models=models,scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,paired_gains=paired,
                learning_curve=pd.concat(curves,ignore_index=True),checkpoints=pd.DataFrame(records),cpu_timing=pd.DataFrame(timings),origins=origins,scaler=data.scaler,params=params,quick=quick)


def destination(root,quick):return Path(root)/OUT.with_name(OUT.name+('_smoke' if quick else ''))


def save(root,result):
    root=Path(root).resolve();dest=destination(root,result['quick'])
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15b_',dir=dest.parent))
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
        lines=['# V15-B: matched transformer forecasters (development only)','',
               'Four attention-based candidates: legacy V14-D3 PatchTST (retrained), shared patch encoder with horizon queries, inverted variable-token transformer, and TFT-lite (variable selection, LSTM, gated history attention). These are task-specific adaptations, not exact paper implementations. Fixed seed 31; common 16-bin history, five-bin forecast, origins 24–45. Same normalized MSE, nonnegative head and in-range checkpoint selection as V15-A. No configuration inputs. References use exact archived V14-E and verified V15-A full-run predictions.',
               'The smoke run trains for two epochs but compares against full frozen references; not an accuracy comparison. Full run uses the V14 neural budget (maximum 45 epochs, patience 9). No tuning sweep or claim of equal capacity. Shifted validation was repeatedly examined during development; no new independent evidence. Paired family intervals are exploratory, unadjusted.',
               'CPU timing measures only neural forward passes at one thread; excludes feature preparation, transfer and postprocessing. No classical model or full-system latency comparison yet. Timing and training times depend on hardware. No attention-weight interpretability claim. Training is a single seed and fixed budget, not a hyperparameter sweep.','',
               '| Cohort | Model | MAE | Active MAE | Functioning MAE | Zero MAE |','|---|---|---:|---:|---:|---:|']
        for r in result['cohort'].sort_values(['cohort','mean_run_mae']).itertuples(index=False):lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.6f} | {r.mean_run_active_mae:.6f} | {r.functioning_run_mae:.6f} | {r.zero_run_mae:.6f} |')
        lines+=['','See paired_gains.csv, checkpoints.csv, cpu_timing.csv, learning_curves.png and origins.csv.','']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        prov=dict(role='V15B_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST',v14_plan_sha256=EXPECTED_PLAN_SHA256,seed=SEED,quick_smoke=result['quick'],history_bins=16,horizon_bins=5,forecast_origin_bins=[24,45],training_settings=result['params'],
                  reference_lock_sha256=hash_file(root/REF/'lock.json'),v15a_provenance_sha256=hash_file(root/A_OUT/'provenance.json'),trace_ledger_sha256=hash_file(root/LEDGER),generation_lock_sha256=hash_file(root/LOCK_FILE),
                  software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__),
                  source_sha256={p:hash_file(root/p) for p in SOURCES},output_sha256={p.relative_to(stage).as_posix():hash_file(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest


def run(root,*,quick=False,device=None):
    if destination(root,quick).exists():raise FileExistsError('Existing V15-B results; refuse overwrite')
    data,refs,_=load_reference(root)
    result=develop(data,refs,quick=quick,device=device)
    return result['cohort'],result['checkpoints'],save(root,result)
