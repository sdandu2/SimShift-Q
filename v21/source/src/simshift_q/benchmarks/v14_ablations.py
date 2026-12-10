"""V14-C: train-from-scratch information-group ablations on V14 development data.

Never uses V13 test *outcomes*, V14 validation-shift for checkpoint selection,
or any future target labels as inputs. Every variant retains schedule, fixed
output gating, data splits, training-only scaling, and fixed hyperparameters.

These are DEVELOPMENT ablations, not randomized causal interventions or a new
held-out evaluation. Feature masking can create constant unused inputs, which
is intentional and consistent across classical/neural comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import yaml

from simshift_q.benchmarks.v02 import physical_counts
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import feature_selection, condition_inputs, _candidate_models
from simshift_q.benchmarks.v14_generation import EXPECTED_PLAN_SHA256, LOCK_FILE
from simshift_q.benchmarks.v14_matched import (
    load_v14, load_configuration, score_development, _train_patchtst,
    validation_masks, CONFIG_PATH as BASE_CONFIG, SCORED_COHORTS,
)

CONFIG_PATH = Path('configs/v14_feature_ablations.yaml')
OUTPUT_DIR = Path('results/benchmarks/v14_feature_ablations')
VARIANTS = (
    'full', 'schedule_only', 'history_plus_schedule',
    'configuration_plus_schedule', 'no_delivery_history',
    'no_router_memory_history', 'no_coherence_configuration',
)
PATCH_VARIANTS = (
    'full', 'schedule_only', 'history_plus_schedule',
    'configuration_plus_schedule',
)
CLASSICAL = ('histgb_condition', 'lightgbm_condition')
# The V14-B interface has five history channels, and five future steps of
# [3 known schedule features, 4 origin-time network configuration features].
HISTORY_WIDTH = 5
FUTURE_WIDTH = 7
SCHEDULE_WIDTH = 3
COHERENCE_FUTURE_COLUMN = SCHEDULE_WIDTH + 1


@dataclass(frozen=True)
class ModelInputs:
    history: np.ndarray
    future: np.ndarray
    matrix: np.ndarray


def read_ablation_config(root: Path) -> tuple[dict, dict]:
    root=Path(root).resolve()
    cfg=yaml.safe_load((root/CONFIG_PATH).read_text(encoding='utf-8'))
    baseline=load_configuration(root)
    if (cfg.get('status') != 'V14_DEVELOPMENT_ABLATION_NOT_TEST'
        or cfg.get('source_data_plan_sha256') != EXPECTED_PLAN_SHA256
        # YAML stores a canonical repository-relative POSIX path on every OS.
        or cfg.get('baseline_config') != BASE_CONFIG.as_posix()
        or cfg.get('seed') != baseline['seed'] or cfg.get('seed') != 31
        or cfg.get('selection_cohort') != 'validation_in_range'
        or tuple(cfg.get('report_cohorts',())) != SCORED_COHORTS
        or tuple(cfg.get('variants',())) != VARIANTS
        or tuple(cfg.get('patchtst_variants',())) != PATCH_VARIANTS
        or tuple(cfg.get('classical_models',())) != CLASSICAL
        or int(cfg['bootstrap']['family_resamples']) < 100
        or int(cfg['bootstrap']['seed']) != 31):
        raise AssertionError('V14-C information ablation protocol changed')
    return cfg,baseline


def ablate_features(history: np.ndarray, future: np.ndarray, variant: str) -> ModelInputs:
    """Group masking with a fixed feature interface; 0 means TRAIN mean after scaling.

    `future[:,:,:3]` is forecast-origin-known scheduling and is NEVER masked,
    including the deterministic scheduled-inactive output gate.
    """
    if variant not in VARIANTS:
        raise ValueError(f'Unknown ablation {variant}')
    if (history.ndim != 3 or history.shape[1:] != (16,HISTORY_WIDTH)
        or future.shape != (len(history),5,FUTURE_WIDTH)
        or not np.isfinite(history).all() or not np.isfinite(future).all()):
        raise ValueError('Unexpected V14-B input shape or nonfinite values')
    h=np.array(history,dtype=np.float32,copy=True)
    f=np.array(future,dtype=np.float32,copy=True)
    if variant in ('schedule_only','configuration_plus_schedule'):
        h.fill(0.)
    elif variant == 'no_delivery_history':
        h[:,:, (0,4)]=0.
    elif variant == 'no_router_memory_history':
        h[:,:,1:4]=0.
    if variant in ('schedule_only','history_plus_schedule'):
        f[:,:,SCHEDULE_WIDTH:]=0.
    elif variant == 'no_coherence_configuration':
        f[:,:,COHERENCE_FUTURE_COLUMN]=0.
    # Preserve the *actual* future-known schedule from the input, identically
    # for all variants, including inactive positions.
    if not np.array_equal(f[:,:,:SCHEDULE_WIDTH],future[:,:,:SCHEDULE_WIDTH]):
        raise AssertionError('Ablation changed the public request schedule')
    if not np.allclose(f[:,:,SCHEDULE_WIDTH:], f[:,0:1,SCHEDULE_WIDTH:],atol=1e-5,rtol=0):
        raise AssertionError('Known configuration varied within forecast horizon')
    matrix=np.concatenate((h.reshape(len(h),-1),
                           f[:,:,:SCHEDULE_WIDTH].reshape(len(h),-1),
                           f[:,0,SCHEDULE_WIDTH:]),axis=1).astype(np.float32)
    if matrix.shape != (len(h),16*5+5*3+4) or not np.isfinite(matrix).all():
        raise AssertionError('Invalid tabular ablation feature shape')
    return ModelInputs(h,f,matrix)


def make_inputs(data) -> dict[str,dict[str,ModelInputs]]:
    """Derive from origin-time features ONLY; reject any changed baseline layout."""
    baseline=load_configuration(data.root)
    selection=feature_selection(data,baseline)
    inputs={}
    for split in ('train','validation'):
        history,future,matrix=condition_inputs(data.arrays[split]['X'],
                                                data.future[split],selection)
        check=ablate_features(history,future,'full')
        if not np.allclose(matrix,check.matrix,rtol=0,atol=1e-6):
            raise AssertionError('V14-C full inputs differ from V14-B')
        inputs[split]={v:ablate_features(history,future,v) for v in VARIANTS}
    return inputs


def _validate_run_alignment(scores: pd.DataFrame, expected_models: set[str]) -> None:
    if (set(scores.model)!=expected_models or
        set(scores.cohort)!=set(SCORED_COHORTS) or
        scores.duplicated(['model','run_id']).any()):
        raise AssertionError('Missing models, cohorts or duplicated run scores')
    reference=set(scores.loc[scores.model==next(iter(expected_models)),'run_id'])
    for model,group in scores.groupby('model'):
        if set(group.run_id)!=reference:
            raise AssertionError(f'Ablations were evaluated on different runs: {model}')


def paired_removal_effects(scores: pd.DataFrame, *, n_boot: int, seed: int) -> pd.DataFrame:
    """Masked-minus-full MAE, positive = removal harmed performance.

    Resample independent scenario families (not the windows within them).
    These development intervals are exploratory and unadjusted.
    """
    if n_boot < 100:
        raise ValueError('Need at least 100 bootstrap replicates')
    # Across cohorts, every candidate/ablation must be present under the
    # same name, even when an entire cohort accidentally loses a column.
    availability=[set(scores.loc[scores.cohort==c,'model']) for c in SCORED_COHORTS]
    if not availability[0] or any(s!=availability[0] for s in availability[1:]):
        raise AssertionError('Missing paired models across validation cohorts')
    result=[]
    for cohort in SCORED_COHORTS:
        sub=scores.loc[scores.cohort==cohort]
        pivot=sub.pivot(index=['seed','run_id'],columns='model',values='mae')
        if pivot.isna().any().any():
            raise AssertionError('Missing paired ablation scores')
        algos=sorted({m.split('__')[0] for m in pivot.columns})
        for algo in algos:
            ref=f'{algo}__full'
            if ref not in pivot:
                raise AssertionError(f'No full reference for {algo}')
            for variant in VARIANTS:
                target=f'{algo}__{variant}'
                if variant=='full' or target not in pivot:
                    continue
                per_run=pivot[target]-pivot[ref]
                per_family=per_run.groupby(level='seed').mean().to_numpy(float)
                rng=np.random.default_rng(seed)
                draws=per_family[rng.integers(0,len(per_family),(n_boot,len(per_family)))].mean(axis=1)
                result.append({
                    'cohort':cohort,'architecture':algo,'variant':variant,
                    'masked_minus_full_mae':float(per_family.mean()),
                    'family_fraction_removal_harms':float(np.mean(per_family>0)),
                    'families':int(len(per_family)),
                    'ci_lower_95':float(np.quantile(draws,.025)),
                    'ci_upper_95':float(np.quantile(draws,.975)),
                    'bootstrap_replicates':int(n_boot),
                    'interpretation':'exploratory V14 development; not causal or held-out',
                })
    return pd.DataFrame(result)


def paired_architecture_effects(scores: pd.DataFrame, *, n_boot: int,seed: int) -> pd.DataFrame:
    """Positive HistGB-minus-PatchTST MAE implies PatchTST better."""
    rows=[]
    for cohort in SCORED_COHORTS:
        pivot=scores.loc[scores.cohort==cohort].pivot(
            index=['seed','run_id'],columns='model',values='mae')
        # Smoke uses a predeclared smaller variant subset. A model may be
        # omitted ONLY if both reference and candidate are absent.
        for variant in PATCH_VARIANTS:
            hist=f'histgb_condition__{variant}'
            patch=f'patchtst_condition__{variant}'
            if hist not in pivot and patch not in pivot:
                continue
            if hist not in pivot or patch not in pivot or pivot[[hist,patch]].isna().any().any():
                raise AssertionError('Missing matched PatchTST/HistGB pairs')
            family=(pivot[hist]-pivot[patch]).groupby(level='seed').mean().to_numpy(float)
            rng=np.random.default_rng(seed)
            draws=family[rng.integers(0,len(family),(n_boot,len(family)))].mean(axis=1)
            rows.append({'cohort':cohort,'variant':variant,'histgb_minus_patchtst_mae':float(family.mean()),
                         'patchtst_family_win_fraction':float(np.mean(family>0)),
                         'families':int(len(family)),
                         'ci_lower_95':float(np.quantile(draws,.025)),
                         'ci_upper_95':float(np.quantile(draws,.975)),
                         'interpretation':'exploratory; unequal architecture/training inductive bias'})
    return pd.DataFrame(rows)


def develop_ablations(data, *, quick=False) -> dict:
    """Refit EVERY candidate independently on V14 TRAIN; never reuse test models."""
    cfg,baseline=read_ablation_config(data.root)
    inputs=make_inputs(data)
    variants=('full','history_plus_schedule','configuration_plus_schedule') if quick else VARIANTS
    patch_variants=tuple(v for v in variants if v in PATCH_VARIANTS)
    train_y=data.arrays['train']['y']
    val_mask=validation_masks(data)['validation_in_range']
    val_y=data.arrays['validation']['y']
    preds={}; models={}; learning=[]; selected=[]
    for variant in variants:
        xtrain=inputs['train'][variant]
        xvalid=inputs['validation'][variant]
        fitted,normalized=_candidate_models(xtrain.matrix,train_y,xvalid.matrix,
                                             baseline['candidates'],seed=int(cfg['seed']),quick=quick)
        for name in CLASSICAL:
            key=f'{name}__{variant}'
            models[key]=fitted[name]
            preds[key]=physical_counts(normalized[name],data.scaler,data.future['validation'])
        if variant in patch_variants:
            train=(xtrain.history,xtrain.future,xtrain.matrix)
            valid=(xvalid.history,xvalid.future,xvalid.matrix)
            net,normalized_patch,curve,best=_train_patchtst(data,train,valid,
                baseline['candidates']['patchtst_condition'],val_mask,
                seed=int(cfg['seed']),quick=quick)
            name=f'patchtst_condition__{variant}'
            models[name]=net
            preds[name]=physical_counts(normalized_patch,data.scaler,data.future['validation'])
            curve=curve.assign(variant=variant)
            learning.append(curve)
            selected.append({'variant':variant,'checkpoint_epoch':int(best),
                             'selection_cohort':'validation_in_range'})
    scores,cohort,ledger,horizon=score_development(data,preds)
    _validate_run_alignment(scores,set(models))
    boots=int(cfg['bootstrap']['family_resamples'])
    effects=paired_removal_effects(scores,n_boot=boots,seed=int(cfg['bootstrap']['seed']))
    arch=paired_architecture_effects(scores,n_boot=boots,seed=int(cfg['bootstrap']['seed']))
    return {'models':models,'scores':scores,'cohort':cohort,'predictions':ledger,
            'horizon_mae':horizon,'removal_effects':effects,'architecture_effects':arch,
            'learning_curve':pd.concat(learning,ignore_index=True),
            'checkpoints':pd.DataFrame(selected),'data':data,'cfg':cfg,'baseline':baseline,
            'quick':quick,'variants':list(variants)}


def _write_table(table: pd.DataFrame, dest: Path):
    table.to_csv(dest,index=False)


def save_ablation_results(root: Path, result: dict) -> Path:
    """Atomic new output directory. Refuses to modify any historical artifacts."""
    import joblib
    import torch
    root=Path(root).resolve()
    dest=root/Path(str(OUTPUT_DIR)+('_smoke' if result['quick'] else ''))
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite V14-C results: {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v14c_stage_',dir=dest.parent))
    try:
        models=stage/'models'; models.mkdir()
        for key,model in result['models'].items():
            if key.startswith('patchtst_condition__'):
                torch.save(model.cpu().state_dict(),models/f'{key}.pt')
            else:
                joblib.dump(model,models/f'{key}.joblib',compress=3)
        for name in ('scores','cohort','predictions','horizon_mae','removal_effects',
                     'architecture_effects','learning_curve','checkpoints'):
            _write_table(result[name],stage/f'{name}.csv')
        evidence={
            'role':'V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST',
            'v14_plan_sha256':EXPECTED_PLAN_SHA256,
            'trace_ledger_sha256':hash_file(root/'data/v14_development/trace_files_sha256.json'),
            'v14_generation_lock_sha256':hash_file(root/LOCK_FILE),
            'v14b_config_sha256':hash_file(root/BASE_CONFIG),
            'v14c_config_sha256':hash_file(root/CONFIG_PATH),
            'v14c_module_sha256':hash_file(root/'src/simshift_q/benchmarks/v14_ablations.py'),
            'v14b_module_sha256':hash_file(root/'src/simshift_q/benchmarks/v14_matched.py'),
            'quick_smoke':bool(result['quick']), 'seed':result['cfg']['seed'],
            'train_families':48,'in_range_validation_families':8,
            'shifted_validation_families':8,
            'selected_checkpoints_from':'in-range validation only',
            'shifted_validation':'development diagnostic only',
            'feature_removal':'zero masked standardized features; retrain from scratch',
            'schedule':'always available to all models, and output is schedule-gated',
            'results_are_not':'V13 confirmation or new held-out test evidence',
        }
        (stage/'provenance.json').write_text(json.dumps(evidence,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        summary=result['cohort'].sort_values(['cohort','mean_run_mae'])
        lines=['# V14-C: Information-group ABLATIONS (development only)', '',
               'No V12/V13 outcomes or held-out evaluation is used for model development.',
               'All models refit independently with identical model-specific hyperparameters.',
               'All variants retain future known request schedules, target normalization, and output gating.',
               'Masked normalized features are set to zero (training-set mean) before refitting.',
               'In-range validation selects PatchTST epochs; shifted validation is diagnostic.',
               'Different architectures retain different capacity and optimization dynamics.',
               'Paired intervals cluster runs by scenario family (8 per cohort), are exploratory and unadjusted.',
               'Correlation among input groups and differing cohort conditions prevent causal attribution.',
               '', '## Validation performance', '',
               '| Cohort | Model / ablation | MAE | Active MAE | Functioning MAE | Zero MAE |',
               '|---|---|---:|---:|---:|---:|']
        for r in summary.itertuples(index=False):
            lines.append(f'| {r.cohort} | {r.model} | {r.mean_run_mae:.4f} | '
                         f'{r.mean_run_active_mae:.4f} | {r.functioning_run_mae:.4f} | {r.zero_run_mae:.4f} |')
        lines+=['','## Paired feature removal effects','',
                'Positive masked − full MAE means removing that input group HURT performance.',
                'See `removal_effects.csv` for all 95% family bootstrap intervals.','',
                '## HistGB vs PatchTST','',
                'Positive HistGB − PatchTST MAE means PatchTST had lower MAE.',
                'See `architecture_effects.csv` for all intervals.',
                '', '## Selected neural checkpoints', '']
        for r in result['checkpoints'].itertuples(index=False):
            lines.append(f'- {r.variant}: epoch {r.checkpoint_epoch} (in-range validation)')
        lines+=['','Retain V13 and earlier reports unchanged. Do NOT claim V14-C results are new held-out evidence.', '']
        (stage/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            frame=result['cohort']
            for name in SCORED_COHORTS:
                part=frame.loc[frame.cohort==name].sort_values('mean_run_mae')
                fig,ax=plt.subplots(figsize=(12,7))
                ax.barh(part.model,part.mean_run_mae)
                ax.invert_yaxis(); ax.set_xlabel('Mean run MAE (lower better)')
                ax.set_title(f'V14-C feature ablations — {name} (development only)')
                fig.tight_layout();fig.savefig(stage/f'{name}_ablation_mae.png',dpi=150);plt.close(fig)
            curve=result['learning_curve']
            fig,ax=plt.subplots(figsize=(8,5))
            for variant, group in curve.groupby('variant'):
                ax.plot(group.epoch,group.val_mse,label=variant)
            ax.set_xlabel('Epoch');ax.set_ylabel('In-range normalized validation MSE')
            ax.set_title('PatchTST ablation checkpoint selection')
            ax.legend(); fig.tight_layout();fig.savefig(stage/'patchtst_ablation_curves.png',dpi=150);plt.close(fig)
        except ImportError:
            pass
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return dest


def run(root: Path, *, quick=False) -> tuple[pd.DataFrame,Path]:
    root=Path(root).resolve()
    dest=root/Path(str(OUTPUT_DIR)+('_smoke' if quick else ''))
    if dest.exists():
        raise FileExistsError(f'Existing V14-C results: {dest}; do not overwrite')
    cfg,_=read_ablation_config(root)
    data=load_v14(root)  # Full protected trace- and plan-ledger verification.
    result=develop_ablations(data,quick=quick)
    return result['cohort'],save_ablation_results(root,result)
