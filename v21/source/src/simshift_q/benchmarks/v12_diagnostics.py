"""Read-only, post-hoc diagnostics for the single frozen V12 OOD evaluation.

Consumes saved CSVs only: no simulator, model weights, training or refreeze.
Produces a separate diagnostics directory and refuses to overwrite it.
Model-level conclusions are descriptive and conditional on the completed V12 design.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_DIR = Path('results/benchmarks/v12_ood_test')
MANIFEST_PATH = Path('data/processed/dataset_v12_ood/test_run_manifest.csv')
DEFAULT_OUTPUT = Path('results/diagnostics/v12_ood_analysis')
REFERENCE = 'frozen_patchtst_v9'
MODELS = ('histgb', 'lightgbm', 'ridge', REFERENCE, 'schedule_gated_average')
PALETTE = {
    'histgb':'#266f70',
    'lightgbm':'#5c988e',
    'ridge':'#ae7955',
    REFERENCE:'#495781',
    'schedule_gated_average':'#b6a8a0',
}
MODEL_LABELS = {
    'histgb':'HistGB', 'lightgbm':'LightGBM', 'ridge':'Ridge',
    REFERENCE:'Frozen PatchTST V9', 'schedule_gated_average':'Schedule-gated avg.',
}
INPUT_NAMES = ('summary.csv','by_cohort.csv','run_scores.csv','paired_gains.csv','predictions.csv','provenance.json')
HORIZON = 5


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open('rb') as file:
        for data in iter(lambda: file.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def _required(frame: pd.DataFrame, fields: set[str], label: str) -> None:
    missing = fields - set(frame.columns)
    if missing:
        raise ValueError(f'{label} is missing columns: {sorted(missing)}')
    if frame.empty:
        raise ValueError(f'{label} is empty')


def load_v12_outputs(root: Path, *, source: Path | None = None) -> tuple[dict,dict[str,str]]:
    """Load completed V12 outputs; verify provenance and full run/model pairings."""
    root = Path(root).resolve()
    src = (root / (source or SOURCE_DIR)).resolve()
    inputs = {name:src/name for name in INPUT_NAMES}
    inputs['test_run_manifest.csv'] = (root/MANIFEST_PATH).resolve()
    missing = [str(p) for p in inputs.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing frozen V12 evaluation outputs:\n'+'\n'.join(missing))
    input_hashes = {str(path.relative_to(root)) if path.is_relative_to(root) else str(path):sha256_file(path)
                    for path in inputs.values()}
    meta = json.loads(inputs['provenance.json'].read_text(encoding='utf-8'))
    manifest = pd.read_csv(inputs['test_run_manifest.csv'])
    scores = pd.read_csv(inputs['run_scores.csv'])
    preds = pd.read_csv(inputs['predictions.csv'])
    summary = pd.read_csv(inputs['summary.csv'])
    by_cohort = pd.read_csv(inputs['by_cohort.csv'])
    paired = pd.read_csv(inputs['paired_gains.csv'])

    _required(manifest, {'run_id','seed','cohort','classical_delay_ms','coherence_time_s',
                         'request_memory_size','quantum_link_length_km','total_delivered_pairs'},'manifest')
    _required(scores, {'model','run_id','seed','cohort','mae','rmse','bias','active_mae',
                       'total_delivered_pairs','throughput_regime','n_forecast_windows'},'run_scores')
    _required(preds, {'model','run_id','forecast_origin_bin','horizon_step',
                      'actual','predicted','scheduled_active'},'predictions')
    _required(summary, {'model','mean_run_mae'},'summary')
    _required(by_cohort, {'model','cohort','mean_run_mae'},'by_cohort')
    _required(paired, {'candidate','reference','gain_mae'},'paired_gains')
    if manifest.run_id.duplicated().any():
        raise AssertionError('Duplicate run IDs in V12 manifest')
    if scores[['run_id','model']].duplicated().any():
        raise AssertionError('Duplicate run-model score entries')
    runids = set(manifest.run_id)
    models = set(scores.model)
    if models != set(MODELS):
        raise AssertionError(f'Unexpected V12 model set: {sorted(models)}')
    if (set(scores.run_id) != runids or set(preds.run_id) != runids or
            set(preds.model) != models or len(scores) != len(runids)*len(models)):
        raise AssertionError('Model/run pairing is incomplete or contains extra runs')
    if set(summary.model) != models or set(by_cohort.model) != models:
        raise AssertionError('Saved V12 summary model identities disagree')
    if set(scores.cohort) != set(manifest.cohort):
        raise AssertionError('Score cohorts disagree with V12 manifest')
    info = manifest.set_index('run_id')
    for field in ('seed','cohort','total_delivered_pairs'):
        expected = scores.run_id.map(info[field])
        if field == 'total_delivered_pairs':
            same = np.isclose(scores[field].to_numpy(float), expected.to_numpy(float), atol=1e-6)
        else:
            same = scores[field].to_numpy() == expected.to_numpy()
        if not np.all(same):
            raise AssertionError(f'run_scores {field} contradicts manifest')
    regime = np.where(scores.total_delivered_pairs.to_numpy(float)==0,'zero','functioning')
    if not np.array_equal(regime,scores.throughput_regime.to_numpy()):
        raise AssertionError('Regime labels contradict total deliveries')
    for field in ('mae','rmse','bias'):
        if not np.isfinite(scores[field].to_numpy(float)).all():
            raise AssertionError(f'Nonfinite run score: {field}')
    if (scores.mae<0).any() or (scores.rmse<0).any():
        raise AssertionError('Negative scores are invalid')
    if preds[['model','run_id','forecast_origin_bin','horizon_step']].duplicated().any():
        raise AssertionError('Duplicate prediction window/horizon row')
    if not preds.horizon_step.isin(range(1,HORIZON+1)).all():
        raise AssertionError('Unexpected forecast horizon: must be steps 1..5')
    if not np.isfinite(preds[['actual','predicted','scheduled_active']].to_numpy(float)).all():
        raise AssertionError('Nonfinite prediction values')
    if (preds.actual<-1e-5).any() or (preds.predicted<-1e-5).any():
        raise AssertionError('Negative target or forecast')
    if not preds.scheduled_active.isin([0,1]).all():
        raise AssertionError('scheduled_active must be 0 or 1')
    if (preds.loc[preds.scheduled_active==0,'predicted'].abs() > 1e-4).any():
        raise AssertionError('Predictions were nonzero in scheduled-inactive bins')
    # One predicted row per model/run/origin/horizon, and exactly HORIZON horizons
    # per observed origin. This also validates saved n_forecast_windows counts.
    counts = preds.groupby(['run_id','model'],sort=False).size().rename('row_count').reset_index()
    expectation = scores[['run_id','model','n_forecast_windows']].merge(counts,
                                 on=['run_id','model'],validate='one_to_one')
    if (expectation.row_count != expectation.n_forecast_windows*HORIZON).any():
        raise AssertionError('Prediction counts differ from recorded run windows')
    n_per_origin = preds.groupby(['run_id','model','forecast_origin_bin'],sort=False).size()
    if not (n_per_origin == HORIZON).all():
        raise AssertionError('A forecast origin is missing one or more horizon steps')
    # Realized targets and planned request activity must not change by model.
    shared = preds.groupby(['run_id','forecast_origin_bin','horizon_step'],sort=False).agg(
        count=('model','size'),actual_min=('actual','min'),actual_max=('actual','max'),
        active_min=('scheduled_active','min'),active_max=('scheduled_active','max'))
    if not ((shared['count']==len(models)).all() and
            np.allclose(shared.actual_min,shared.actual_max,atol=1e-6) and
            (shared.active_min==shared.active_max).all()):
        raise AssertionError('Models are not scored on identical targets and schedules')
    actual_sha = sha256_file(inputs['test_run_manifest.csv'])
    if meta.get('test_manifest_sha256') != actual_sha:
        raise AssertionError('V12 evaluation provenance manifest SHA-256 mismatch')
    if int(meta.get('n_runs',-1)) != len(manifest):
        raise AssertionError('V12 provenance run count mismatch')
    if int(meta.get('n_scenario_families',-1)) != manifest.seed.nunique():
        raise AssertionError('V12 provenance scenario-family count mismatch')
    # Check available freeze reference without importing V12 (so frozen sources
    # and checkpoint loading remain untouched).
    freeze = root/'results/benchmarks/v12_frozen/freeze.json'
    if not freeze.is_file() or meta.get('freeze_file_sha256') != sha256_file(freeze):
        raise AssertionError('V12 frozen-model provenance SHA-256 mismatch or missing freeze')
    # Check exact run-level error reconstruction from exported predictions.
    # These repeated window-steps are used only to reconstruct each run's
    # published error, never as independent samples for confidence intervals.
    pcheck=preds.assign(diff=preds.predicted-preds.actual,
                        abs_error=(preds.predicted-preds.actual).abs(),
                        squared_error=(preds.predicted-preds.actual)**2)
    base=pcheck.groupby(['run_id','model'],as_index=False).agg(
         mae_check=('abs_error','mean'),mse_check=('squared_error','mean'),
         bias_check=('diff','mean'))
    active=pcheck.loc[pcheck.scheduled_active==1].groupby(['run_id','model'],as_index=False).agg(
         active_check=('abs_error','mean'))
    base=base.merge(active,on=['run_id','model'],validate='one_to_one')
    joined=base.merge(scores,on=['run_id','model'],validate='one_to_one')
    for computed_col,score_col in [('mae_check','mae'),('bias_check','bias'),
                                   ('active_check','active_mae')]:
        if not np.allclose(joined[computed_col],joined[score_col],atol=1e-5,rtol=1e-5):
            raise AssertionError(f'V12 predictions disagree with run_scores: {score_col}')
    if not np.allclose(np.sqrt(joined.mse_check),joined.rmse,atol=1e-5,rtol=1e-5):
        raise AssertionError('V12 predictions disagree with run_scores: rmse')
    families=manifest.groupby(['cohort','seed'])
    conditions=[set(zip(part.classical_delay_ms,part.coherence_time_s))
                for _,part in families]
    if len(set(map(len,conditions)))!=1 or len({frozenset(c) for c in conditions})!=1:
        raise AssertionError('V12 paired condition grids differ between scenario families')
    # Saved summary must agree with complete-run aggregation; protects against
    # accidentally pairing a different predictions export with these scores.
    computed = scores.groupby('model').mae.mean()
    recorded = summary.set_index('model').mean_run_mae
    for model in MODELS:
        if not np.isclose(computed.at[model],recorded.at[model],atol=1e-6):
            raise AssertionError(f'Saved overall summary mismatch for {model}')
    for cohort, group in scores.groupby('cohort'):
        recorded_cohort=by_cohort.set_index(['cohort','model']).mean_run_mae
        for model, part in group.groupby('model'):
            if not np.isclose(part.mae.mean(),recorded_cohort.at[(cohort,model)],atol=1e-6):
                raise AssertionError(f'Saved cohort summary mismatch for {cohort}, {model}')
    return dict(meta=meta,manifest=manifest,scores=scores,predictions=preds,
                summary=summary,by_cohort=by_cohort,paired=paired), input_hashes


def summarise_by_group(scores: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Group complete-run errors; no resampling of overlapping window steps."""
    rows=[]
    for keys, part in scores.groupby(fields+['model'],sort=True,dropna=False):
        keys=(keys,) if not isinstance(keys,tuple) else keys
        row=dict(zip(fields+['model'],keys))
        row.update(runs=int(part.run_id.nunique()),scenario_families=int(part.seed.nunique()),
                   mean_run_mae=float(part.mae.mean()),
                   mean_run_active_mae=float(part.active_mae.mean()),
                   mean_run_rmse=float(part.rmse.mean()),mean_run_bias=float(part.bias.mean()),
                   functioning_runs=int((part.throughput_regime=='functioning').sum()),
                   zero_runs=int((part.throughput_regime=='zero').sum()),
                   functioning_mae=float(part.loc[part.throughput_regime=='functioning','mae'].mean()),
                   zero_mae=float(part.loc[part.throughput_regime=='zero','mae'].mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def cohort_and_sensitivities(data: dict) -> dict[str,pd.DataFrame]:
    s=data['scores'].merge(data['manifest'][['run_id','request_memory_size',
                  'quantum_link_length_km','request_start_ms','request_end_ms']],on='run_id',
                  how='left',validate='many_to_one')
    s['coherence_ms_or_control']=np.where(s.coherence_time_s.astype(float)>1,
                                          '10 s control',s.coherence_time_s.mul(1000).map(lambda x:f'{x:g} ms'))
    return {
      'cohort_scores':summarise_by_group(s,['cohort']),
      'delay_scores':summarise_by_group(s,['cohort','classical_delay_ms']),
      'coherence_scores':summarise_by_group(s,['cohort','coherence_time_s','coherence_ms_or_control']),
      'request_size_scores':summarise_by_group(s,['cohort','request_memory_size']),
      'link_length_scores':summarise_by_group(s,['cohort','quantum_link_length_km']),
      'horizon_scores':_horizon_scores(data),
    }


def _horizon_scores(data: dict) -> pd.DataFrame:
    pr=data['predictions']
    per=pr.assign(abs_err=(pr.predicted-pr.actual).abs()).groupby(
        ['model','run_id','horizon_step'],as_index=False).abs_err.mean()
    per=per.merge(data['manifest'][['run_id','cohort','seed']],on='run_id',validate='many_to_one')
    return per.groupby(['cohort','model','horizon_step'],as_index=False).agg(
        mean_run_mae=('abs_err','mean'),runs=('run_id','nunique'),families=('seed','nunique'))


def paired_family_intervals(scores: pd.DataFrame, *, comparisons: tuple[tuple[str,str],...],
                            n_bootstrap: int=2000, seed: int=31) -> pd.DataFrame:
    """Resample entire seed families within cohort; no window-level pseudoreplication.

    Reporting post-hoc intervals is diagnostic (unadjusted for comparisons).
    """
    if n_bootstrap < 100:
        raise ValueError('n_bootstrap must be at least 100')
    pivot = scores.pivot(index=['cohort','seed','run_id'],columns='model',values='mae')
    if pivot.isna().any().any():
        raise AssertionError('Unpaired model/run scores')
    families=pivot.groupby(level=['cohort','seed'],sort=True).mean()
    rng=np.random.default_rng(seed)
    rows=[]
    for label, fam in [('all',families), *[(str(co),families.xs(co,level='cohort',drop_level=False))
                                      for co in families.index.get_level_values('cohort').unique()]]:
        for candidate,reference in comparisons:
            if candidate not in fam or reference not in fam:
                raise ValueError('Unknown comparison method')
            diff=(fam[reference]-fam[candidate]).astype(float)
            groups=[g.to_numpy() for _,g in diff.groupby(level='cohort')]
            if any(len(g)<2 for g in groups):
                raise ValueError('Bootstrap requires at least two families per cohort')
            draws=np.array([np.concatenate([g[rng.integers(0,len(g),len(g))]
                                  for g in groups]).mean() for _ in range(n_bootstrap)])
            rows.append(dict(cohort=label,candidate=candidate,reference=reference,
                gain_mae=float(diff.mean()),ci_lower_95=float(np.quantile(draws,.025)),
                ci_upper_95=float(np.quantile(draws,.975)),
                scenario_family_win_fraction=float((diff>0).mean()),
                scenario_families=int(len(diff)),n_bootstrap=int(n_bootstrap),
                interpretation='POST_HOC_DESCRIPTIVE_NOT_MULTIPLICITY_ADJUSTED'))
    return pd.DataFrame(rows)


def zero_delivery_diagnostics(data: dict, *, threshold: float=0.5) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Run-equal-weight diagnostics of false positive delivery predictions.

    Zero-*run* is defined by the manifest's delivered-pair total. Each active
    step in a sliding window is an overlapping forecast, NOT an independent event.
    These diagnostics are descriptive only (not classifier sensitivity).
    """
    if not np.isfinite(threshold) or threshold<=0:
        raise ValueError('Positive finite threshold required')
    manifest=data['manifest']
    zero_ids=manifest.loc[manifest.total_delivered_pairs==0,'run_id']
    pr=data['predictions'].loc[lambda x:x.run_id.isin(zero_ids)&(x.scheduled_active==1)]
    if len(pr)==0:
        raise ValueError('V12 contains no scheduled-active zero-throughput predictions')
    run=pr.assign(false_delivery=(pr.predicted>threshold).astype(float),
                  abs_error=(pr.predicted-pr.actual).abs()).groupby(['run_id','model'],as_index=False).agg(
         n_active_window_steps=('predicted','size'),
         mean_predicted_active_pairs=('predicted','mean'),
         false_delivery_window_step_rate=('false_delivery','mean'),
         active_window_step_mae=('abs_error','mean'),
         max_predicted_active_pairs=('predicted','max'))
    run=run.merge(manifest[['run_id','cohort','seed','classical_delay_ms','coherence_time_s']],
                  on='run_id',validate='many_to_one')
    rows=[]
    for (cohort,model), part in run.groupby(['cohort','model'],sort=True):
        rows.append(dict(cohort=cohort,model=model,zero_runs=int(part.run_id.nunique()),
                scenario_families=int(part.seed.nunique()),
                active_steps=int(part.n_active_window_steps.sum()),
                mean_run_predicted_active_pairs=float(part.mean_predicted_active_pairs.mean()),
                mean_run_false_delivery_rate=float(part.false_delivery_window_step_rate.mean()),
                mean_run_max_predicted_active_pairs=float(part.max_predicted_active_pairs.mean()),
                threshold_pairs=float(threshold)))
    for model,part in run.groupby('model',sort=True):
        rows.append(dict(cohort='all',model=model,zero_runs=int(part.run_id.nunique()),
            scenario_families=int(part.seed.nunique()),active_steps=int(part.n_active_window_steps.sum()),
            mean_run_predicted_active_pairs=float(part.mean_predicted_active_pairs.mean()),
            mean_run_false_delivery_rate=float(part.false_delivery_window_step_rate.mean()),
            mean_run_max_predicted_active_pairs=float(part.max_predicted_active_pairs.mean()),
            threshold_pairs=float(threshold)))
    return run,pd.DataFrame(rows)


def select_forecast_examples(data: dict) -> pd.DataFrame:
    """Choose a representative *median reference-error run*, not best-case runs."""
    s=data['scores'].loc[lambda x:x.model==REFERENCE].copy()
    selected=[]
    for (cohort,regime),part in s.groupby(['cohort','throughput_regime'],sort=True):
        part=part.sort_values(['mae','run_id'],kind='stable').reset_index(drop=True)
        if part.empty:
            continue
        r=part.iloc[(len(part)-1)//2]
        selected.append(dict(cohort=cohort,throughput_regime=regime,run_id=str(r.run_id),
                    reference_mae=float(r.mae),reference_run_rank=int((len(part)-1)//2+1),
                    n_eligible_runs=int(len(part)),method='median_frozen_patchtst_v9_MAE'))
    return pd.DataFrame(selected)


def _plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white',
        'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#36454f',
        'axes.titleweight':'bold','grid.alpha':.17,'font.size':10,'savefig.dpi':180})
    return plt


def _save_figure(fig, path: Path):
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)


def _title(label: str)->str:
    return MODEL_LABELS.get(label,label)


def create_plots(tables: dict[str,pd.DataFrame],data: dict, output: Path) -> list[str]:
    plt=_plotting()
    plots=[]
    def register(fig,name):
        _save_figure(fig,output/name)
        plots.append(name)
    sumry=data['summary'].sort_values('mean_run_mae',ascending=False)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.barh([_title(x) for x in sumry.model],sumry.mean_run_mae,
            color=[PALETTE.get(x,'#75818b') for x in sumry.model])
    ax.set(title='V12 frozen OOD: mean run MAE',xlabel='Delivered pairs / 5-ms bin (lower is better)')
    ax.grid(axis='x')
    for i,v in enumerate(sumry.mean_run_mae):ax.text(v+.015,i,f'{v:.3f}',va='center',fontsize=9)
    ax.set_xlim(0,max(sumry.mean_run_mae)*1.19)
    register(fig,'01_overall_mae.png')

    cohorts=tables['cohort_scores']
    fig,ax=plt.subplots(figsize=(10,5.2))
    names=list(data['manifest'].cohort.drop_duplicates())
    x=np.arange(len(names));width=.16
    for j,model in enumerate(MODELS):
        sub=cohorts.set_index(['cohort','model'])
        y=[sub.at[(co,model),'mean_run_mae'] for co in names]
        ax.bar(x+(j-2)*width,y,width,label=_title(model),color=PALETTE[model])
    ax.set_xticks(x,names)
    ax.set(ylabel='Mean run MAE',title='Performance by predeclared V12 cohort')
    ax.legend(loc='upper right',ncol=2,fontsize=8)
    ax.grid(axis='y')
    register(fig,'02_cohort_mae.png')

    pair=tables['paired_diagnostics']
    chosen=pair.loc[(pair.reference==REFERENCE)&(pair.candidate!= 'schedule_gated_average')]
    chosen=chosen.sort_values(['cohort','candidate'])
    fig,ax=plt.subplots(figsize=(11,5.6))
    y=np.arange(len(chosen))
    for pos,(_,r) in enumerate(chosen.iterrows()):
        ax.plot([r.ci_lower_95,r.ci_upper_95],[pos,pos],lw=2,color=PALETTE[r.candidate])
        ax.plot(r.gain_mae,pos,'o',color=PALETTE[r.candidate])
    ax.axvline(0,color='#bd615b',ls='--',lw=1)
    ax.set_yticks(y,[f'{r.cohort} · {_title(r.candidate)}' for _,r in chosen.iterrows()],fontsize=8.3)
    ax.invert_yaxis();ax.set(title='Paired family-bootstrap gains vs frozen PatchTST',
        xlabel='PatchTST MAE − candidate MAE  (positive favors candidate)')
    ax.grid(axis='x')
    register(fig,'03_family_bootstrap_gains.png')

    for source,key,xlabel,filename in [
        ('delay_scores','classical_delay_ms','Signaling delay (ms)','04_delay_sensitivity.png'),
        ('coherence_scores','coherence_ms_or_control','Quantum-memory coherence','05_coherence_sensitivity.png')]:
        table=tables[source]
        fig,axes=plt.subplots(1,len(names),figsize=(12.5,4.5),sharey=True)
        axes=np.atleast_1d(axes)
        for ax,cohort in zip(axes,names):
            sub=table.loc[table.cohort==cohort]
            xs=sorted(sub[key].unique()) if key=='classical_delay_ms' else [
                f'{v*1000:g} ms' if v<1 else '10 s control'
                for v in sorted(sub.coherence_time_s.unique())]
            # The control category is always visually separate from millisecond lifetimes.
            for model in MODELS:
                group=sub.loc[sub.model==model].set_index(key)
                yy=[float(group.at[a,'mean_run_mae']) for a in xs]
                if key=='coherence_ms_or_control' and len(xs)>1:
                    # A 10-second reference is not adjacent on a metric scale
                    # to the millisecond conditions. Do NOT connect the line.
                    ax.plot(range(len(xs)-1),yy[:-1],label=_title(model),
                            marker='o',lw=2,color=PALETTE[model])
                    ax.plot(len(xs)-1,yy[-1],marker='D',ms=6,color=PALETTE[model])
                else:
                    ax.plot(range(len(xs)),yy,label=_title(model),
                            marker='o',lw=2,color=PALETTE[model])
            if key=='coherence_ms_or_control' and len(xs)>1:
                ax.axvline(len(xs)-1.5,color='#9eaaaa',lw=1,ls=':')
            ax.set_xticks(range(len(xs)),[str(v) for v in xs]);ax.set_title(cohort)
            ax.set_xlabel(xlabel);ax.grid(axis='y')
        axes[0].set_ylabel('Mean run MAE')
        fig.suptitle('V12 parameter sensitivity (descriptive, not causal)',fontweight='bold')
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.045),fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.95))
        register(fig,filename)

    # These settings vary between seed families rather than within the paired
    # delay/coherence grid; draw descriptive comparisons, never causal effects.
    for table_key,setting,label,filename in [
       ('request_size_scores','request_memory_size','Request memory allocation',
        '09_request_size_associations.png'),
       ('link_length_scores','quantum_link_length_km','Quantum link length (km)',
        '10_link_length_associations.png')]:
        tab=tables[table_key]
        fig,axes=plt.subplots(1,len(names),figsize=(12,4.6),sharey=True)
        axes=np.atleast_1d(axes)
        for ax,cohort in zip(axes,names):
            sub=tab.loc[tab.cohort==cohort]
            xs=sorted(sub[setting].unique())
            for model in MODELS:
                group=sub.loc[sub.model==model].set_index(setting)
                yy=[float(group.at[v,'mean_run_mae']) for v in xs]
                ax.plot(range(len(xs)),yy,marker='o',lw=1.6,color=PALETTE[model],
                        label=_title(model))
            ax.set_xticks(range(len(xs)),[str(v) for v in xs])
            ax.set(title=cohort,xlabel=label)
            ax.grid(axis='y')
        axes[0].set_ylabel('Mean run MAE')
        fig.suptitle(f'{label} — confounded, descriptive association only',fontweight='bold')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,
                   bbox_to_anchor=(.5,-.05),fontsize=9)
        fig.tight_layout(rect=(0,.075,1,.95))
        register(fig,filename)

    zeros=tables['zero_delivery_summary'].loc[lambda x:x.cohort=='all']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    ordered=zeros.set_index('model').reindex(MODELS)
    axes[0].bar(range(len(MODELS)),ordered.mean_run_predicted_active_pairs,
                color=[PALETTE[x] for x in MODELS])
    axes[1].bar(range(len(MODELS)),ordered.mean_run_false_delivery_rate.mul(100),
                color=[PALETTE[x] for x in MODELS])
    for ax in axes:
        ax.set_xticks(range(len(MODELS)),[_title(x) for x in MODELS],rotation=30,ha='right',fontsize=8)
        ax.grid(axis='y')
    axes[0].set(title='Expected false deliveries on zero-throughput runs',
                ylabel='Mean predicted pairs per active window-step')
    threshold=float(ordered.threshold_pairs.iloc[0])
    axes[1].set(title=f'Predictions > {threshold:g} pairs (active steps)',
                ylabel='Mean within-run rate (%)')
    fig.suptitle('V12 zero-throughput diagnostics; overlapping steps are descriptive',fontweight='bold')
    fig.tight_layout()
    register(fig,'06_zero_throughput_diagnostics.png')

    horizon=tables['horizon_scores']
    fig,axes=plt.subplots(1,len(names),figsize=(12,4.3),sharey=True)
    axes=np.atleast_1d(axes)
    for ax,cohort in zip(axes,names):
        sub=horizon.loc[horizon.cohort==cohort]
        for model in MODELS:
            part=sub.loc[sub.model==model].sort_values('horizon_step')
            ax.plot(part.horizon_step,part.mean_run_mae,marker='o',label=_title(model),color=PALETTE[model],lw=2)
        ax.set_title(cohort);ax.set_xticks(range(1,HORIZON+1));ax.set_xlabel('Forecast step (+5 ms each)');ax.grid(axis='y')
    axes[0].set_ylabel('Mean run/horizon MAE')
    fig.suptitle('Error by forecast horizon (equal run weight)',fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,-.05),fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.95))
    register(fig,'07_forecast_horizon_mae.png')

    # Visualizations are one-step-ahead only to avoid hindsight aggregation of
    # overlapping forecasts. Selection rule is deterministic and recorded.
    examples=tables['example_selection']
    pr=data['predictions']
    for row in examples.itertuples(index=False):
        subset=pr.loc[(pr.run_id==row.run_id)&(pr.horizon_step==1)]
        fig,ax=plt.subplots(figsize=(11.5,4.7))
        observed=subset.loc[subset.model==REFERENCE].sort_values('forecast_origin_bin')
        target_bin=observed.forecast_origin_bin.to_numpy()+1
        ax.plot(target_bin,observed.actual,color='#222e35',lw=2.7,marker='o',markersize=3,
                label='Actual delivered pairs',zorder=6)
        for model in ('histgb','lightgbm','ridge',REFERENCE):
            model_rows=subset.loc[subset.model==model].sort_values('forecast_origin_bin')
            ax.plot(model_rows.forecast_origin_bin.to_numpy()+1,model_rows.predicted,
                    color=PALETTE[model],lw=1.7,alpha=.9,label=_title(model))
        # shade scheduled-inactive target bins, not future observations.
        for idx,active in zip(target_bin,observed.scheduled_active):
            if not active:ax.axvspan(idx-.5,idx+.5,alpha=.10,color='#8d9696',lw=0)
        ax.set(title=f'{row.cohort} / {row.throughput_regime} — median-reference run',
            xlabel='Target bin (5 ms each) · step +1 only',
            ylabel='New end-to-end pairs / bin')
        ax.grid(axis='y');ax.legend(fontsize=8,ncol=3,loc='upper right')
        fig.tight_layout()
        register(fig,f'08_forecast_{row.cohort}_{row.throughput_regime}.png')
    return plots


def _markdown_report(data: dict, tables: dict[str,pd.DataFrame], hashes:dict[str,str],plots:list[str],
                     *, threshold:float,n_bootstrap:int) -> str:
    scores=data['scores'];meta=data['meta'];manifest=data['manifest']
    summary=summarise_by_group(scores,[]).sort_values('mean_run_mae')
    paired=tables['paired_diagnostics']
    zero=tables['zero_delivery_summary'].query("cohort == 'all'")
    def md_table(df:pd.DataFrame, fields:list[str])->str:
        display=df[fields].copy()
        for col in display:
            if pd.api.types.is_float_dtype(display[col]):
                display[col]=display[col].map(lambda v: f'{v:.4f}' if pd.notna(v) else '—')
        headers='| '+' | '.join(map(str,fields))+' |'
        sep='| '+' | '.join(['---']*len(fields))+' |'
        lines=['| '+' | '.join(map(str,r))+' |' for r in display.itertuples(index=False,name=None)]
        return '\n'.join([headers,sep,*lines])
    return f'''# SimShift-Q V12 — Post-hoc Diagnostics (read-only)

**Input:** frozen V12 OOD evaluation, {len(manifest)} runs, {manifest.seed.nunique()} independent seed-defined scenario families, {len(set(scores.model))} models. **This analysis is exploratory.** No new models, simulations, forecasts or claims of independent confirmation are generated here.

## Overall results (from frozen V12 outputs)

{md_table(summary,['model','mean_run_mae','mean_run_active_mae','mean_run_bias','functioning_mae','zero_mae'])}

## By predeclared cohort

{md_table(tables['cohort_scores'].sort_values(['cohort','mean_run_mae']),['cohort','model','runs','scenario_families','mean_run_mae','functioning_mae','zero_mae'])}

## Post-hoc paired comparisons

Positive gain means the candidate has *lower* MAE than the reference. Resampling keeps each seed family (all its paired settings) together and is stratified by cohort in the overall comparison. The 95% percentile intervals use {n_bootstrap} seed-level resamples (random seed 31). **These diagnostics were chosen after seeing V12 outcomes; intervals are not multiplicity-adjusted, do not establish a newly independent hypothesis test, and must not be treated as additional V12 confirmation.**

{md_table(paired,['cohort','candidate','reference','gain_mae','ci_lower_95','ci_upper_95','scenario_family_win_fraction'])}

## Zero-throughput predictions

Zero throughput is defined by an entire simulator run delivering *zero* end-to-end pairs. On its scheduled-active forecast steps, a prediction **greater than {threshold:g} pairs** is counted as a false-delivery warning. We average these rates *within each run first*, then equally across zero-throughput runs. This is a descriptive prediction-count metric, **not** classifier sensitivity, specificity, or an independent event-level probability: overlapping forecast windows re-use the same target bins.

{md_table(zero,['model','zero_runs','mean_run_predicted_active_pairs','mean_run_false_delivery_rate','mean_run_max_predicted_active_pairs'])}

## Interpretation and scope

- All comparisons are within SeQUeNCe and its three-router setup. These parameter shifts do not imply cross-simulator or physical-device transfer.
- Smaller MAE can result from complete delivery failures; read functioning and zero-throughput errors separately.
- Link length and memory-request size vary **between** seed families, unlike the paired delay/coherence grid. Their plots are descriptive associations, not isolated causal effects.
- The 10-second coherence setting is an in-range long-memory control, not an unseen-coherence value.
- Example traces are **median PatchTST-error runs**, chosen deterministically within each cohort × operating-regime group, and plot **only horizon step +1**. These are illustrative diagnostics, not additional tests.
- No changes to the frozen V12 code, model artifacts, input CSVs or simulation traces are made. The report is separate from the original benchmark results.
- Future model changes informed by these diagnostics require a different held-out evaluation (e.g. V13).

## Generated charts

'''+ '\n'.join(f'- ![{p}]({p})' for p in plots) + f'''

## Reproducibility

- V12 freeze plan SHA-256: `{meta.get('freeze_plan_sha256','unavailable')}`
- V12 frozen bundle SHA-256: `{meta.get('freeze_file_sha256','unavailable')}`
- Source run manifest SHA-256: `{meta.get('test_manifest_sha256','unavailable')}`
- False-delivery threshold: {threshold:g} predicted pairs (exploratory diagnostic only)
- Output input-file hashes are recorded in `input_sha256.json`.
- Generated at: {datetime.now(timezone.utc).isoformat()}
'''


def analyze_v12(root: Path, *, source: Path | None=None, output: Path | None=None,
                threshold: float=.5, n_bootstrap:int=2000)->dict:
    """Load saved V12, validate, write a new separate analysis folder exactly once."""
    root=Path(root).resolve()
    dest=(root/(output or DEFAULT_OUTPUT)).resolve()
    src=(root/(source or SOURCE_DIR)).resolve()
    if dest==src or src in dest.parents or dest in src.parents:
        raise ValueError('Diagnostics output must be separate from the frozen V12 results')
    if (root/'results/benchmarks/v12_frozen').resolve() in [dest,*dest.parents]:
        raise ValueError('Cannot write into frozen model bundle')
    if dest.exists():
        raise FileExistsError(f'Diagnostics output already exists: {dest}. Use --output with a NEW directory.')
    data,hashes=load_v12_outputs(root,source=source)
    tables=cohort_and_sensitivities(data)
    comparisons=tuple((m,REFERENCE) for m in ('histgb','lightgbm','ridge','schedule_gated_average'))+(
        ('histgb','lightgbm'),('histgb','ridge'))
    tables['paired_diagnostics']=paired_family_intervals(data['scores'],comparisons=comparisons,
                                                       n_bootstrap=n_bootstrap)
    tables['zero_delivery_runs'],tables['zero_delivery_summary']=zero_delivery_diagnostics(
        data,threshold=threshold)
    tables['example_selection']=select_forecast_examples(data)
    dest.mkdir(parents=True,exist_ok=False)
    for key,frame in tables.items():
        frame.to_csv(dest/f'{key}.csv',index=False)
    plots=create_plots(tables,data,dest)
    (dest/'input_sha256.json').write_text(json.dumps({
        'source':str(src),'manifest':str(root/MANIFEST_PATH),
        'input_sha256':hashes,'plots':plots,'false_delivery_threshold':threshold,
        'bootstrap_resamples':n_bootstrap,
        'note':'post-hoc analysis; original V12 freeze and inputs unchanged'},indent=2),encoding='utf-8')
    (dest/'REPORT.md').write_text(_markdown_report(data,tables,hashes,plots,threshold=threshold,
                        n_bootstrap=n_bootstrap),encoding='utf-8')
    # Verify no source dataset/output file was modified by analysis.
    for rel,old_hash in hashes.items():
        file=root/rel if not Path(rel).is_absolute() else Path(rel)
        if sha256_file(file)!=old_hash:
            raise AssertionError(f'Read-only invariant broken: {file}')
    return dict(directory=dest,runs=len(data['manifest']),families=int(data['manifest'].seed.nunique()),
                models=len(MODELS),charts=len(plots),tables=list(tables),input_hashes=hashes)
