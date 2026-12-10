"""V13-C V9-only development of a zero-active-delivery risk diagnostic.

Fits on V9 TRAIN scenario families. Risk calibration uses group-out-of-fold
TRAIN predictions; V9 VALIDATION is diagnostic only. Never imports V11/V12
results or reads V13 prospective test outcomes. Baseline V13 forecasts are
read-only and not re-trained here.
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simshift_q.benchmarks.v02 import load_v9_development, run_level_scores, summary_table
from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13 import (
    DEV_DIR, DEVELOPMENT_CONFIG, AUDIT_DIR,
    condition_inputs, feature_selection, read_configuration,
)

RISK_CONFIG = 'configs/v13_reliability.yaml'
OUTPUT_DIR = 'results/benchmarks/v13_v9_reliability_dev'


def eligible_zero_target(target: np.ndarray, schedule: np.ndarray, *, min_active_bins: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return eligible-window mask and labels for zero *scheduled-active* delivery.

    A window is eligible only when there are at least `min_active_bins`
    active future bins. Zero count in a scheduled-inactive bin is not a failure.
    """
    target = np.asarray(target, dtype=float)
    schedule = np.asarray(schedule, dtype=float)
    if (target.ndim != 2 or schedule.shape != (*target.shape, 3)
            or not np.isfinite(target).all() or not np.isfinite(schedule).all()
            or (target < -1e-6).any()):
        raise ValueError('Expected finite, nonnegative [N,H] targets and [N,H,3] known schedule')
    active = schedule[:, :, 0] > 0.5
    eligible = active.sum(axis=1) >= min_active_bins
    zero = (np.abs(np.where(active, target, 0)).sum(axis=1) <= 1e-6)
    return eligible, zero.astype(np.int8)


def equal_family_weights(seed_ids: np.ndarray) -> np.ndarray:
    """Each independent scenario family receives equal training weight."""
    seeds = np.asarray(seed_ids)
    if seeds.ndim != 1 or not len(seeds) or pd.isna(seeds).any():
        raise ValueError('Expected nonempty, nonmissing scenario family IDs')
    counts = pd.Series(seeds).value_counts()
    weights = np.array([1.0 / counts[s] for s in seeds], dtype=float)
    weights *= len(weights) / weights.sum()
    return weights


def _risk_classifier(x: np.ndarray, y: np.ndarray, weights: np.ndarray, *, c: float) -> object:
    """Fit a regularized probabilistic model or an explicit one-class fallback."""
    if np.unique(y).size < 2:
        model = DummyClassifier(strategy='constant', constant=int(y[0]))
        model.fit(x, y, sample_weight=weights)
        return model
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=c, max_iter=2000, solver='lbfgs', random_state=31))
    model.fit(x, y, logisticregression__sample_weight=weights)
    return model


def _positive_class_probability(model: object, x: np.ndarray) -> np.ndarray:
    probability = model.predict_proba(x)
    class_ids = np.asarray(model.classes_ if hasattr(model, 'classes_') else model[-1].classes_)
    match = np.flatnonzero(class_ids == 1)
    if len(match) != 1:
        return np.zeros(len(x), dtype=float)
    return np.clip(probability[:, int(match[0])], 0, 1)


def train_family_oof_risk(x: np.ndarray, y: np.ndarray, seeds: np.ndarray, *, c: float = 0.2):
    """Risk predictor + sigmoid calibration, using V9 TRAIN families only.

    Train-family OOF probabilities are used exclusively to learn the one-
    dimensional sigmoid recalibration. The final model is refit on all train
    families; no validation target is used for model or calibrator fitting.
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=int); seeds = np.asarray(seeds)
    if (x.ndim != 2 or len(x) != len(y) or len(y) != len(seeds)
            or len(np.unique(seeds)) < 3 or not np.isin(y, [0, 1]).all()
            or not np.isfinite(x).all()):
        raise ValueError('Requires finite training matrix, binary labels and >=3 seed groups')
    oof = np.full(len(x), np.nan)
    for family in np.unique(seeds):
        train_mask = seeds != family
        model = _risk_classifier(x[train_mask], y[train_mask],
                                 equal_family_weights(seeds[train_mask]), c=c)
        oof[~train_mask] = _positive_class_probability(model, x[~train_mask])
    if not np.isfinite(oof).all():
        raise AssertionError('Family OOF coverage incomplete')
    z = np.log(np.clip(oof, 1e-5, 1-1e-5) / np.clip(1-oof, 1e-5, 1-1e-5)).reshape(-1, 1)
    calibration = _risk_classifier(z, y, equal_family_weights(seeds), c=1.0)
    full = _risk_classifier(x, y, equal_family_weights(seeds), c=c)
    cal_oof = _positive_class_probability(calibration, z)
    diagnostics = {
        'train_family_oof_brier_uncalibrated': float(brier_score_loss(y, oof, sample_weight=equal_family_weights(seeds))),
        'train_family_oof_brier_post_calibration_in_sample': float(brier_score_loss(y, cal_oof, sample_weight=equal_family_weights(seeds))),
        'warning': 'Post-calibration Brier reuses calibration-training OOF labels and is not an unbiased holdout estimate.',
    }
    return full, calibration, diagnostics


def predict_zero_risk(model: object, calibrator: object, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return raw and calibrated risk probabilities in [0,1]."""
    raw = _positive_class_probability(model, x)
    logits = np.log(np.clip(raw, 1e-5, 1-1e-5) / np.clip(1-raw, 1e-5, 1-1e-5)).reshape(-1,1)
    return raw, _positive_class_probability(calibrator, logits)


def attenuation(predictions: np.ndarray, calibrated_risk: np.ndarray,
                eligible: np.ndarray, scheduled_active: np.ndarray, strength: float) -> np.ndarray:
    """Exploratory risk attenuation, NOT a trained conditional-positive model."""
    predictions = np.asarray(predictions, dtype=float)
    p = np.asarray(calibrated_risk, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    scheduled_active = np.asarray(scheduled_active, dtype=bool)
    if (predictions.ndim != 2 or scheduled_active.shape != predictions.shape
            or p.shape != (len(predictions),) or eligible.shape != p.shape
            or not 0 <= strength <= 1 or not np.isfinite(predictions).all()
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or (predictions < -1e-6).any()):
        raise ValueError('Invalid probability, schedule or risk-attenuation shapes')
    factor = 1 - strength * np.where(eligible, p, 0)
    adjusted = np.maximum(0., predictions * factor[:, None]) * scheduled_active
    return adjusted.astype(np.float32)


def load_verified_v13_predictions(root: Path, data, required_models: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Validate the saved full-development prediction ledger against V9 truth.

    Also independently hash-check the V13 development archive and unchanged
    V13 input source snapshot. Deliberately fails closed on missing rows.
    """
    root = Path(root)
    source = root / DEV_DIR
    if not (source / 'sha256.json').is_file():
        raise FileNotFoundError(f'V13 full development output missing: {source}; run `python scripts/run_v13.py dev` first')
    digest = json.loads((source/'sha256.json').read_text(encoding='utf-8'))
    for relative, expected in digest.items():
        path = source / relative
        if not path.is_file() or hash_file(path) != expected:
            raise AssertionError(f'V13 development prediction source changed: {relative}')
    audit_file = root / AUDIT_DIR / 'training_audit.json'
    if not audit_file.is_file():
        raise FileNotFoundError(audit_file)
    audit = json.loads(audit_file.read_text(encoding='utf-8'))
    for relative, expected in audit['input_sha256'].items():
        if hash_file(root / relative) != expected:
            raise AssertionError(f'V13 training source changed after development: {relative}')
    frame = pd.read_csv(source/'predictions.csv')
    mandatory={'model','run_id','forecast_origin_bin','horizon_step','actual','predicted','scheduled_active'}
    if not mandatory.issubset(frame.columns):
        raise ValueError('V13 development predictions missing required columns')
    index = data.indexes['validation']
    expected = pd.DataFrame({
        'run_id': np.repeat(index.run_id.to_numpy(),5),
        'forecast_origin_bin':np.repeat(index.forecast_origin_bin.to_numpy(),5),
        'horizon_step':np.tile(np.arange(1,6),len(index)),
        'actual':(data.arrays['validation']['y']*float(data.scaler['target_std'])
                  +float(data.scaler['target_mean'])).reshape(-1),
        'scheduled_active':data.future['validation'][:,:,0].reshape(-1),
    })
    columns=['run_id','forecast_origin_bin','horizon_step']
    if expected.duplicated(columns).any():
        raise AssertionError('V9 validation expected forecast keys are not unique')
    output={}
    for name in required_models:
        current=frame.loc[frame.model==name]
        if len(current)!=len(expected) or current.duplicated(columns).any():
            raise AssertionError(f'Missing or duplicated saved predictions: {name}')
        ordered=expected[columns].merge(current,on=columns,how='left',validate='one_to_one',sort=False)
        if ordered.predicted.isna().any() or not np.isfinite(ordered[['actual','predicted','scheduled_active']].to_numpy(dtype=float)).all():
            raise AssertionError(f'Missing or invalid predictions: {name}')
        for column in ('actual','scheduled_active'):
            if not np.allclose(expected[column].to_numpy(),ordered[column].to_numpy(),atol=2e-4,rtol=1e-5):
                raise AssertionError(f'V13 saved {column} differs from regenerated V9: {name}')
        pred=ordered.predicted.to_numpy(dtype=float).reshape(-1,5)
        if (pred < -1e-6).any() or (np.abs(pred[data.future['validation'][:,:,0] == 0]) > 1e-5).any():
            raise AssertionError(f'Physical-forecast policy violated: {name}')
        output[name]=pred.astype(np.float32)
    return output


def v13_reliability_development(root: Path) -> pd.DataFrame:
    root=Path(root).resolve()
    config_path = root / RISK_CONFIG
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    output_path=root / OUTPUT_DIR
    if (float(cfg.get("risk_warning_threshold", -1)) != 0.5 or
            [float(x) for x in cfg.get("risk_strengths", [])] != [0.5,1.0] or
            int(cfg.get("min_active_future_bins", 0)) != 2 or
            len(cfg.get("base_models", [])) != len(set(cfg.get("base_models", [])))):
        raise ValueError("V13-C preset exploratory protocol changed: review and version separately")
    if output_path.exists():
        raise FileExistsError(f'V13-C output already exists; refusing overwrite: {output_path}')
    data=load_v9_development(root)
    selection=feature_selection(data,read_configuration(root,DEVELOPMENT_CONFIG))
    train=condition_inputs(data.arrays['train']['X'],data.future['train'],selection)[2]
    val=condition_inputs(data.arrays['validation']['X'],data.future['validation'],selection)[2]
    all_preds=load_verified_v13_predictions(root,data,tuple(cfg['base_models']))
    target={split:(data.arrays[split]['y']*float(data.scaler['target_std'])
                   +float(data.scaler['target_mean'])) for split in ('train','validation')}
    eligible_train,y_zero_train=eligible_zero_target(target['train'],data.future['train'],
                                                      min_active_bins=int(cfg['min_active_future_bins']))
    eligible_val,y_zero_val=eligible_zero_target(target['validation'],data.future['validation'],
                                                  min_active_bins=int(cfg['min_active_future_bins']))
    risk,calibration,cv_info=train_family_oof_risk(
        train[eligible_train],y_zero_train[eligible_train],
        data.indexes['train'].seed.to_numpy()[eligible_train],c=float(cfg['logistic_c']))
    raw,calibrated=predict_zero_risk(risk,calibration,val)
    risk_val=calibrated[eligible_val]; target_val=y_zero_val[eligible_val]
    vc=data.indexes['validation'].copy()
    per_window=vc[['run_id','seed','forecast_origin_bin']].copy()
    per_window['eligible']=eligible_val
    per_window['zero_active_horizon']=np.where(eligible_val,y_zero_val,np.nan)
    per_window['raw_p_zero']=np.where(eligible_val,raw,np.nan)
    per_window['calibrated_p_zero']=np.where(eligible_val,calibrated,np.nan)
    per_window['warning_at_0_5']=np.where(eligible_val,calibrated>=float(cfg['risk_warning_threshold']),False)
    per_window['scheduled_active_bins']=np.sum(data.future['validation'][:,:,0]>.5,axis=1)
    if len(risk_val)==0: raise ValueError('No eligible V9 validation forecast windows')
    score_rows=[]
    for run_id,g in per_window[per_window.eligible].groupby('run_id',sort=False):
        labels=g.zero_active_horizon.to_numpy(dtype=int)
        prob=g.calibrated_p_zero.to_numpy(dtype=float)
        score_rows.append({'run_id':run_id,'seed':int(g.seed.iloc[0]),
            'eligible_windows':len(g), 'zero_active_horizon_fraction':float(labels.mean()),
            'mean_calibrated_p_zero':float(prob.mean()),
            'brier':float(np.square(prob-labels).mean()),
            'sensitivity_at_0_5':float(np.mean(prob[labels==1]>=.5)) if (labels==1).any() else np.nan,
            'false_alarm_at_0_5':float(np.mean(prob[labels==0]>=.5)) if (labels==0).any() else np.nan})
    run_risk=pd.DataFrame(score_rows)
    truth=target['validation']
    scores=[]; prediction_rows=[]
    for name,original in all_preds.items():
        for strength in [0.0,*map(float,cfg['risk_strengths'])]:
            label=name if strength==0 else f'{name}__attenuate_{str(strength).replace(".","p")}'
            candidate=original if strength==0 else attenuation(original,calibrated,eligible_val,
                data.future['validation'][:,:,0]>.5,strength)
            scores.append(run_level_scores(truth,candidate,data.indexes['validation'],
                        data.manifests['validation'],data.future['validation'],model=label))
            prediction_rows.append(pd.DataFrame({
                'model':label,'run_id':np.repeat(vc.run_id.to_numpy(),5),
                'forecast_origin_bin':np.repeat(vc.forecast_origin_bin.to_numpy(),5),
                'horizon_step':np.tile(np.arange(1,6),len(vc)),
                'actual':truth.reshape(-1),'predicted':candidate.reshape(-1),
                'scheduled_active':data.future['validation'][:,:,0].reshape(-1),
            }))
    run_scores=pd.concat(scores,ignore_index=True)
    summary=summary_table(run_scores)
    strength_effect=summary.copy()
    summary_md = ('| Model | Mean run MAE | Functioning MAE | Zero-throughput MAE |\n'
                  '|---|---:|---:|---:|\n')
    for row in summary.itertuples(index=False):
        summary_md += f'| {row.model} | {row.mean_run_mae:.4f} | {row.functioning_run_mae:.4f} | {row.zero_run_mae:.4f} |\n'
    stage_dir=output_path.parent
    stage_dir.mkdir(parents=True, exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.v13c_stage_',dir=stage_dir))
    try:
        joblib.dump({'risk_model':risk,'train_oof_calibrator':calibration},staging/'risk_model_train_only.joblib')
        per_window.to_csv(staging/'risk_validation_windows.csv',index=False)
        run_risk.to_csv(staging/'risk_validation_runs.csv',index=False)
        run_scores.to_csv(staging/'run_scores.csv',index=False)
        summary.to_csv(staging/'summary.csv',index=False)
        pd.concat(prediction_rows,ignore_index=True).to_csv(staging/'predictions.csv',index=False)
        # These are exploratory descriptions, not a threshold optimization.
        report=(
            '# V13-C: Zero-active-delivery risk — V9 development only\n\n'
            f'- Training: {int(eligible_train.sum())} eligible windows from 4 independent V9 train families.\n'
            f'- Validation: {int(eligible_val.sum())} eligible windows from 2 V9 validation families.\n'
            f'- V9 validation Brier (uncalibrated): **{brier_score_loss(target_val,raw[eligible_val]):.4f}**.\n'
            f'- V9 validation Brier (train-only calibrated): **{brier_score_loss(target_val,risk_val):.4f}**.\n'
            '- Warning threshold: 0.5, fixed in configuration; no V9 validation threshold search.\n'
            '- Risk attenuation is applied to already learned unconditional forecasts; it can double-count '
            'failure risk and need not improve forecasting accuracy.\n'
            '- The overlapping forecast windows are dependent: run-level scores, rather than window count, '
            'are the primary descriptive aggregation.\n'
            '- These findings are development diagnostics, **not V13 frozen test evidence**.\n\n'
            '## Baseline vs. risk-attenuated V9 validation MAE\n\n'
            + summary_md
            + '\n\n## Next\n\nDecide a single fixed risk formulation and analysis protocol before generating any new V13 test outcome. '
            'Do not select a risk model using future V13 evaluation results.\n'
        )
        (staging/'REPORT.md').write_text(report,encoding='utf-8')
        meta={
            'status':'V9 DEVELOPMENT ONLY — no frozen V13 test outcomes accessed',
            'data':'V9 train and V9 validation exclusively',
            'risk_training':'V9 train only, with leave-one-scenario-family-out OOF sigmoid calibration',
            'risk_features':'V13 identical 99-column history/schedule/config input whitelist',
            'calibration_diagnostics':cv_info,
            'eligibility_min_future_active_bins':int(cfg['min_active_future_bins']),
            'development_run_count':int(data.manifests['validation'].run_id.nunique()),
            'test_plan':'draft only, no simulation',
            'base_prediction_sha256':hash_file(root / DEV_DIR / 'predictions.csv'),
            'source_hashes':{
               RISK_CONFIG:hash_file(config_path),
               'src/simshift_q/benchmarks/v13_reliability.py':hash_file(root/'src/simshift_q/benchmarks/v13_reliability.py'),
               'scripts/run_v13_reliability.py':hash_file(root/'scripts/run_v13_reliability.py'),
            },
        }
        (staging/'provenance.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        digests={p.relative_to(staging).as_posix():hash_file(p) for p in staging.iterdir() if p.is_file()}
        (staging/'sha256.json').write_text(json.dumps(digests,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        staging.rename(output_path)
    except Exception:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    return strength_effect
