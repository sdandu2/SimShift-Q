"""Nonnegative count head and weighted, delay-balanced training for V4."""

from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class CountForecastHead(nn.Module):
    """Wrap normalized forecasting outputs with a smooth nonnegative count mapping."""

    def __init__(self, backbone: nn.Module, target_mean: float, target_std: float, nonnegative: bool):
        super().__init__()
        if target_std <= 0 or not np.isfinite(target_std) or not np.isfinite(target_mean):
            raise ValueError('Invalid target scale')
        self.backbone = backbone
        self.nonnegative = bool(nonnegative)
        self.register_buffer('target_mean', torch.tensor(float(target_mean), dtype=torch.float32))
        self.register_buffer('target_std', torch.tensor(float(target_std), dtype=torch.float32))

    def forward(self, history, future_known=None):
        y = self.backbone(history, future_known)
        if not self.nonnegative:
            return y
        physical = y * self.target_std + self.target_mean
        physical = F.softplus(physical)
        return (physical - self.target_mean) / self.target_std


def delay_weights(index: pd.DataFrame, *, reference_weight: float, other_weight: float) -> np.ndarray:
    if not (np.isfinite(reference_weight) and np.isfinite(other_weight)
            and reference_weight > 0 and other_weight > 0):
        raise ValueError('Weights must be finite positive values')
    if 'classical_delay_ms' not in index.columns:
        raise ValueError('Missing delay metadata')
    delay=index['classical_delay_ms'].to_numpy(float)
    return np.where(np.isclose(delay, 0.1), reference_weight, other_weight).astype(np.float32)


def fit_physical_v4(model, X_train, F_train, y_train, train_weights,
                    X_val, F_val, y_val, val_weights, val_delays, *,
                    device, learning_rate=1e-3, weight_decay=1e-4, batch_size=64,
                    max_epochs=80, patience=12, seed=31):
    """Train with optional weighted MSE; select all models on one fixed validation score."""
    for v in (X_train, F_train, y_train, train_weights, X_val, F_val, y_val, val_weights, val_delays):
        if not np.isfinite(v).all():
            raise ValueError('Nonfinite training values')
    if (not len(X_train) or not len(X_val) or len(train_weights) != len(X_train)
            or len(val_weights) != len(X_val) or len(val_delays) != len(X_val)):
        raise ValueError('Invalid row counts')
    if (np.min(train_weights) <= 0 or np.min(val_weights) <= 0
            or batch_size < 1 or max_epochs < 1 or patience < 1):
        raise ValueError('Invalid training hyperparameters')
    loader=DataLoader(TensorDataset(*[torch.as_tensor(v) for v in (X_train,F_train,y_train,train_weights)]),
                      batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    xv,fv,yv,wv=(torch.as_tensor(v,device=device) for v in (X_val,F_val,y_val,val_weights))
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)
    best=float('inf'); best_epoch=0; state=None; stale=0; history=[]
    model.to(device)
    for epoch in range(1,max_epochs+1):
        model.train(); numerator=0.; denominator=0.
        for xb,fb,yb,wb in loader:
            xb,fb,yb,wb=(v.to(device) for v in (xb,fb,yb,wb))
            optimizer.zero_grad(set_to_none=True)
            predicted=model(xb, fb if fb.shape[-1] else None)
            per_window=(predicted-yb).square().mean(dim=1)
            loss=(per_window*wb).sum()/wb.sum()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            numerator+=float((per_window.detach()*wb).sum()); denominator+=float(wb.sum())
        model.eval()
        with torch.inference_mode():
            pv=model(xv,fv if fv.shape[-1] else None)
            per_window=(pv-yv).square().mean(dim=1)
            val=float((per_window*wv).sum()/wv.sum())
            raw=per_window.detach().cpu().numpy()
        record={'epoch':epoch,'train_weighted_mse':numerator/denominator,'val_weighted_mse':val}
        for delay in sorted(set(map(float,val_delays))):
            record[f'val_mse_{delay:g}ms']=float(np.mean(raw[np.isclose(val_delays,delay)]))
        history.append(record)
        if val < best - 1e-7:
            best=val;best_epoch=epoch;state=deepcopy(model.state_dict());stale=0
        else:
            stale+=1
        if epoch==1 or epoch%10==0 or stale>=patience:
            print(f'Epoch {epoch:3d} | train {record["train_weighted_mse"]:.4f} | validation {val:.4f}')
        if stale>=patience:
            break
    if state is None: raise RuntimeError('No checkpoint selected')
    model.load_state_dict(state)
    return pd.DataFrame(history), best_epoch


def physical_postprocess(predictions: np.ndarray, *, active_mask: np.ndarray | None = None,
                         clip: bool = False, schedule_gate: bool = False):
    """Return original count units; no test-fitted thresholds."""
    p=np.asarray(predictions,dtype=np.float64).copy()
    if schedule_gate:
        if active_mask is None or active_mask.shape != p.shape:
            raise ValueError('Active schedule mask must match predictions')
        p *= active_mask
    if clip:
        p=np.maximum(p,0.)
    return p
