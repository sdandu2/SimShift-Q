"""Training-only checkpoint selection for PatchTST feature-fusion variants."""

from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fit_feature_model(model, X_train, F_train, y_train, X_val, F_val, y_val, *,
                      device, learning_rate=1e-3, weight_decay=1e-4,
                      batch_size=64, max_epochs=80, patience=12, seed=31):
    values = (X_train, F_train, y_train, X_val, F_val, y_val)
    if any(not np.isfinite(v).all() for v in values):
        raise ValueError("Non-finite arrays")
    if not len(X_train) or not len(X_val):
        raise ValueError("Train/validation cannot be empty")
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("Invalid training settings")
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*[torch.from_numpy(v) for v in (X_train, F_train, y_train)]),
                        batch_size=batch_size, shuffle=True, generator=generator)
    val_x, val_f, val_y = [torch.from_numpy(v).to(device) for v in (X_val, F_val, y_val)]
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    best_loss, best_epoch, best_weights, stale = float("inf"), 0, None, 0
    rows = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, fb, yb in loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb, fb if fb.shape[-1] else None), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.detach()) * len(xb)
        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(val_x, val_f if val_f.shape[-1] else None), val_y))
        rows.append({"epoch": epoch, "train_mse": total / len(X_train), "val_mse": val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss, best_epoch = val_loss, epoch
            best_weights, stale = deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            print(f"Epoch {epoch:3d} | train {rows[-1]['train_mse']:.4f} | validation {val_loss:.4f}")
        if stale >= patience:
            break
    if best_weights is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_weights)
    return pd.DataFrame(rows), best_epoch


def predict_feature_model(model, X, F, *, device, batch_size=256):
    if not len(X):
        raise ValueError("Empty prediction input")
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start:start + batch_size]).to(device)
            fb = torch.from_numpy(F[start:start + batch_size]).to(device)
            outputs.append(model(xb, fb if fb.shape[-1] else None).cpu().numpy())
    return np.concatenate(outputs, axis=0)
