"""Small supervised training loop with validation-only early stopping."""

from __future__ import annotations

from copy import deepcopy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int = 31) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_forecaster(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, *, device: torch.device,
                   learning_rate: float = 1e-3, weight_decay: float = 1e-4,
                   max_epochs: int = 80, patience: int = 12,
                   batch_size: int = 32, seed: int = 31) -> tuple[pd.DataFrame, int]:
    """Fit with MSE; return epoch history and best (1-based) epoch."""
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("Epoch, patience and batch size must be positive")
    if not all(np.isfinite(v).all() for v in (X_train, y_train, X_val, y_val)):
        raise ValueError("Non-finite training/validation arrays")
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Train and validation must be nonempty")
    if X_train.ndim != 3 or X_train.shape[-1] != 1 or y_train.ndim != 2:
        raise ValueError("Invalid training array shape")

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size, shuffle=True, generator=generator,
    )
    model.to(device)
    val_x = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_function = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    stale = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_total += float(loss.detach().item()) * len(features)

        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_function(model(val_x), val_y).item())
        train_loss = train_loss_total / len(X_train)
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            print(f"Epoch {epoch:3d} | train MSE {train_loss:.4f} | validation MSE {val_loss:.4f}")
        if stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint found")
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch


def predict_forecaster(model: nn.Module, X: np.ndarray, *, device: torch.device,
                       batch_size: int = 128) -> np.ndarray:
    model.eval()
    forecasts = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            features = torch.from_numpy(X[start:start + batch_size]).to(device)
            forecasts.append(model(features).cpu().numpy())
    if not forecasts:
        raise ValueError("Cannot predict an empty dataset")
    return np.concatenate(forecasts, axis=0)
