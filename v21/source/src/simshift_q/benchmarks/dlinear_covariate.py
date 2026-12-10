"""Small DLinear-inspired decomposition with known future schedule covariates.

NOT a verbatim reproduction of official DLinear; intended as a strong
transparent architectural comparison on the same 16 -> 5 horizon task.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np


def train_predict_dlinear(x_train: np.ndarray, future_train: np.ndarray, y_train: np.ndarray,
                          x_val: np.ndarray, future_val: np.ndarray, y_val: np.ndarray, *,
                          seed: int = 31, quick: bool = False) -> np.ndarray:
    import torch
    from torch import nn
    import torch.nn.functional as F

    dims = (x_train.ndim, future_train.ndim, y_train.ndim, x_val.ndim,
            future_val.ndim, y_val.ndim)
    if dims != (3, 3, 2, 3, 3, 2):
        raise ValueError("Expected X [N,L,C], F [N,H,3], y [N,H]")
    if not len(x_train) or not len(x_val) or (x_train.shape[1:] != x_val.shape[1:]
        or future_train.shape[1:] != future_val.shape[1:]
        or y_train.shape[1:] != y_val.shape[1:]
        or len(x_train) != len(y_train) or len(x_train) != len(future_train)
        or len(x_val) != len(y_val) or len(x_val) != len(future_val)):
        raise ValueError("Incompatible development shapes")
    if future_train.shape[2] != 3 or future_train.shape[1] != y_train.shape[1]:
        raise ValueError("Future covariates must be the three known schedule features")
    if any(not np.isfinite(a).all() for a in (x_train, future_train, y_train,
                                               x_val, future_val, y_val)):
        raise ValueError("Nonfinite training data")
    L, C, H = x_train.shape[1], x_train.shape[2], y_train.shape[1]

    class DLinearCovariate(nn.Module):
        def __init__(self):
            super().__init__()
            self.seasonal = nn.Linear(L, H)
            self.trend = nn.Linear(L, H)
            self.head = nn.Linear(C * H + H * 3, H)

        def forward(self, x, known):
            z = x.transpose(1, 2)  # N, C, L
            # Replicated edges avoid injecting fake zeros into short histories.
            padded = F.pad(z, (2, 2), mode="replicate")
            trend = F.avg_pool1d(padded, kernel_size=5, stride=1)
            season = z - trend
            p = self.seasonal(season) + self.trend(trend)
            return self.head(torch.cat([p.reshape(len(x), -1),
                                        known.reshape(len(x), -1)], dim=1))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DLinearCovariate().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xx, ff, yy = (torch.as_tensor(a, dtype=torch.float32) for a in
                  (x_train, future_train, y_train))
    vx, vf, vy = (torch.as_tensor(a, dtype=torch.float32) for a in
                  (x_val, future_val, y_val))
    best_loss, best_weights, stale = float("inf"), None, 0
    epochs = 10 if quick else 70
    for _ in range(epochs):
        model.train()
        for indices in np.array_split(rng.permutation(len(xx)), max(1, (len(xx) + 127) // 128)):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xx[indices], ff[indices]), yy[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            error = float(F.mse_loss(model(vx, vf), vy))
        if error < best_loss - 1e-7:
            best_loss, best_weights, stale = error, deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= (5 if quick else 12):
            break
    if best_weights is None:
        raise RuntimeError("No DLinear checkpoint selected")
    model.load_state_dict(best_weights)
    model.eval()
    with torch.inference_mode():
        return model(vx, vf).numpy()
