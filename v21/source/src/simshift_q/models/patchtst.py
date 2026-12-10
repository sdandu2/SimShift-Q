"""Compact supervised PatchTST adaptation for one forecasting channel.

Uses the original architecture's key concepts: temporal patches, learnable
positional embeddings, a transformer encoder and a flattened forecast head.
Only the delivery-count channel is used in dataset_v1. This is a fresh,
small implementation, not a verbatim copy or pretrained official model.

Reference: Nie et al. (2023), A Time Series Is Worth 64 Words:
Long-term Forecasting with Transformers, ICLR.
https://github.com/yuqinie98/PatchTST
"""

from __future__ import annotations

import torch
from torch import nn


class PatchTSTForecaster(nn.Module):
    """Forecast a single channel from overlapping temporal patches.

    Input: [batch, lookback, 1]  |  Output: [batch, horizon]
    Setting channels to one is a deliberate standard channel-independent
    target-only baseline, not a multivariate channel-mixing extension.
    """

    def __init__(self, *, lookback: int, horizon: int, patch_length: int = 4,
                 patch_stride: int = 2, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 64, dropout: float = 0.1,
                 revin: bool = True):
        super().__init__()
        if not (0 < patch_length <= lookback):
            raise ValueError("patch_length must be between 1 and lookback")
        if patch_stride < 1 or horizon < 1 or d_model < 1 or n_layers < 1:
            raise ValueError("Invalid PatchTST hyperparameters")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")

        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.patch_length = int(patch_length)
        self.patch_stride = int(patch_stride)
        self.n_patches = (lookback - patch_length) // patch_stride + 1
        self.use_revin = bool(revin)

        self.patch_embedding = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(torch.empty(1, self.n_patches, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.Flatten(start_dim=1), nn.Dropout(dropout),
                                  nn.Linear(self.n_patches * d_model, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.lookback, 1):
            raise ValueError(f"Expected [batch, {self.lookback}, 1]; got {tuple(x.shape)}")

        series = x.squeeze(-1)
        if self.use_revin:
            # Instance statistics come only from the history available at origin.
            center = series.mean(dim=1, keepdim=True)
            scale = torch.sqrt(series.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
            series = (series - center) / scale

        patches = series.unfold(dimension=1, size=self.patch_length, step=self.patch_stride)
        tokens = self.patch_embedding(patches) + self.position_embedding
        encoded = self.encoder(tokens)
        forecast = self.head(encoded)

        if self.use_revin:
            forecast = forecast * scale + center
        return forecast
