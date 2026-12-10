"""Compact channel-fusion PatchTST *adaptation* for controlled ablations.

Each input channel is patchified and passed through the same temporal encoder
(channel-independent backbone). Unlike the original PatchTST forecast head,
this adaptation joins encoded channels into one shared prediction head. An
optional branch receives known, future *schedule* coordinates; never outcomes.

The inputs are already scaled using training-only statistics from dataset_v2.
We deliberately omit window-wise RevIN in this variant to allow nonzero
forecasts when the entire pre-start history consists of zeros. Compare the
single-channel version of THIS architecture before attributing a gain to
extra features. This is not the official PatchTST implementation or weights.
"""

from __future__ import annotations

import torch
from torch import nn


class FeatureFusionPatchTST(nn.Module):
    def __init__(self, *, lookback: int, horizon: int, n_channels: int,
                 n_future_features: int = 0, patch_length: int = 4,
                 patch_stride: int = 2, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 64, dropout: float = 0.1):
        super().__init__()
        if not 1 <= patch_length <= lookback or patch_stride < 1:
            raise ValueError("Invalid patch size/stride")
        if min(lookback, horizon, n_channels, n_layers, n_heads, d_model) < 1:
            raise ValueError("Invalid model dimensions")
        if n_future_features < 0 or d_model % n_heads:
            raise ValueError("Invalid future-feature count or attention heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.lookback = lookback
        self.horizon = horizon
        self.n_channels = n_channels
        self.n_future_features = n_future_features
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        n_patches = 1 + (lookback - patch_length) // patch_stride
        self.n_patches = n_patches
        self.patch_embedding = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(torch.empty(1, n_patches, d_model))
        nn.init.normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        input_width = n_channels * n_patches * d_model + horizon * n_future_features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_width, horizon))

    def forward(self, history: torch.Tensor, future_known: torch.Tensor | None = None) -> torch.Tensor:
        if history.ndim != 3 or history.shape[1:] != (self.lookback, self.n_channels):
            raise ValueError(f"Expected history [batch,{self.lookback},{self.n_channels}]")
        batch_size = history.shape[0]
        # [B,L,C] -> [B,C,L] -> [B*C,n_patches,patch_length]
        channel_history = history.transpose(1, 2).reshape(batch_size * self.n_channels, self.lookback)
        patches = channel_history.unfold(1, self.patch_length, self.patch_stride)
        encoded = self.encoder(self.patch_embedding(patches) + self.position_embedding)
        pooled = encoded.reshape(batch_size, self.n_channels * self.n_patches * encoded.shape[-1])
        if self.n_future_features:
            if (future_known is None or future_known.ndim != 3 or
                future_known.shape != (batch_size, self.horizon, self.n_future_features)):
                raise ValueError("Required future-known schedule has wrong shape")
            pooled = torch.cat([pooled, future_known.reshape(batch_size, -1)], dim=1)
        elif future_known is not None and future_known.numel():
            raise ValueError("This model has no future-known inputs")
        return self.head(pooled)
