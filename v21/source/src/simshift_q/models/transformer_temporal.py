"""Compact task-specific attention models, not official paper reproductions.
All consume observed [B,16,5] and future-known schedule [B,5,3] only.
"""
from __future__ import annotations
import torch
from torch import nn
from simshift_q.models.lightweight_temporal import _Base
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST

ARCHITECTURES=('patchtst_legacy','patchtst_shared','itransformer','tft_lite')

class LegacyPatch(_Base):
    """D3 architecture: retain the four zero configuration slots, not information."""
    def __init__(self):
        super().__init__()
        self.net=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=5,n_future_features=7,
            patch_length=4,patch_stride=2,d_model=32,n_heads=4,n_layers=2,d_ff=64,dropout=.1)
    def forward(self,history,future_known=None):
        self.check(history,future_known)
        return self.net(history,torch.cat((future_known,future_known.new_zeros(len(history),5,4)),dim=-1))


def encoder():
    layer=nn.TransformerEncoderLayer(32,4,64,.1,activation='gelu',batch_first=True,norm_first=True)
    return nn.TransformerEncoder(layer,2,norm=nn.LayerNorm(32),enable_nested_tensor=False)

class ScheduleQueries(nn.Module):
    """Horizon-specific schedule queries attend to encoded observed variables."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(3,32)
        self.position=nn.Parameter(torch.randn(1,5,32)*.02)
        self.attention=nn.MultiheadAttention(32,4,dropout=.1,batch_first=True)
        self.norm=nn.LayerNorm(32)
        self.head=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,tokens,future):
        q=self.embed(future)+self.position
        z,_=self.attention(q,tokens,tokens,need_weights=False)
        return self.head(self.norm(q+z)).squeeze(-1)

class SharedPatch(_Base):
    """Independent patch encoders, shared temporal weights, late channel fusion."""
    def __init__(self):
        super().__init__()
        self.patch=nn.Linear(4,32)
        self.position=nn.Parameter(torch.randn(1,7,32)*.02)
        self.encoder=encoder()
        self.pool=nn.Linear(7*32,32)
        self.channel=nn.Parameter(torch.randn(1,5,32)*.02)
        self.decoder=ScheduleQueries()
    def encode_channels(self,history):
        b=len(history)
        patches=history.transpose(1,2).reshape(b*5,16).unfold(1,4,2)
        z=self.encoder(self.patch(patches)+self.position)
        return self.pool(z.flatten(1)).reshape(b,5,32)
    def forward(self,history,future_known=None):
        self.check(history,future_known)
        return self.decoder(self.encode_channels(history)+self.channel,future_known)

class InvertedTransformer(_Base):
    """One token per observed variable; attention across variables, not time."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(16,32)
        self.channel=nn.Parameter(torch.randn(1,5,32)*.02)
        self.encoder=encoder()
        self.decoder=ScheduleQueries()
    def forward(self,history,future_known=None):
        self.check(history,future_known)
        return self.decoder(self.encoder(self.embed(history.transpose(1,2))+self.channel),future_known)

class VariableSelection(nn.Module):
    """Softmax variable weights and variable-specific scalar embeddings."""
    def __init__(self,n):
        super().__init__()
        self.weights=nn.Sequential(nn.Linear(n,32),nn.GELU(),nn.Linear(32,n))
        self.embeddings=nn.ModuleList(nn.Linear(1,32) for _ in range(n))
    def forward(self,x):
        w=self.weights(x).softmax(dim=-1)
        z=torch.stack([p(x[...,i:i+1]) for i,p in enumerate(self.embeddings)],dim=-2)
        return (z*w.unsqueeze(-1)).sum(dim=-2)

class TFTLite(_Base):
    """Variable selection, recurrent local processing, gated history attention.
    Point forecasts only; no static covariates, official TFT quantile head or
    interpretability claims. Future recurrent inputs are schedule only.
    """
    def __init__(self):
        super().__init__()
        self.past_select=VariableSelection(5)
        self.future_select=VariableSelection(3)
        self.past=nn.LSTM(32,32,batch_first=True)
        self.future=nn.LSTM(32,32,batch_first=True)
        self.attn=nn.MultiheadAttention(32,4,dropout=.1,batch_first=True)
        self.gate=nn.Linear(32,64)
        self.norm=nn.LayerNorm(32)
        self.head=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,history,future_known=None):
        self.check(history,future_known)
        h,state=self.past(self.past_select(history))
        q,_=self.future(self.future_select(future_known),state)
        z,_=self.attn(q,h,h,need_weights=False)
        a,b=self.gate(z).chunk(2,dim=-1)
        return self.head(self.norm(q+a*b.sigmoid())).squeeze(-1)


def build_backbone(name):
    return dict(patchtst_legacy=LegacyPatch,patchtst_shared=SharedPatch,
                itransformer=InvertedTransformer,tft_lite=TFTLite)[name]()
