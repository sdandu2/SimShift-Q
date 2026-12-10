"""Schedule-conditioned lightweight temporal baselines for 16 -> 5 forecasting.
Adaptations, not exact reproductions of the original published architectures.
Inputs: normalized observed history [B,16,5], known future schedule [B,5,3].
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES = ('dlinear', 'nlinear', 'tcn', 'gru')

class _Base(nn.Module):
    def __init__(self, lookback=16, horizon=5, channels=5, future_channels=3):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.channels, self.future_channels = channels, future_channels

    def check(self, history, future):
        if history.ndim != 3 or history.shape[1:] != (self.lookback, self.channels):
            raise ValueError('Unexpected history dimensions')
        if future is None or future.shape != (len(history), self.horizon, self.future_channels):
            raise ValueError('Expected only the known future schedule')

class DLinear(_Base):
    """Moving-average trend and residual, each mapped linearly to the horizon."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        n = self.lookback * self.channels
        self.trend = nn.Linear(n, self.horizon)
        self.residual = nn.Linear(n, self.horizon)
        self.schedule = nn.Linear(self.horizon * self.future_channels, self.horizon, bias=False)

    def forward(self, history, future_known=None):
        self.check(history, future_known)
        x = history.transpose(1,2)
        trend = F.avg_pool1d(F.pad(x,(2,2),mode='replicate'), kernel_size=5, stride=1)
        return self.trend(trend.flatten(1)) + self.residual((x-trend).flatten(1)) + self.schedule(future_known.flatten(1))

class NLinear(_Base):
    """Subtract the last observation per channel; restore the delivery anchor."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.linear = nn.Linear(self.lookback*self.channels+self.horizon*self.future_channels,self.horizon)

    def forward(self, history, future_known=None):
        self.check(history, future_known)
        last = history[:,-1:,:]
        x = torch.cat(((history-last).flatten(1),future_known.flatten(1)),dim=1)
        # History channel zero and target use the same normalization.
        return self.linear(x) + last[:,0,0:1]

class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x,((self.kernel_size[0]-1)*self.dilation[0],0)))

class _TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers=nn.Sequential(CausalConv(width,width,3,dilation=dilation),nn.ReLU(),nn.Dropout(.1),
                                  CausalConv(width,width,3,dilation=dilation),nn.ReLU(),nn.Dropout(.1))
    def forward(self,x):
        return F.relu(x+self.layers(x))

class TCN(_Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.project=nn.Conv1d(self.channels,32,1)
        self.blocks=nn.Sequential(*[_TemporalBlock(32,d) for d in (1,2,4)])
        self.head=nn.Linear(32+self.horizon*self.future_channels,self.horizon)
    def forward(self, history, future_known=None):
        self.check(history, future_known)
        h=self.blocks(self.project(history.transpose(1,2)))[:,:,-1]
        return self.head(torch.cat((h,future_known.flatten(1)),dim=1))

class GRU(_Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gru=nn.GRU(self.channels,32,batch_first=True)
        self.head=nn.Linear(32+self.horizon*self.future_channels,self.horizon)
    def forward(self,history,future_known=None):
        self.check(history, future_known)
        _,h=self.gru(history)
        return self.head(torch.cat((h[-1],future_known.flatten(1)),dim=1))


def build_backbone(name):
    return dict(dlinear=DLinear,nlinear=NLinear,tcn=TCN,gru=GRU)[name]()
