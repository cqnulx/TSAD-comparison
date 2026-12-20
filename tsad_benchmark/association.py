"""Attention distributions used by the time and time-frequency detectors."""

import torch
from torch import nn
from torch.nn import functional as F

from .neural import WIDTH


def discrepancy(p, q):
    p, q = p.clamp_min(1e-7), q.clamp_min(1e-7)
    return ((p - q) * (p.log() - q.log())).sum(-1)


class Association(nn.Module):
    def __init__(self, channels, length):
        super().__init__()
        self.input = nn.Linear(channels, WIDTH)
        self.position = nn.Parameter(torch.randn(length, WIDTH) * 0.02)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.scale = nn.Linear(WIDTH, 1)
        self.readout = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, channels)
        )
        steps = torch.arange(length, dtype=torch.float)
        self.register_buffer("distance", (steps[:, None] - steps).square())

    def forward(self, x):
        z = self.input(x) + self.position
        q, k, v = self.qkv(z).chunk(3, -1)
        series = ((q @ k.transpose(1, 2)) / WIDTH**0.5).softmax(-1)
        sigma = 0.2 + 3 * self.scale(z.detach()).sigmoid()
        prior = (-self.distance / (2 * sigma.square())).softmax(-1)
        recovered = self.readout(z + series @ v)
        return (recovered - x).square().mean(-1), series, prior

    def objective(self, x):
        error, series, prior = self(x)
        # Fit the prior to the learned association while pushing the series away.
        fit = discrepancy(series.detach(), prior)
        oppose = discrepancy(series, prior.detach())
        return error.mean() + 0.05 * (fit - oppose).mean()

    def energy(self, x):
        error, series, prior = self(x)
        relevance = F.softmax(-discrepancy(series, prior), dim=1)
        return (error * relevance)[:, -1] * x.shape[1]
