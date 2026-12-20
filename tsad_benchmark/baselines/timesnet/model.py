"""FFT period discovery and two-dimensional convolution over period grids."""

import torch
from torch import nn
from torch.nn import functional as F

from ...neural import WIDTH, WINDOW, Neural


class PeriodBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Linear(c, WIDTH)
        self.kernels = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(WIDTH, 16, k, padding=k // 2),
                nn.GELU(),
                nn.Conv2d(16, WIDTH, k, padding=k // 2),
            )
            for k in (1, 3, 5)
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH, c)

    def forward(self, x):
        z = self.embed(x)
        # Discover the two strongest non-DC periods for each sample independently.
        amplitudes = torch.fft.rfft(z, dim=1).abs().mean(-1)[:, 1:]
        peaks, bins = amplitudes.topk(2, dim=1)
        weights = peaks.softmax(-1)
        mixed = torch.zeros_like(z)
        periods = WINDOW // (bins + 1)
        for period in torch.unique(periods).tolist():
            rows, rank = torch.where(periods == period)
            padded = F.pad(z[rows], (0, 0, 0, (-WINDOW) % period))
            grid = padded.transpose(1, 2).reshape(len(rows), WIDTH, -1, period)
            conv = torch.stack([k(grid) for k in self.kernels]).mean(0)
            restored = conv.flatten(2).transpose(1, 2)[:, :WINDOW]
            mixed = mixed.index_add(0, rows, restored * weights[rows, rank, None, None])
        return self.output(self.norm(z + mixed))


class Detector(Neural):
    def build(self, c):
        return PeriodBlock(c)
