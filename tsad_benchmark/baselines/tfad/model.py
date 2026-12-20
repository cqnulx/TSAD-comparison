"""Time and Fourier encoders contrasting context and suspect windows."""

import torch
from torch import nn
from torch.nn import functional as F

from ...neural import Neural


def branch(inputs):
    return nn.Sequential(
        nn.Conv1d(inputs, 24, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(24, 24, 3, dilation=2, padding=2),
        nn.GELU(),
        nn.AdaptiveMaxPool1d(1),
        nn.Flatten(),
    )


class Contrast(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.time = branch(c)
        self.freq = branch(2 * c)

    def encode(self, x):
        freq = torch.fft.rfft(x, norm="ortho")
        return self.time(x), self.freq(torch.cat([freq.real, freq.imag], 1))

    def forward(self, x):
        window = x.transpose(1, 2)
        context = self.encode(window[:, :, :-8])
        complete = self.encode(window)
        return sum(1 - F.cosine_similarity(a, b) for a, b in zip(context, complete))


class Detector(Neural):
    def build(self, c):
        return Contrast(c)

    def loss(self, x, epoch):
        altered = x.clone()
        rows = torch.arange(len(x), device=x.device)
        offset = torch.randint(1, 9, (len(x),), device=x.device)
        altered[rows, -offset] += torch.randn_like(x[:, 0]) * 4
        return (self.net(x) + F.relu(0.8 - self.net(altered))).mean()

    def anomaly(self, x):
        return self.net(x)
