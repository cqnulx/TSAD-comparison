"""Time and local frequency transformers with association discrepancy."""

import torch
from torch import nn

from ...association import Association
from ...neural import WINDOW, Neural


class Detector(Neural):
    def build(self, c):
        return nn.ModuleDict(
            {"time": Association(c, WINDOW), "spectrum": Association(5 * c, WINDOW - 7)}
        )

    @staticmethod
    def spectrum(x):
        frames = x.unfold(1, 8, 1)
        return torch.fft.rfft(frames, norm="ortho").abs().flatten(2)

    def loss(self, x, epoch):
        return self.net["time"].objective(x) + self.net["spectrum"].objective(self.spectrum(x))

    def anomaly(self, x):
        return 0.5 * (self.net["time"].energy(x) + self.net["spectrum"].energy(self.spectrum(x)))
