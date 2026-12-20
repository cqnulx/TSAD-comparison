"""Separate linear maps for trend and seasonal residuals."""

from torch import nn
from torch.nn import functional as F

from ...neural import WINDOW, Neural


class Decomposition(nn.Module):
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(WINDOW, WINDOW)
        self.season = nn.Linear(WINDOW, WINDOW)

    def forward(self, x):
        x = x.transpose(1, 2)
        mean = F.avg_pool1d(F.pad(x, (4, 4), mode="replicate"), 9, stride=1)
        return (self.trend(mean) + self.season(x - mean)).transpose(1, 2)


class Detector(Neural):
    def build(self, c):
        return Decomposition()
