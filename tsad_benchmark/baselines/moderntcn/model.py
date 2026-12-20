"""Large-kernel depthwise temporal convolutions with separate channel and feature mixing."""

from torch import nn

from ...neural import WINDOW, Neural


class TemporalBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch = nn.Conv1d(1, 8, 8, stride=4)
        self.time = nn.Sequential(
            nn.Conv1d(8 * c, 8 * c, 7, padding=3, groups=8 * c), nn.BatchNorm1d(8 * c)
        )
        self.feature = self.mix(c * 8, c)
        self.channels = self.mix(c * 8, 8)
        self.head = nn.Linear(8 * (1 + (WINDOW - 8) // 4), WINDOW)

    @staticmethod
    def mix(width, groups):
        return nn.Sequential(
            nn.Conv1d(width, 2 * width, 1, groups=groups),
            nn.GELU(),
            nn.Conv1d(2 * width, width, 1, groups=groups),
        )

    def forward(self, x):
        b, t, c = x.shape
        z = self.patch(x.transpose(1, 2).reshape(b * c, 1, t)).reshape(b, c * 8, -1)
        h = self.feature(self.time(z)).reshape(b, c, 8, -1)
        h = self.channels(h.transpose(1, 2).flatten(1, 2)).reshape(b, 8, c, -1)
        return self.head((h.transpose(1, 2) + z.reshape(b, c, 8, -1)).flatten(2)).transpose(1, 2)


class Detector(Neural):
    def build(self, c):
        return TemporalBlock(c)
