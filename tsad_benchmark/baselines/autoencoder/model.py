"""Dense bottleneck reconstruction."""

from torch import nn

from ...neural import WINDOW, Neural


class Detector(Neural):
    def build(self, c):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(WINDOW * c, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
            nn.ReLU(),
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, WINDOW * c),
            nn.Unflatten(1, (WINDOW, c)),
        )
