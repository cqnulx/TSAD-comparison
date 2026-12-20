"""Linear temporal map centered on the last observation."""

from torch import nn

from ...neural import WINDOW, Neural


class Centered(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = nn.Linear(WINDOW, WINDOW)

    def forward(self, x):
        last = x[:, -1:]
        return self.mapping((x - last).transpose(1, 2)).transpose(1, 2) + last


class Detector(Neural):
    def build(self, c):
        return Centered()
