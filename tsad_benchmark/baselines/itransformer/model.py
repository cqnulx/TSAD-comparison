"""Variable tokens with attention across channels."""

from torch import nn

from ...neural import WIDTH, WINDOW, Neural, encoder


class Inverted(nn.Module):
    def __init__(self):
        super().__init__()
        self.variables = nn.Sequential(
            nn.Linear(WINDOW, WIDTH), encoder(), nn.Linear(WIDTH, WINDOW)
        )

    def forward(self, x):
        return self.variables(x.transpose(1, 2)).transpose(1, 2)


class Detector(Neural):
    def build(self, c):
        return Inverted()
