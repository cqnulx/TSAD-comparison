"""Distance to a one-class hypersphere center."""

import torch
from torch import nn

from ...neural import WINDOW, Neural


class Detector(Neural):
    def build(self, c):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(WINDOW * c, 64, bias=False),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 16, bias=False),
        )

    def train_model(self, train):
        with torch.no_grad():
            center = self.net(train).mean(0)
            sign = torch.where(center >= 0, 1.0, -1.0)
            self.center = sign * center.abs().clamp_min(0.1)
        super().train_model(train)

    def loss(self, x, epoch):
        return self.anomaly(x).mean()

    def anomaly(self, x):
        return (self.net(x) - self.center).square().sum(-1)
