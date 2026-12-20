"""Shared encoder and two adversarial reconstruction decoders."""

import torch
from torch import nn

from ...neural import WINDOW, Neural


class PairedDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c * WINDOW
        self.encoder = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU())
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, n)) for _ in range(2)
        )

    def forward(self, x):
        z = self.encoder(x.flatten(1))
        first = self.decoders[0](z)
        second = self.decoders[1](z)
        cycle = self.decoders[1](self.encoder(first))
        return [(p.reshape_as(x) - x).square() for p in (first, second, cycle)]


class Detector(Neural):
    def build(self, c):
        return PairedDecoder(c)

    def train_model(self, train):
        optimizers = [
            torch.optim.Adam([*self.net.encoder.parameters(), *head.parameters()], lr=0.002)
            for head in self.net.decoders
        ]
        for epoch in range(1, self.epochs + 1):
            for indices in torch.randperm(len(train), device=self.device).split(self.batch_size):
                for i, opt in enumerate(optimizers):
                    self.net.zero_grad(set_to_none=True)
                    errors = self.net(train[indices])
                    loss = errors[i].mean() / epoch + (-1) ** i * (1 - 1 / epoch) * errors[2].mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                    opt.step()

    def anomaly(self, x):
        first, _, cycle = self.net(x)
        return 0.5 * (first + cycle)[:, -1].mean(1)
