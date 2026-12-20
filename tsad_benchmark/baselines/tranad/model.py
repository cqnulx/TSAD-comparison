"""Two-pass transformer reconstruction with error conditioning."""

import torch
from torch import nn

from ...neural import WIDTH, Neural, SequenceEncoder


class TwoPass(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder = SequenceEncoder(2 * c)
        self.target = nn.Linear(c, WIDTH)
        self.decoders = nn.ModuleList(
            nn.TransformerDecoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0, batch_first=True)
            for _ in range(2)
        )
        self.output = nn.Linear(WIDTH, c)

    def forward(self, x):
        query = self.target(x[:, -1:])
        memory = self.encoder(torch.cat([x, torch.zeros_like(x)], -1))
        first = self.output(self.decoders[0](query, memory))
        focus = (x - first).square()
        revised = self.encoder(torch.cat([x, focus], -1))
        second = self.output(self.decoders[1](query, revised))
        return [(y[:, 0] - x[:, -1]).square().mean(-1) for y in (first, second)]


class Detector(Neural):
    def build(self, c):
        return TwoPass(c)

    def loss(self, x, epoch):
        a, b = self.net(x)
        return (a / epoch + (1 - 1 / epoch) * b).mean()

    def anomaly(self, x):
        return self.net(x)[1]
