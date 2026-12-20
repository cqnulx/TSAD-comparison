"""Dual contrast between patch and within-patch attention."""

import torch
from torch import nn

from ...association import discrepancy
from ...neural import WIDTH, WINDOW, Neural


class DualView(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.patch = nn.Linear(p, 2 * WIDTH)
        self.offset = nn.Linear(WINDOW // p, 2 * WIDTH)

    @staticmethod
    def attention(tokens):
        q, k = tokens.chunk(2, dim=-1)
        return ((q @ k.transpose(1, 2)) / WIDTH**0.5).softmax(-1)

    def forward(self, x):
        b, t, c = x.shape
        z = x.transpose(1, 2).reshape(b * c, t // self.p, self.p)
        across = self.attention(self.patch(z))
        within = self.attention(self.offset(z.transpose(1, 2)))
        a = across.repeat_interleave(self.p, 1).repeat_interleave(self.p, 2) / self.p
        w = within.repeat(1, t // self.p, t // self.p) / (t // self.p)
        return a, w


class Detector(Neural):
    def build(self, c):
        return nn.ModuleList([DualView(p) for p in (4, 8)])

    def loss(self, x, epoch):
        loss = 0.0
        for view in self.net:
            a, b = view(x)
            loss = loss + discrepancy(a.detach(), b).mean() - discrepancy(a, b.detach()).mean()
        return loss

    def anomaly(self, x):
        gaps = torch.stack([discrepancy(*v(x)) for v in self.net]).mean(0)
        alignment = (-gaps * 10).softmax(-1)
        return alignment[:, -1].reshape(len(x), -1).mean(1)
