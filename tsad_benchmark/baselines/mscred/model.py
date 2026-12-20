"""Multiscale signature matrices with recurrent convolution and temporal attention."""

import torch
from torch import nn

from ...neural import WINDOW, Neural


def signatures(x):
    rows = []
    for stop in range(WINDOW - 12, WINDOW + 1, 4):
        scales = []
        for size in (4, 8, 16):
            w = x[:, stop - size : stop]
            scales.append((w.transpose(1, 2) @ w) / size)
        rows.append(torch.stack(scales, 1))
    return torch.stack(rows, 1)


class SignatureLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SELU())
        self.gates = nn.Conv2d(16, 32, 3, padding=1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 8, 3, padding=1), nn.SELU(), nn.Conv2d(8, 3, 1)
        )

    def forward(self, x):
        matrices = signatures(x)
        hidden = cell = x.new_zeros(len(x), 8, x.shape[-1], x.shape[-1])
        states = []
        for step in matrices.unbind(1):
            features = self.encoder(step)
            i, f, o, g = self.gates(torch.cat([features, hidden], 1)).chunk(4, 1)
            cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            hidden = o.sigmoid() * cell.tanh()
            states.append(hidden)
        seq = torch.stack(states, 1)
        weights = (seq * hidden[:, None]).flatten(2).mean(2).softmax(1)
        attended = (seq * weights[:, :, None, None, None]).sum(1)
        return self.decoder(attended) - matrices[:, -1]


class Detector(Neural):
    def build(self, c):
        self.batch_size = max(1, min(16, 65536 // (c * c)))
        return SignatureLSTM()

    def loss(self, x, epoch):
        return self.net(x).square().mean()

    def anomaly(self, x):
        return self.net(x).square().mean((1, 2, 3))
