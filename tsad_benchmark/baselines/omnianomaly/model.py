"""Stochastic recurrent latent variables with a planar flow and Gaussian likelihood."""

import torch
from torch import nn
from torch.nn import functional as F

from ...neural import WIDTH, Neural


class RecurrentFlow(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder = nn.GRU(c, WIDTH, batch_first=True)
        self.posterior = nn.Linear(WIDTH, 16)
        self.w = nn.Parameter(torch.randn(8) * 0.1)
        self.u = nn.Parameter(torch.randn(8) * 0.1)
        self.b = nn.Parameter(torch.zeros(1))
        self.transition = nn.Linear(8, 8)
        self.decoder = nn.GRU(8, WIDTH, batch_first=True)
        self.likelihood = nn.Linear(WIDTH, c * 2)

    def forward(self, x):
        states, _ = self.encoder(x)
        mean, log_std = self.posterior(states).chunk(2, -1)
        log_std = log_std.clamp(-4, 2)
        noise = torch.randn_like(mean) if self.training else torch.zeros_like(mean)
        z = mean + log_std.exp() * noise
        # An invertible planar flow: constrain w^T u > -1 and track the log Jacobian.
        inner = self.w @ self.u
        u = self.u + (F.softplus(inner) - 1 - inner) * self.w / self.w.square().sum().clamp_min(
            1e-8
        )
        h = torch.tanh(z @ self.w + self.b)
        z = z + h.unsqueeze(-1) * u
        logdet = (1 + (1 - h.square()) * (self.w @ u)).clamp_min(1e-7).log()
        prior = F.pad(self.transition(z[:, :-1]), (0, 0, 1, 0))
        kl = (0.5 * ((z - prior).square() - noise.square()) - log_std).sum(-1) - logdet
        decoded, _ = self.decoder(z)
        loc, scale = self.likelihood(decoded).chunk(2, -1)
        scale = F.softplus(scale) + 0.05
        nll = (scale.log() + 0.5 * ((x - loc) / scale).square()).mean(-1)
        return nll, kl


class Detector(Neural):
    def build(self, c):
        return RecurrentFlow(c)

    def loss(self, x, epoch):
        nll, kl = self.net(x)
        return nll.mean() + 0.01 * kl.mean()

    def anomaly(self, x):
        return self.net(x)[0][:, -1]
