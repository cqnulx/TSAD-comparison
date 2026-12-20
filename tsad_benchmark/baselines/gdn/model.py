"""Learned sensor graph with top-k neighborhoods and forecast deviation."""

import torch
from torch import nn
from torch.nn import functional as F

from ...neural import WIDTH, WINDOW, Neural


class SensorGraph(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(c, WIDTH))
        self.history = nn.Linear(WINDOW - 1, WIDTH)
        self.source = nn.Linear(2 * WIDTH, 1)
        self.target = nn.Linear(2 * WIDTH, 1)
        self.head = nn.Sequential(nn.Linear(WIDTH, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        e = F.normalize(self.embedding, dim=-1)
        neighbors = (e @ e.T).topk(min(len(e), 5)).indices
        features = self.history(x[:, :-1].transpose(1, 2))
        nodes = torch.cat([features, e.expand_as(features)], -1)
        weights = F.leaky_relu(
            self.source(nodes) + self.target(nodes).squeeze(-1)[:, neighbors], 0.2
        ).softmax(-1)
        combined = (weights.unsqueeze(-1) * features[:, neighbors]).sum(2)
        return self.head((combined + features) * self.embedding).squeeze(-1)


class Detector(Neural):
    def build(self, c):
        return SensorGraph(c)

    def loss(self, x, epoch):
        return F.mse_loss(self.net(x), x[:, -1])

    def train_model(self, train):
        super().train_model(train)
        with torch.no_grad():
            errors = torch.cat(
                [(self.net(b) - b[:, -1]).abs() for b in train.split(self.batch_size)]
            )
            q1, self.center, q3 = torch.quantile(
                errors, torch.tensor([0.25, 0.5, 0.75], device=self.device), dim=0
            )
            self.spread = (q3 - q1).clamp_min(1e-4)

    def anomaly(self, x):
        errors = (self.net(x) - x[:, -1]).abs()
        return ((errors - self.center) / self.spread).amax(1)
