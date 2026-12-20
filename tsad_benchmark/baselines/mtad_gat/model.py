"""Feature and temporal graph attention with GRU forecasting and reconstruction."""

import torch
from torch import nn

from ...neural import WIDTH, WINDOW, Neural


class GraphAttention(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.query = nn.Linear(dimensions, 16)
        self.key = nn.Linear(dimensions, 16)
        self.metric = nn.Linear(16, 1, bias=False)

    def forward(self, x):
        edges = self.query(x).unsqueeze(2) + self.key(x).unsqueeze(1)
        weights = self.metric(torch.tanh(edges)).squeeze(-1).softmax(-1)
        return weights @ x


class FeatureTimeNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.filter = nn.Conv1d(c, c, 5, padding=2)
        self.features = GraphAttention(WINDOW - 1)
        self.time = GraphAttention(c)
        self.encoder = nn.GRU(3 * c, WIDTH, batch_first=True)
        self.forecast = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, c))
        self.decoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.output = nn.Linear(WIDTH, c)

    def forward(self, x):
        features = self.filter(x[:, :-1].transpose(1, 2)).relu()
        h = features.transpose(1, 2)
        z = torch.cat([h, self.features(features).transpose(1, 2), self.time(h)], -1)
        states, _ = self.encoder(z)
        context = states[:, -1:]
        forecast = self.forecast(context[:, 0])
        decoded, _ = self.decoder(context.expand(-1, WINDOW - 1, -1))
        return (forecast - x[:, -1]).square(), (self.output(decoded) - x[:, :-1]).square()


class Detector(Neural):
    def build(self, c):
        return FeatureTimeNet(c)

    def loss(self, x, epoch):
        forecast, reconstruction = self.net(x)
        return forecast.mean() + reconstruction.mean()

    def anomaly(self, x):
        forecast, reconstruction = self.net(x)
        return (forecast + reconstruction[:, -1]).mean(-1)
