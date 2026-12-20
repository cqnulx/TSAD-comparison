"""Shared training loop and trailing windows for the neural detectors."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import Base

WINDOW = 32
WIDTH = 32


def encoder(width=WIDTH):
    layer = nn.TransformerEncoderLayer(
        width, 4, width * 2, dropout=0.0, batch_first=True, activation="gelu"
    )
    return nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)


class SequenceEncoder(nn.Module):
    def __init__(self, channels, length=WINDOW):
        super().__init__()
        self.input = nn.Linear(channels, WIDTH)
        self.position = nn.Parameter(torch.randn(1, length, WIDTH) * 0.02)
        self.encoder = encoder()

    def forward(self, x):
        return self.encoder(self.input(x) + self.position)


class Neural(Base):
    """Fit on fixed-length training windows and score the final sample of each test window."""

    epochs = 5
    batch_size = 32

    def _fit(self, x):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.channels = x.shape[1]
        self.history = x[-(WINDOW - 1) :].copy()
        series = torch.as_tensor(x, dtype=torch.float32)
        windows = series.unfold(0, WINDOW, 1).transpose(1, 2)
        # Include the last complete window, even when the sample count is not a multiple of the stride.
        count = min(4096, (len(windows) + 2) // 3)
        train = windows[torch.linspace(0, len(windows) - 1, max(1, count)).round().long()].to(
            self.device
        )
        devices = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(42)
            if devices:
                torch.cuda.manual_seed(42)
            self.net = self.build(self.channels).to(self.device)
            self.train_model(train)
            self.net.eval()

    def train_model(self, train):
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.002, weight_decay=1e-4)
        for epoch in range(1, self.epochs + 1):
            for indices in torch.randperm(len(train), device=self.device).split(self.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = self.loss(train[indices], epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training objective")
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                optimizer.step()

    def loss(self, x, epoch):
        return F.mse_loss(self.net(x), x)

    def anomaly(self, x):
        return (self.net(x)[:, -1] - x[:, -1]).square().mean(-1)

    @torch.inference_mode()
    def _score(self, x):
        joined = torch.as_tensor(np.concatenate([self.history, x]), dtype=torch.float32)
        windows = joined.unfold(0, WINDOW, 1).transpose(1, 2)
        return torch.cat(
            [self.anomaly(b.to(self.device)).cpu() for b in windows.split(self.batch_size)]
        ).numpy()
