"""Frequency patches, learned channel masks, and time and spectral reconstruction losses."""

import torch
from torch import nn
from torch.nn import functional as F

from ...neural import WIDTH, WINDOW, Neural

PATCH = 5
STRIDE = 3
BINS = WINDOW // 2 + 1


class SpectralMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask = nn.Sequential(nn.Linear(2 * PATCH, 16), nn.GELU(), nn.Linear(16, 16))
        self.qkv = nn.Linear(2 * PATCH, 3 * WIDTH)
        self.shortcut = nn.Linear(2 * PATCH, WIDTH)
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * PATCH))
        count = 1 + (BINS - PATCH) // STRIDE
        self.register_buffer("coverage", self.merge(torch.ones(1, 1, count, 1, PATCH)))

    @staticmethod
    def merge(x):
        # Average overlapping patches in frequency order, independently for real and imaginary parts.
        b, c, n, parts, p = x.shape
        columns = x.permute(0, 1, 3, 4, 2).reshape(b * c * parts, p, n)
        merged = F.fold(columns, (1, BINS), (1, p), stride=(1, STRIDE))
        return merged.reshape(b, c, parts, BINS)

    def forward(self, x):
        spectrum = torch.fft.rfft(x.transpose(1, 2), norm="ortho")
        patches = spectrum.unfold(-1, PATCH, STRIDE).transpose(1, 2)
        tokens = torch.cat([patches.real, patches.imag], -1)
        keys = F.normalize(self.mask(tokens), dim=-1)
        similarity = keys @ keys.transpose(-1, -2)
        eye = torch.eye(x.size(-1), device=x.device)
        gate = eye + (1 - eye) * torch.sigmoid(6 * (similarity - 0.5))
        q, k, v = self.qkv(tokens).chunk(3, -1)
        logits = q @ k.transpose(-1, -2) / WIDTH**0.5
        attention = (logits + gate.clamp_min(1e-6).log()).softmax(-1)
        outputs = self.output(self.shortcut(tokens) + attention @ v)
        parts = outputs.transpose(1, 2).unflatten(-1, (2, PATCH))
        real, imag = (self.merge(parts) / self.coverage).unbind(2)
        prediction = torch.complex(real, imag)
        recovered = torch.fft.irfft(prediction, n=WINDOW, norm="ortho").transpose(1, 2)
        frequency = (prediction - spectrum).abs().mean((1, 2))
        # Encourage the mask to keep strongly related channels with few extra edges.
        affinity = F.normalize(tokens, dim=-1)
        correlation = affinity @ affinity.transpose(-1, -2)
        match = -(gate * correlation).sum(-1) / gate.sum(-1)
        penalty = match.mean() + 0.1 * (gate - eye).mean()
        return (recovered - x).square().mean(-1), frequency, penalty


class Detector(Neural):
    def build(self, c):
        return SpectralMixer()

    def train_model(self, train):
        mask = list(self.net.mask.parameters())
        backbone = [p for name, p in self.net.named_parameters() if not name.startswith("mask.")]
        optimizers = [torch.optim.AdamW(parameters, lr=0.002) for parameters in (backbone, mask)]
        for _ in range(self.epochs):
            for indices in torch.randperm(len(train), device=self.device).split(self.batch_size):
                x = train[indices]
                for i, opt in enumerate(optimizers):
                    self.net.zero_grad(set_to_none=True)
                    time, freq, penalty = self.net(x)
                    loss = time.mean() + 0.2 * freq.mean() + i * 0.1 * penalty
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                    opt.step()

    def anomaly(self, x):
        time, freq, _ = self.net(x)
        return time[:, -1] + 0.2 * freq
