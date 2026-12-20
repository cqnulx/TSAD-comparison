"""Channel-independent patch transformer."""

from torch import nn

from ...neural import WIDTH, WINDOW, Neural, SequenceEncoder


class Patches(nn.Module):
    def __init__(self):
        super().__init__()
        count = 1 + (WINDOW - 8) // 4
        self.encoder = SequenceEncoder(8, count)
        self.head = nn.Linear(count * WIDTH, WINDOW)

    def forward(self, x):
        b, t, c = x.shape
        patches = x.transpose(1, 2).unfold(2, 8, 4).reshape(b * c, -1, 8)
        latent = self.encoder(patches)
        return self.head(latent.flatten(1)).view(b, c, t).transpose(1, 2)


class Detector(Neural):
    def build(self, c):
        return Patches()
