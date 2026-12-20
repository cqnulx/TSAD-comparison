"""Gaussian prior and learned series attention with a minimax discrepancy."""

from ...association import Association
from ...neural import WINDOW, Neural


class Detector(Neural):
    def build(self, c):
        return Association(c, WINDOW)

    def loss(self, x, epoch):
        return self.net.objective(x)

    def anomaly(self, x):
        return self.net.energy(x)
