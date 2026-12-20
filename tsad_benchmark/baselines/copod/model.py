"""Empirical copula tail surprisal."""

import numpy as np

from ...tails import Empirical


class Detector(Empirical):
    def _score(self, x):
        left, right = self.tails(x)
        skew = -np.sign(self.direction - 1) * left + np.sign(self.direction + 1) * right
        return np.maximum((left + right) / 2, skew).sum(1)
