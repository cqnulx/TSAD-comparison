"""Empirical marginals frozen at training time."""

import numpy as np

from .base import Base


class Empirical(Base):
    def _fit(self, x):
        self.sorted = np.sort(x, axis=0)
        self.direction = np.sign((x**3).mean(0))

    def tails(self, x):
        n = len(self.sorted)
        left = np.column_stack(
            [np.searchsorted(a, b, side="right") for a, b in zip(self.sorted.T, x.T)]
        )
        right = np.column_stack(
            [n - np.searchsorted(a, b, side="left") for a, b in zip(self.sorted.T, x.T)]
        )
        return -np.log((left + 1) / (n + 1)), -np.log((right + 1) / (n + 1))
