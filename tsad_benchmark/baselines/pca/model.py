"""Principal subspace reconstruction residual."""

import numpy as np

from ...base import Base


class Detector(Base):
    def _fit(self, x):
        _, s, v = np.linalg.svd(x, full_matrices=False)
        rank = np.searchsorted(np.cumsum(s**2), 0.90 * (s @ s)) + 1
        self.basis = v[: min(rank, len(v) - 1)]

    def _score(self, x):
        residual = x - (x @ self.basis.T) @ self.basis
        return np.mean(residual**2, axis=1)
