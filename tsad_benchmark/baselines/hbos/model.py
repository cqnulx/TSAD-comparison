"""Feature-wise histogram rarity."""

import numpy as np

from ...base import Base


class Detector(Base):
    def _fit(self, x):
        self.bins = []
        for col in x.T:
            counts, edges = np.histogram(col, bins=10)
            self.bins.append(
                (edges, -np.log((counts + 1) / (len(col) + 11)), np.log(len(col) + 11))
            )

    def _score(self, x):
        score = np.zeros(len(x))
        for col, (edges, rarity, outside) in zip(x.T, self.bins):
            idx = np.searchsorted(edges[1:-1], col, side="right")
            score += np.where((col < edges[0]) | (col > edges[-1]), outside, rarity[idx])
        return score
