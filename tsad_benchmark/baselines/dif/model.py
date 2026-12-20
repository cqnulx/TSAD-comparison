"""Isolation trees on random deep representations with split deviation scoring."""

import numpy as np
from sklearn.ensemble import IsolationForest

from ...base import Base


class Detector(Base):
    def _fit(self, x):
        rng = np.random.default_rng(42)
        self.members = []
        for seed in range(8):
            first = rng.normal(size=(x.shape[1], 32)) / np.sqrt(x.shape[1])
            second = rng.normal(size=(32, 12)) / np.sqrt(32)
            z = np.maximum(0, x @ first) @ second
            mu, sd = z.mean(0), z.std(0) + 1e-6
            forest = IsolationForest(
                n_estimators=8, max_samples=min(len(x), 256), random_state=seed
            ).fit(np.tanh((z - mu) / sd))
            self.members.append((first, second, mu, sd, forest))

    def _score(self, x):
        scores = []
        for first, second, mu, sd, forest in self.members:
            z = np.tanh((np.maximum(0, x @ first) @ second - mu) / sd)
            deviation = np.zeros(len(x))
            for estimator in forest.estimators_:
                tree = estimator.tree_
                sample, node = estimator.decision_path(z).nonzero()
                keep = tree.feature[node] >= 0
                sample, node = sample[keep], node[keep]
                distance = np.abs(z[sample, tree.feature[node]] - tree.threshold[node])
                deviation += np.bincount(sample, weights=distance, minlength=len(x)) / np.maximum(
                    1, np.bincount(sample, minlength=len(x))
                )
            scores.append(-forest.score_samples(z) * deviation / len(forest.estimators_))
        return np.mean(scores, axis=0)
