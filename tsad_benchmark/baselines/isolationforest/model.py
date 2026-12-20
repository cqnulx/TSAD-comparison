"""Random isolation trees."""

from sklearn.ensemble import IsolationForest

from ...base import Base


class Detector(Base):
    def _fit(self, x):
        self.forest = IsolationForest(n_estimators=100, random_state=42).fit(x)

    def _score(self, x):
        return -self.forest.score_samples(x)
