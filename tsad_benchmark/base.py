"""Train-only scaling and the shared detector contract."""

import numpy as np


def matrix(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a finite, nonempty array shaped (time, channels)")
    return a


class Base:
    def fit(self, train):
        x = matrix(train)
        if len(x) < 32:
            raise ValueError("Provide at least 32 training time steps")
        self.ready = False
        self.mean = x.mean(0)
        std = x.std(0)
        self.scale = np.where(std < 1e-8, 1.0, std)
        self._fit((x - self.mean) / self.scale)
        self.ready = True
        return self

    def score(self, test):
        if not getattr(self, "ready", False):
            raise RuntimeError("Call fit(train) before score(test)")
        x = matrix(test)
        if x.shape[1] != len(self.mean):
            raise ValueError("Train and test must have the same channel count")
        values = np.asarray(self._score((x - self.mean) / self.scale), dtype=float)
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise FloatingPointError("Expected one finite anomaly score per test row")
        return values
