"""Input arrays and a reproducible sensor example."""

import numpy as np


def load(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    return np.loadtxt(path, delimiter=",", ndmin=2)


def demo():
    """Return a clean training split, a test split with three events and point labels."""
    rng = np.random.default_rng(42)
    t = np.arange(512)
    x = np.column_stack([np.sin(t / 7), np.cos(t / 7), np.sin(t / 7) + 0.4 * np.cos(t / 13)])
    x += rng.normal(0, 0.06, size=x.shape)
    train, test = x[:384], x[384:]
    labels = np.zeros(len(test), dtype=int)
    test[17, 0] += 5
    test[49:59, 1] -= 2
    test[94:109, 2] *= -1
    labels[17] = labels[49:59] = labels[94:109] = 1
    return train, test, labels
