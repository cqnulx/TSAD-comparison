import unittest

import numpy as np
import torch

from tsad_benchmark import GROUPS, METHODS, detect, get_detector
from tsad_benchmark.data import demo


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_detector_contract_and_prefix(self):
        self.assertEqual(len(set(METHODS)), 26)
        self.assertCountEqual([m for group in GROUPS.values() for m in group], METHODS)
        train, test, _ = demo()
        for name in METHODS:
            with self.subTest(method=name):
                model = get_detector(name).fit(train[:150])
                full = model.score(test[:47])
                self.assertEqual(full.shape, (47,))
                self.assertTrue(np.isfinite(full).all())
                self.assertGreater(np.ptp(full), 0.0)
                # End the sequence inside a different batch: future events must not change this prefix.
                np.testing.assert_allclose(model.score(test[:21]), full[:21], atol=2e-5, rtol=2e-4)

    def test_one_row_test_and_single_channel(self):
        train = np.sin(np.arange(32) / 4)
        for name in METHODS:
            with self.subTest(method=name):
                score = detect(train, np.array([3.0]), name)
                self.assertEqual(score.shape, (1,))
                self.assertTrue(np.isfinite(score[0]))

    def test_pca_alignment_on_constant_feature(self):
        x = np.arange(40)
        train = np.column_stack([x, x, np.ones_like(x)])
        test = np.array([[40, 40, 1], [41, 41, 10], [42, 42, 1]])
        np.testing.assert_allclose(detect(train, test, "PCA"), [0, 27, 0], atol=1e-10)

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            get_detector("not-a-model")
        m = get_detector("pca")
        with self.assertRaises(RuntimeError):
            m.score([0])
        with self.assertRaises(ValueError):
            m.fit(np.zeros(31))
        with self.assertRaises(ValueError):
            m.fit([np.inf] * 40)
        with self.assertRaises(ValueError):
            m.fit(np.arange(60)).score([[0, 1]])


if __name__ == "__main__":
    unittest.main()
