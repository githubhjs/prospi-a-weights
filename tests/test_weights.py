"""Synthetic sanity checks for the weight estimator (run: python -m unittest discover -s tests)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from prospi_weights import weights as W  # noqa: E402


def synth(true_w, n=800, noise=0.5, pooled=False, seed=0):
    rng = np.random.default_rng(seed)
    k = len(true_w)
    stats = rng.normal(0, 1, (n, k))
    counts = rng.integers(150, 600, (n, k)).astype(float)
    x = W.index_from(stats, counts, np.array(true_w), pooled)
    y = 50 + 10 * x + rng.normal(0, noise, n)
    groups = np.arange(n)
    return stats, counts, y, groups


class WeightRecovery(unittest.TestCase):
    def test_recovers_known_weights(self):
        true = np.array([0.4, 0.3, 0.2, 0.1])
        s, c, y, g = synth(true)
        fit = W.fit_weights(s, c, y, pooled=False)
        self.assertLess(np.abs(fit.weights - true).max(), 0.06)
        self.assertGreater(fit.r2, 0.9)

    def test_recovers_pooled_variant(self):
        true = np.array([0.5, 0.3, 0.2])
        s, c, y, g = synth(true, pooled=True, seed=3)
        fit = W.fit_weights(s, c, y, pooled=True)
        self.assertLess(np.abs(fit.weights - true).max(), 0.08)

    def test_extra_lag_gets_little_weight(self):
        true = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
        s, c, y, g = synth(true, seed=5)
        fit = W.fit_weights(s, c, y, pooled=False)
        self.assertLess(fit.weights[3:].sum(), 0.08)

    def test_missing_seasons_renormalise(self):
        stats = np.array([[1.0, 5.0], [2.0, 0.0]])
        counts = np.array([[100.0, 100.0], [100.0, 0.0]])
        x = W.index_from(stats, counts, np.array([0.5, 0.5]), pooled=False)
        self.assertAlmostEqual(x[0], 3.0)
        self.assertAlmostEqual(x[1], 2.0)

    def test_grouped_cv_runs(self):
        s, c, y, g = synth(np.array([0.6, 0.4]), n=300)
        self.assertLess(W.grouped_cv(s, c, y, g, pooled=False), 1.0)


if __name__ == "__main__":
    unittest.main()
