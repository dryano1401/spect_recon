import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import filters as flt  # noqa: E402
from recon import ReconConfig  # noqa: E402


class FilterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.vol = np.zeros((40, 48, 48), np.float32)
        self.vol[10:30, 14:34, 14:34] = 100.0
        self.noisy = self.vol + rng.normal(0, 10, self.vol.shape).astype(np.float32)

    def test_butterworth_response_and_total(self):
        h = flt.butterworth_response((80, 80, 80), 0.5, 5, 2.5)
        self.assertAlmostEqual(float(h[0, 0, 0]), 1.0, places=6)
        # frequency 0.05 cycles/mm = 0.5 c/cm along x (bin 0.05 * 80 * 2.5 = 10) -> amplitude 1/sqrt(2)
        k = 10
        self.assertAlmostEqual(float(h[0, 0, k]), 1 / np.sqrt(2), places=2)
        out = flt.butterworth(self.noisy, 0.5, 5, 4.0)
        self.assertAlmostEqual(out.sum() / self.noisy.sum(), 1.0, delta=0.01)
        flat = (slice(15, 25), slice(19, 29), slice(19, 29))
        self.assertLess(out[flat].std(), 0.5 * self.noisy[flat].std())

    def test_noise_sd_estimate(self):
        self.assertAlmostEqual(flt.noise_sd(self.noisy), 10.0, delta=1.0)

    def test_nlm_denoises_and_keeps_edges(self):
        out = flt.nonlocal_means(self.noisy, 1.0, 3, 5)
        flat = (slice(15, 25), slice(19, 29), slice(19, 29))
        self.assertLess(out[flat].std(), 0.5 * self.noisy[flat].std())
        self.assertAlmostEqual(out[flat].mean(), 100.0, delta=2.0)
        # edge profile: NLM keeps a sharper step than a Gaussian with similar flat-region noise
        g = flt.gaussian(self.noisy, 12.0, 4.0)
        self.assertLess(g[flat].std(), self.noisy[flat].std())
        def step_width(v):
            p = v[20, 24, 4:24]
            return int(np.sum((p > 10) & (p < 90)))
        self.assertLessEqual(step_width(out), step_width(g))

    def test_recon_config_default_filter(self):
        s = ReconConfig().filter_spec()
        self.assertEqual((s.kind, s.fwhm_mm), ("gaussian", 4.0))
        s = ReconConfig(postfilter=flt.FilterSpec("butterworth", cutoff_cpcm=0.7)).filter_spec()
        self.assertEqual(s.label(), "Butterworth 0.7 c/cm o5")


if __name__ == "__main__":
    unittest.main()
