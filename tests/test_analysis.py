"""Tests for the VOI statistics.  Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import make_vois, measure, smallest_acceptable, summarize, voi_bbox_rows  # noqa: E402
from thinning import thin_counts  # noqa: E402


class VoiTests(unittest.TestCase):
    def test_threshold_voi_and_rows(self):
        v = np.zeros((20, 8, 8))
        v[5:8, 3:5, 3:5] = 10.0
        v[6, 3, 3] = 2.0
        m = make_vois(v, (0.4,))["VOI>=40%max"]
        self.assertEqual(int(m.sum()), 11)
        self.assertEqual(voi_bbox_rows(m, 2), (3, 10))
        self.assertEqual(voi_bbox_rows(m, 50), (0, 20))

    def test_measure(self):
        ref = np.full((4, 4, 4), 2.0)
        vol = ref * 1.1
        m = measure(vol, ref, np.ones_like(ref, bool), 0.1)
        self.assertAlmostEqual(m["nrmse_pct"], 10.0, places=6)
        self.assertAlmostEqual(m["total"], 64 * 2.2)
        self.assertAlmostEqual(m["volume_ml"], 6.4)

    def test_true_sd_correction(self):
        """Thinning one Poisson dataset: realization spread under-reports the SD of independent acquisitions by sqrt(1-p)."""
        rng = np.random.default_rng(11)
        lam, n_pix, p = 4.0, 400, 0.5
        n_ind, n_real = 1500, 300
        # ground truth: SD of a VOI total from independent acquisitions at level p
        ind = np.array([rng.poisson(lam * p, n_pix).sum() for _ in range(n_ind)], float)
        sd_true = ind.std(ddof=1) / ind.mean()
        # emulate thinning: many thinnings of a few base datasets; pool conditional SDs
        conds = []
        for _ in range(40):
            base = rng.poisson(lam, n_pix).astype(np.uint16)
            tots = np.array([thin_counts(base, p, rng).sum() for _ in range(n_real)], float)
            conds.append(tots.std(ddof=1) / tots.mean())
        sd_cond = float(np.mean(conds))
        self.assertAlmostEqual(sd_cond / np.sqrt(1 - p), sd_true, delta=0.12 * sd_true)
        self.assertLess(sd_cond, 0.85 * sd_true)   # uncorrected spread really is too small

    def test_summary_and_acceptance(self):
        rows = []
        rng = np.random.default_rng(3)
        for p, t in ((0.5, 4.0), (0.25, 2.0), (0.1, 0.8)):
            for r in range(300):   # enough realizations that the mean's standard error (<1%) is below the 2% bias
                rows.append({"bed": "B1", "voi": "V", "retain": p, "time_per_view_s": t, "realization": r,
                             "total": 100.0 * (1.0 + (0.02 if p == 0.1 else 0.0) + rng.normal(0, 0.03 / np.sqrt(p) * np.sqrt(1 - p))),
                             "nrmse_pct": 5.0})
        s = summarize(rows, {("B1", "V"): 100.0})
        self.assertEqual([r["retain_pct"] for r in s], [50.0, 25.0, 10.0])
        self.assertAlmostEqual(s[2]["bias_pct"], 2.0, delta=3.0)
        best = smallest_acceptable(s, "B1", "V", max_bias_pct=10, max_sd_pct=50)
        self.assertEqual(best["time_per_view_s"], 0.8)
        # true SDs by construction: 50% -> 4.2%, 25% -> 6.0%, 10% -> 10%; a 6.5% limit must stop before 0.8 s
        strict = smallest_acceptable(s, "B1", "V", max_bias_pct=10, max_sd_pct=6.5)
        self.assertEqual(strict["time_per_view_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
