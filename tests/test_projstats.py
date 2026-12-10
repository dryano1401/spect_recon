"""Projection count statistics.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import projstats as pst  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

import deadtime as dtm  # noqa: E402
import pipeline as pl  # noqa: E402
from recon import ReconConfig  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


class TestDeadTimeModel(unittest.TestCase):
    def test_factor_inverts_the_models(self):
        n, tau = np.array([1e3, 5e4, 2e5, 5e5]), 0.55
        m = n * np.exp(-n * tau * 1e-6)
        np.testing.assert_allclose(pst.deadtime_factor(m, tau) * m, n, rtol=1e-9)
        m = n / (1 + n * tau * 1e-6)
        np.testing.assert_allclose(pst.deadtime_factor(m, tau, "non-paralyzable") * m, n, rtol=1e-9)
        # small losses: both models give 1 + rate * tau
        self.assertAlmostEqual(float(pst.deadtime_factor(3000.0, tau)), 1 + 3000 * tau * 1e-6, places=5)

    def test_limits(self):
        np.testing.assert_array_equal(pst.deadtime_factor([0.0, 1e5], 0.0), [1.0, 1.0])
        self.assertEqual(float(pst.deadtime_factor(0.0, 0.55)), 1.0)
        self.assertTrue(np.isnan(pst.deadtime_factor(1e6, 0.55)))          # above the paralyzable maximum 1/(e tau)
        with self.assertRaises(ValueError):
            pst.deadtime_factor(1e3, 0.55, "other")


@unittest.skipUnless(HAVE, "real projection data not available")
class TestDeadTimeOnData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")

    def test_rate_and_stats(self):
        ps = self.ps
        rate = pst.all_window_rate(ps)
        self.assertEqual(rate.shape, (ps.n_det, ps.n_view))
        self.assertAlmostEqual(float(rate.sum()) * ps.frame_duration_ms / 1000.0, float(ps.counts.sum(dtype=np.int64)), delta=1.0)
        st = pst.deadtime_stats(ps, 0.55)
        self.assertEqual([r["head"] for r in st], list(range(1, ps.n_det + 1)))
        for h, r in enumerate(st):
            self.assertAlmostEqual(r["rate_mean_cps"], float(rate[h].mean()), places=6)
            self.assertAlmostEqual(r["loss_mean_pct"], 100 * r["rate_mean_cps"] * 0.55e-6, delta=0.01)   # low rate
            self.assertLessEqual(r["loss_mean_pct"], r["loss_max_pct"])
        np.testing.assert_allclose(dtm.live_fraction(ps, 0.55), 1.0 / pst.deadtime_factor(rate, 0.55))
        with self.assertRaises(ValueError):
            dtm.live_fraction(ps, 5000.0)                                   # rate impossible for such a slow detector

    def test_reconstruction_follows_the_correction(self):
        """With an exaggerated constant the corrected image is higher by what the counts predict."""
        ctx = pl.ReconContext(None)
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False, rows=(30, 52))
        try:
            r = dtm.impact(ctx, [self.ps], cfg, 20.0)[0]
        finally:
            ctx.close()
        self.assertGreater(r["predicted_pct"], 3.0)
        self.assertAlmostEqual(r["volume_pct"], r["predicted_pct"], delta=0.5)
        self.assertAlmostEqual(r["hot_pct"], r["predicted_pct"], delta=1.0)
        self.assertGreater(r["hot_voxels"], 0)


@unittest.skipUnless(HAVE, "real projection data not available")
class TestProjectionStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")

    def test_projection_counts_add_up(self):
        ps = self.ps
        total = 0
        for w in range(ps.n_win):
            c = pst.projection_counts(ps, w)
            self.assertEqual(c.shape, (ps.n_det, ps.n_view))
            # one projection checked directly against its frame
            self.assertEqual(int(c[1, 5]), int(ps.counts[ps.index[w, 1, 5]].sum()))
            total += int(c.sum())
        self.assertEqual(total, int(ps.counts.sum(dtype=np.int64)))          # every frame is in exactly one window

    def test_window_stats(self):
        ps = self.ps
        st = pst.window_stats(ps)
        self.assertEqual(len(st), ps.n_win)
        self.assertEqual([r["role"] for r in st[:2]], ["photopeak", "scatter"])
        pp = st[0]
        c = pst.projection_counts(ps, 0)
        self.assertEqual(pp["total"], int(c.sum()))
        self.assertEqual(sum(pp["per_head"]), pp["total"])
        self.assertEqual(pp["projections"], ps.n_det * ps.n_view)
        self.assertAlmostEqual(pp["proj_mean"] * pp["projections"], pp["total"], delta=1e-6 * pp["total"])
        self.assertLessEqual(pp["proj_min"], pp["proj_mean"])
        self.assertGreaterEqual(pp["proj_max"], pp["proj_mean"])
        self.assertAlmostEqual(pp["stop_mean"], pp["proj_mean"] * ps.n_det, delta=1e-6 * pp["stop_mean"])
        self.assertAlmostEqual(pp["rate_cps"], pp["total"] / (ps.n_view * ps.frame_duration_ms / 1000.0), places=6)
        self.assertGreater(pp["max_pixel"], 0)

    def test_selection_counts(self):
        ps = self.ps
        full = pst.selection_counts(ps, np.arange(ps.n_view))
        self.assertEqual(full, float(pst.projection_counts(ps, 0).sum()))
        even, odd = pst.selection_counts(ps, np.arange(0, ps.n_view, 2)), pst.selection_counts(ps, np.arange(1, ps.n_view, 2))
        self.assertEqual(even + odd, full)
        self.assertEqual(pst.selection_counts(ps, np.arange(ps.n_view), 0.5), full / 2)
        self.assertEqual(pst.selection_counts(ps, []), 0.0)

    def test_csv_rows(self):
        rows = pst.csv_rows([self.ps, self.ps])
        self.assertEqual(len(rows), 2 * self.ps.n_win)
        self.assertEqual(set(rows[0]), set(pst.CSV_FIELDS))
        self.assertIsInstance(rows[0]["per_head"], str)


if __name__ == "__main__":
    unittest.main()
