"""Projection count statistics.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import projstats as pst  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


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
