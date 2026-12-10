"""Projector / OSEM tests on a synthetic phantom.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from recon import ReconConfig, ReconSystem  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()
ROWS = (30, 60)


def phantom():
    nz, n, dx = 128, 128, 4.795
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(n), np.arange(n), indexing="ij")
    c = (n - 1) / 2
    cyl = (((yy - c) ** 2 + (xx - c) ** 2) * dx * dx <= 70 ** 2) & (zz > 34) & (zz < 56)
    act = np.zeros((nz, n, n), np.float32)
    act[cyl] = 0.5
    sph = ((zz - 45) ** 2 + (yy - 70) ** 2 + (xx - 50) ** 2) * dx * dx <= 14 ** 2
    act[sph] = 5.0
    mu = np.zeros_like(act)
    mu[cyl] = 0.0135
    return act, mu, cyl & ~sph, sph


@unittest.skipUnless(HAVE, "real SPECT data not available")
class ProjectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0004-00001.dcm")
        cls.act, cls.mu, cls.warm, cls.hot = phantom()

    def test_geometry_from_dicom(self):
        from recon import view_table
        vt = view_table(self.ps)
        self.assertEqual(len(vt.alpha), 96)
        self.assertAlmostEqual(abs(vt.alpha[1] - vt.alpha[0]), np.radians(3.75), places=6)
        self.assertAlmostEqual(abs(vt.alpha[48] - vt.alpha[0]), np.pi, delta=np.radians(1.0))  # heads 180 deg apart
        self.assertAlmostEqual(vt.z_row0, 1306.695, places=2)

    def test_scatter_estimate_is_the_window_formula(self):
        """S = k * (photopeak width / scatter width) * lower-window counts, k = 0.5 by default (TEW, empty upper window)."""
        self.assertEqual(ReconConfig().scatter_k, 0.5)
        wp, ws = self.ps.windows[0], self.ps.windows[1]
        ratio = (wp.upper - wp.lower) / (ws.upper - ws.lower)
        for k in (0.5, 1.0):
            s = ReconSystem(self.ps, ReconConfig(rows=ROWS, attenuation=False, psf=False, scatter_k=k,
                                                 scatter_smooth_fwhm=0.0))
            S, lower = s.scatter_estimate(self.ps.counts), s.projections(self.ps.counts, 1)
            s.close()
            np.testing.assert_allclose(S, k * ratio * lower, rtol=1e-5)
        s = ReconSystem(self.ps, ReconConfig(rows=ROWS, attenuation=False, psf=False))      # smoothing keeps the total
        S, lower = s.scatter_estimate(self.ps.counts), s.projections(self.ps.counts, 1)
        s.close()
        self.assertAlmostEqual(float(S.sum()) / (0.5 * ratio * float(lower.sum())), 1.0, delta=0.02)

    def test_adjoint_pair(self):
        s = ReconSystem(self.ps, ReconConfig(rows=ROWS, scatter=False), mu=self.mu)
        f = self.act[ROWS[0]:ROWS[1]]
        g = np.random.default_rng(0).random((s.n_views, s.nz, s.nc), dtype=np.float32)
        lhs = float((s.forward(f) * g).sum())
        rhs = float((f * s.back(g, np.arange(s.n_views))).sum())
        s.close()
        self.assertAlmostEqual(lhs / rhs, 1.0, delta=0.01)

    def test_attenuation_correction_recovers_noise_free_data(self):
        truth = self.act[ROWS[0]:ROWS[1]]
        gen = ReconSystem(self.ps, ReconConfig(rows=ROWS, scatter=False, psf=False), mu=self.mu)
        proj = gen.forward(truth)
        counts = np.zeros(self.ps.counts.shape, np.float32)
        counts[gen.vt.frames(self.ps, 0)[:, None], ROWS[0]:ROWS[1]] = 0
        counts[gen.vt.frames(self.ps, 0), ROWS[0]:ROWS[1], :] = proj
        gen.close()
        for ac, lo, hi in ((True, 0.93, 1.07), (False, 0.3, 0.8)):
            s = ReconSystem(self.ps, ReconConfig(iterations=6, subsets=8, rows=ROWS, scatter=False, psf=False,
                                                 attenuation=ac, postfilter_fwhm=0.0), mu=self.mu if ac else None)
            rec = s.reconstruct(counts)
            s.close()
            warm = rec[(self.warm)[ROWS[0]:ROWS[1]]].mean() / truth[self.warm[ROWS[0]:ROWS[1]]].mean()
            self.assertTrue(lo < warm < hi, f"AC={ac}: warm-region recovery {warm:.3f} outside ({lo}, {hi})")


if __name__ == "__main__":
    unittest.main()
