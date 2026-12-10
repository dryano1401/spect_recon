"""Tests for the stop-suggestion module.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import angle_info as ai  # noqa: E402
import angle_suggest as sg  # noqa: E402
from recon import ReconConfig, ReconSystem  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


def toy_model(n_stops=12, k=6, n_pix=40, level=400.0, seed=0) -> sg.LocalModel:
    """A small random model: one head, smooth positive responses that change with the view angle."""
    rng = np.random.default_rng(seed)
    alpha = np.linspace(0, np.pi, n_stops, endpoint=False)
    x = np.arange(n_pix)
    G = []
    for a in alpha:
        centres = n_pix / 2 + (np.arange(k) - (k - 1) / 2) * 5.0 * np.cos(a + 0.3 * np.arange(k))
        G.append((np.exp(-0.5 * ((x[None, :] - centres[:, None]) / 3.0) ** 2) * (0.6 + 0.4 * rng.random((k, 1)))).astype(np.float32))
    theta = (level * (0.5 + rng.random(k))).astype(np.float32)
    scat = [np.full(n_pix, 0.05 * level, np.float32) for _ in alpha]
    ybar = [(g.T @ theta + s).astype(np.float32) for g, s in zip(G, scat)]
    w = np.zeros(k, np.float32)
    w[k // 2 - 1:k // 2 + 1] = 1.0
    return sg.LocalModel(G, scat, ybar, [y.copy() for y in ybar], theta, np.ones(k, np.float32), w, k,
                         np.arange(n_stops), alpha, n_stops, 4, 3, (0, 1, 0, 1, 0, 1), (1, 1))


def toy_info(n=12, k=3):
    rng = np.random.default_rng(1)
    Fs = np.empty((n, k, k))
    for s in range(n):
        a = rng.normal(size=(k, k + 2)) * (1 + np.cos(2 * np.pi * s / n)) + 0.3
        Fs[s] = a @ a.T
    info = ai.ViewInfo.__new__(ai.ViewInfo)
    info.fisher_stop = Fs
    info.c = np.array([1.0, 0.0, 0.0])
    return info


class SearchPiecesTests(unittest.TestCase):
    def test_density_spacing(self):
        flat = sg.select_density(np.ones(48), 12, 1.0)
        self.assertEqual(len(flat), 12)
        self.assertEqual(set(np.diff(flat).tolist()), {4})                    # flat weight -> evenly spaced
        w = np.r_[np.full(24, 4.0), np.full(24, 1.0)]
        d = sg.select_density(w, 12, 1.0)
        self.assertEqual(len(set(d.tolist())), 12)
        self.assertGreater((d < 24).sum(), (d >= 24).sum())                   # denser where the weight is higher
        self.assertGreater((d >= 24).sum(), 0)                                # but no empty arc
        self.assertEqual(len(sg.select_density(np.r_[100.0, np.ones(9)], 5, 3.0)), 5)     # clashes are resolved

    def test_even_offset(self):
        self.assertEqual(list(sg.select_even_offset(12, 4, 0)), [0, 3, 6, 9])
        self.assertEqual(list(sg.select_even_offset(12, 4, 2)), [2, 5, 8, 11])


class ModelSizeTests(unittest.TestCase):
    def test_box_never_cuts_the_target(self):
        tgt = np.zeros((40, 64, 64), bool)
        tgt[10:21, 20:31, 25:44] = True
        for pz, pxy in ((2, 2), (6, 2), (7, 5), (30, 9)):
            z0, z1, y0, y1, x0, x1 = sg._box(tgt, 3, 1, pz, pxy)
            inside = np.zeros_like(tgt)
            inside[z0:z1, y0:y1, x0:x1] = True
            self.assertTrue(inside[tgt].all())

    def test_patches_grow_to_meet_the_limit(self):
        tgt = np.zeros((60, 128, 128), bool)
        tgt[5:55, 40:80, 40:80] = True                                    # organ-sized target
        fine = sg._n_patches(sg._box(tgt, 6, 2, 2, 2), 2, 2)
        self.assertGreater(fine, 10000)                                   # 2-voxel patches would be far too many
        pz, pxy = sg.choose_patch(tgt, 6, 2, 2, 2, 800)
        self.assertLessEqual(sg._n_patches(sg._box(tgt, 6, 2, pz, pxy), pz, pxy), 800)
        self.assertGreaterEqual(pz, pxy)                                  # the axial size is coarsened first
        small = np.zeros((60, 128, 128), bool)
        small[20:24, 60:64, 60:66] = True
        self.assertEqual(sg.choose_patch(small, 6, 2, 2, 2, 800), (2, 2))  # a small target keeps the requested size
        self.assertEqual(sg.choose_patch(small, 6, 2, 1, 1, 5000), (1, 1))


class LocalModelTests(unittest.TestCase):
    def test_all_stops_is_the_reference(self):
        m = toy_model()
        p = m.predict(np.arange(m.n_stops))
        self.assertAlmostEqual(p["bias_pct"], 0.0, places=6)
        self.assertAlmostEqual(p["measured_pct"], 0.0, places=6)
        self.assertGreater(p["sd_pct"], 0.0)
        self.assertAlmostEqual(p["error_pct"], p["sd_pct"], places=6)

    def test_predicted_noise_matches_simulated_noise(self):
        m = toy_model()
        for stops in (np.arange(12), np.arange(0, 12, 2), np.array([0, 1, 2, 3, 8])):
            p = m.predict(stops, dwell=1.0)
            d = m.noisy_check(stops, 1.0, n=1500, seed=5)
            self.assertAlmostEqual(d.std(ddof=1) / p["sd_pct"], 1.0, delta=0.08)
            self.assertAlmostEqual(d.mean(), p["bias_pct"], delta=4 * p["sd_pct"] / np.sqrt(1500) + 0.1)

    def test_noise_scales_with_dwell(self):
        m = toy_model()
        s = np.arange(0, 12, 3)
        self.assertAlmostEqual(m.predict(s, 4.0)["sd_pct"] * 2, m.predict(s, 1.0)["sd_pct"], places=6)
        self.assertAlmostEqual(m.predict(s, 4.0)["bias_pct"], m.predict(s, 1.0)["bias_pct"], places=9)

    def test_same_view_same_noise(self):
        m = toy_model()
        a = m.noisy_check(np.arange(12), 1.0, n=4, seed=1)
        b = m.noisy_check(np.arange(12), 1.0, n=4, seed=1)
        self.assertTrue(np.allclose(a, b))
        self.assertFalse(np.allclose(a, m.noisy_check(np.arange(12), 1.0, n=4, seed=2)))

    def test_suggest(self):
        m, info = toy_model(), toy_info()
        st = sg.SuggestSettings(keeps=(6, 4, 40), n_check=16, n_random=10, workers=2)
        res = sg.suggest(m, info, st, circular=True)
        self.assertEqual([r["n"] for r in res["by_n"]], [6, 4])                 # 40 of 12 is ignored
        for r in res["by_n"]:
            self.assertEqual(len(r["best"]["stops"]), r["n"])
            self.assertLessEqual(r["best"]["pred"]["error_pct"], r["even"]["pred"]["error_pct"] + 1e-9)
            errs = [c["pred"]["error_pct"] for c in r["candidates"]]
            self.assertEqual(errs, sorted(errs))
            self.assertEqual(len(r["random"]["gap"]), 10)
            self.assertIn("check_sd_pct", r["best"]["pred"])
            self.assertAlmostEqual(r["gain_pct"], 100 * (1 - r["best"]["pred"]["error_pct"] / r["even"]["pred"]["error_pct"]))
        same = sg.suggest(m, info, sg.SuggestSettings(keeps=(6,), same_total_time=True, n_check=0, n_random=0, workers=1),
                          circular=True)
        self.assertAlmostEqual(same["by_n"][0]["dwell"], 2.0)


@unittest.skipUnless(HAVE, "real SPECT data not available")
class RealModelTests(unittest.TestCase):
    def test_fast_model_follows_the_full_reconstruction(self):
        ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        system = ReconSystem(ps, ReconConfig(iterations=2, subsets=8, rows=(30, 50), attenuation=False))
        try:
            ref = ai.osem_weighted(system, ps.counts, np.ones(system.n_views, np.float32))
            tgt = ai.target_from_threshold(ref, 0.4)
            info = ai.compute_info(system, ps, ps.counts, ref, tgt)
            m = sg.build_local_model(system, ps, ps.counts, ref, tgt, margin_mm=25, patch_xy=1, patch_z=1, max_patches=80)
            n = info.n_stops
            self.assertEqual(m.n_stops, n)
            self.assertLessEqual(m.n_local, 80)                            # 1-voxel patches were asked for
            self.assertIn("patches enlarged", m.note)
            self.assertLess(m.nbytes, 1.5e9)
            self.assertGreater(m.n_local, 20)
            self.assertAlmostEqual(float(m.w_voi.sum()), float(tgt.sum()), places=3)
            sels = [ai.select_all(n), ai.select_even(n, n // 2), ai.select_arc(info, n // 2), ai.select_arc(info, 3 * n // 4)]
            res = ai.evaluate_selections(system, ps, ref, tgt, info, sels, noise_free=True, keep_volumes=False)
            for r in res["results"][1:]:
                p = m.predict(r["stops"])
                # coarse 3-voxel patches: agreement to a few % of the VOI total, and the same ordering
                self.assertAlmostEqual(p["bias_pct"], r["nf_voi_pct"], delta=max(4.0, 0.25 * abs(r["nf_voi_pct"])))
            even, half_arc = (m.predict(s.stops)["bias_pct"] for s in sels[1:3])
            self.assertLess(abs(even), abs(half_arc))
        finally:
            system.close()


if __name__ == "__main__":
    unittest.main()
