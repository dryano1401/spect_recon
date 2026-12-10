"""Tests for the projection-angle information module.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import angle_info as ai  # noqa: E402
from recon import ReconConfig, ReconSystem  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


class SamplerAndDesignTests(unittest.TestCase):
    def test_disjoint_draws_are_independent_poisson(self):
        rng = np.random.default_rng(3)
        lam = 40.0
        n_rep = 4000
        x1, x2 = np.empty(n_rep), np.empty(n_rep)
        for i in range(n_rep):
            counts = rng.poisson(lam, size=(2, 1, 1))
            s = ai.DisjointSampler(counts)
            a = s.draw(np.array([0.3, 0.5]), rng)
            b = s.draw(np.array([0.5, 0.5]), rng)
            self.assertTrue(np.all(a + b <= counts))
            x1[i], x2[i] = a[0, 0, 0], b[0, 0, 0]
        # Poisson(0.3 lam) and Poisson(0.5 lam), uncorrelated
        self.assertAlmostEqual(x1.mean(), 12.0, delta=0.4)
        self.assertAlmostEqual(x1.var(), 12.0, delta=1.2)
        self.assertAlmostEqual(x2.mean(), 20.0, delta=0.5)
        self.assertAlmostEqual(x2.var(), 20.0, delta=2.0)
        self.assertLess(abs(np.corrcoef(x1, x2)[0, 1]), 0.05)

    def test_draw_beyond_remaining_share_fails(self):
        s = ai.DisjointSampler(np.full((1, 2, 2), 10))
        s.draw(np.array([0.6]), np.random.default_rng(0))
        with self.assertRaises(ValueError):
            s.draw(np.array([0.6]), np.random.default_rng(0))

    def test_fit_box(self):
        w = np.array([1, 2, 3, 10, 0.1])
        p = ai.fit_box(w, 0.3, 0.1, 0.5)
        self.assertAlmostEqual(p.mean(), 0.3, places=6)
        self.assertTrue(p.min() >= 0.1 - 1e-12 and p.max() <= 0.5 + 1e-12)

    def _fake_info(self, n=24, k=3):
        rng = np.random.default_rng(1)
        Fs = np.empty((n, k, k))
        for s in range(n):
            a = rng.normal(size=(k, k + 2)) * (1 + np.cos(2 * np.pi * s / n)) + 0.3
            Fs[s] = a @ a.T
        info = ai.ViewInfo.__new__(ai.ViewInfo)
        info.fisher_stop = Fs
        info.c = np.array([1.0, 0.0, 0.0])
        return info

    def test_crb_design_beats_uniform_and_respects_bounds(self):
        info = self._fake_info()
        u = info.crb_pct(np.full(24, 0.25))
        d = ai.design_crb(info, 0.25, 0.1, 0.5)
        self.assertAlmostEqual(d.p.mean(), 0.25, places=6)
        self.assertTrue(d.p.min() >= 0.1 - 1e-9 and d.p.max() <= 0.5 + 1e-9)
        self.assertLess(info.crb_pct(d.p), u)
        # bound scales as 1/sqrt(time)
        self.assertAlmostEqual(info.crb_pct(np.full(24, 1.0)) * 2, u, places=6)

    def test_sparse_designs(self):
        info = self._fake_info()
        e = ai.design_sparse_even(24, 12, 0.25, 0.5)
        self.assertEqual(int((e.p > 0).sum()), 12)
        self.assertAlmostEqual(e.p.mean(), 0.25)
        g = ai.design_sparse_greedy(info, 12, 0.25, 0.5)
        self.assertEqual(int((g.p > 0).sum()), 12)
        self.assertLessEqual(info.crb_pct(g.p), info.crb_pct(e.p) + 1e-9)
        with self.assertRaises(ValueError):
            ai.design_sparse_even(24, 6, 0.25, 0.5)        # needs 1.0 of the acquired dwell per stop


class SelectionTests(unittest.TestCase):
    _fake_info = SamplerAndDesignTests._fake_info

    def test_parse_and_format_stops(self):
        idx = ai.parse_stops("1-7, 11-20; 31-48", 48)
        self.assertEqual(len(idx), 35)
        self.assertEqual((idx[0], idx[-1]), (0, 47))
        self.assertEqual(ai.format_stops(idx), "1-7, 11-20, 31-48")
        self.assertEqual(ai.format_stops(ai.parse_stops("1-48:2", 48)), "1-47:2")
        self.assertEqual(ai.format_stops([4]), "5")
        for bad in ("0-3", "40-50", "x", "9-3", ""):
            with self.assertRaises(ValueError):
                ai.parse_stops(bad, 48)

    def test_largest_gap(self):
        self.assertEqual(ai.largest_gap(np.arange(48), 48), 0)
        self.assertEqual(ai.largest_gap(np.arange(0, 48, 2), 48), 1)
        self.assertEqual(ai.largest_gap([0, 1, 2, 40], 48, circular=True), 37)
        self.assertEqual(ai.largest_gap([10, 11], 48, circular=True), 46)      # wraps: 12..47 and 0..9
        self.assertEqual(ai.largest_gap([10, 11], 48, circular=False), 36)

    def test_circular_detection(self):
        two_heads = np.stack([np.arange(48) * 3.75, 180 + np.arange(48) * 3.75], axis=1)     # 180 deg per head
        self.assertTrue(ai.stops_circular(two_heads))
        self.assertAlmostEqual(ai.angle_step_deg(two_heads), 3.75)
        cardiac = np.stack([np.arange(32) * 2.8125, 90 + np.arange(32) * 2.8125], axis=1)      # 90 deg per head
        self.assertFalse(ai.stops_circular(cardiac))

    def test_rules(self):
        info = self._fake_info(n=24)
        self.assertEqual(list(ai.select_even(24, 12).stops), list(range(0, 24, 2)))
        top = ai.select_top_info(info, 8)
        self.assertEqual(set(top.stops), set(np.argsort(-info.target_info_stop())[:8]))
        b = ai.select_bound(info, 12)
        g = ai.select_bound_gap(info, 12, extra=1)
        self.assertEqual((len(b.stops), len(g.stops)), (12, 12))
        self.assertLessEqual(ai.largest_gap(g.stops, 24), 2)
        w = lambda sel: np.isin(np.arange(24), sel.stops).astype(float)                  # noqa: E731
        self.assertLessEqual(info.crb_pct(w(b)), info.crb_pct(w(ai.select_even(24, 12))) + 1e-9)
        arc = ai.select_arc(info, 6)
        self.assertEqual(ai.largest_gap(arc.stops, 24), 18)
        self.assertEqual(list(ai.select_blocks(10, 3, 2).stops), [0, 1, 2, 5, 6, 7])
        lo = ai.select_leave_out(10, 4)
        self.assertEqual([len(s.stops) for s in lo], [6, 6, 8])
        self.assertEqual(lo[1].name, "without 5-8")

    def test_build_selections_dedup_and_cache(self):
        info = self._fake_info(n=24)
        info.angle_deg = np.stack([np.arange(24) * 7.5, 180 + np.arange(24) * 7.5], axis=1)
        spec = ai.SelectionSpec(keeps=(12, 30), n_random=2, blocks=(1, 1), leave_out=8,
                                custom=(("mine", ai.parse_stops("1-24:2", 24)), ("", np.array([0, 1, 2]))))
        cache = {}
        sels = ai.build_selections(info, spec, cache=cache)
        self.assertEqual(sels[0].kind, "all")
        self.assertEqual(len({s.key for s in sels}), len(sels))                 # identical stop sets listed once
        self.assertEqual(sum(s.kind == "random" for s in sels), 2)
        self.assertEqual(sum(s.kind == "leave_out" for s in sels), 3)
        self.assertFalse(any(len(s.stops) == 30 for s in sels))                 # 30 of 24 is ignored
        even = next(s for s in sels if s.kind == "even")
        self.assertIn("keep 1 / skip 1", even.note)                             # duplicates are noted, not repeated
        self.assertIn("mine", even.note)
        again = ai.build_selections(info, spec, cache=cache)
        self.assertEqual([s.key for s in again], [s.key for s in sels])
        self.assertEqual(ai.build_selections(info, spec)[3].key, sels[3].key)   # same result without the cache

    def test_image_metrics(self):
        ref = np.zeros((4, 8, 8), np.float32)
        ref[1:3, 3:5, 3:5] = 10.0
        voi = ref > 4
        m = ai.image_metrics(ref * 0.9, ref, voi, 0.4)
        for k in ("voi_pct", "peak_pct", "rethresh_pct"):
            self.assertAlmostEqual(m[k], -10.0, places=4)
        self.assertAlmostEqual(m["voi_nrmse_pct"], 10.0, places=4)
        self.assertAlmostEqual(m["image_rms_pct"], 10.0, places=4)


@unittest.skipUnless(HAVE, "real SPECT data not available")
class WeightedReconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        cls.sys = ReconSystem(cls.ps, ReconConfig(iterations=2, subsets=8, rows=(30, 50), attenuation=False))

    @classmethod
    def tearDownClass(cls):
        cls.sys.close()

    def test_uniform_weights_match_standard_osem(self):
        a = ai.osem_weighted(self.sys, self.ps.counts, np.ones(self.sys.n_views, np.float32))
        b = self.sys.reconstruct(self.ps.counts)
        self.assertLess(float(np.abs(a - b).max() / b.max()), 1e-4)

    def test_weights_undo_dwell_scaling(self):
        """Noise-free data acquired with dwell fraction p at every view reconstructs to the full-dwell image."""
        ref = ai.osem_weighted(self.sys, self.ps.counts, np.ones(self.sys.n_views, np.float32))
        half = (self.ps.counts * 0.5).astype(np.float32)
        b = ai.osem_weighted(self.sys, half, np.full(self.sys.n_views, 0.5, np.float32))
        self.assertLess(float(np.abs(b - ref).max() / ref.max()), 1e-3)

    def test_information_and_stops(self):
        ref = ai.osem_weighted(self.sys, self.ps.counts, np.ones(self.sys.n_views, np.float32))
        tgt = ai.target_from_threshold(ref, 0.4)
        info = ai.compute_info(self.sys, self.ps, self.ps.counts, ref, tgt)
        self.assertEqual(info.n_stops, self.ps.n_view)
        self.assertEqual(info.counts_pp.shape, (self.ps.n_view, self.ps.n_det))
        F = info.fisher_stop.sum(axis=0)
        self.assertTrue(np.allclose(F, F.T, rtol=1e-5))
        self.assertGreater(np.linalg.eigvalsh(F).min(), 0)
        self.assertAlmostEqual(info.c.sum(), 1.0)
        # both heads of one stop share the same view index in the frame layout
        frames = self.ps.index[0, :, 5]
        self.assertTrue(np.all(self.ps.view_vec0[frames] == 5))

    def test_selection_evaluation(self):
        ref = ai.osem_weighted(self.sys, self.ps.counts, np.ones(self.sys.n_views, np.float32))
        tgt = ai.target_from_threshold(ref, 0.4)
        info = ai.compute_info(self.sys, self.ps, self.ps.counts, ref, tgt)
        n = info.n_stops
        self.assertTrue(ai.stops_circular(info.angle_deg))
        everything = ai.Selection("all again", np.arange(n), "custom")
        sels = [ai.select_all(n), everything, ai.select_even(n, n // 2), ai.select_arc(info, n // 4)]
        res = ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels, noise_free=True, n_pairs=1)
        r = {x["name"]: x for x in res["results"]}
        self.assertEqual([x["name"] for x in res["results"]], [s.name for s in sels])
        # using every stop reproduces the reference, for the measured and the noise-free data
        self.assertLess(abs(r["all again"]["voi_pct"]), 0.01)
        self.assertLess(abs(r["all again"]["nf_voi_pct"]), 0.01)
        self.assertLess(r["all again"]["image_rms_pct"], 0.01)
        self.assertAlmostEqual(r["all again"]["half_paired_pct"], 0.0, places=3)
        # a quarter arc distorts the image far more than half the stops evenly spaced
        even, arc = r[sels[2].name], r[sels[3].name]
        self.assertLess(even["nf_voi_nrmse_pct"], arc["nf_voi_nrmse_pct"])
        self.assertLess(even["image_rms_pct"], arc["image_rms_pct"])
        self.assertEqual(even["vol"].shape, ref.shape)
        self.assertEqual(len(res["rows"]), 2 * len(sels))
        self.assertIn("half_sd_pct", res["all_half"])

    def test_thinned_scan(self):
        full = self.ps.counts
        self.assertIs(ai.thinned_scan(self.ps, 1.0, 1), full)                    # acquired dwell: the data as they are
        a, b, c = ai.thinned_scan(self.ps, 0.5, 1), ai.thinned_scan(self.ps, 0.5, 1), ai.thinned_scan(self.ps, 0.5, 2)
        np.testing.assert_array_equal(a, b)                                      # same seed, same shorter scan
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue((a <= full).all())
        tot = float(full.sum())
        self.assertLess(abs(float(a.sum()) / tot - 0.5), 4 * 0.5 / np.sqrt(tot))   # binomial share of the counts
        self.assertLess(abs(float(ai.thinned_scan(self.ps, 0.25, 1).sum()) / tot - 0.25), 4 * 0.5 / np.sqrt(tot))

    def test_selection_evaluation_at_a_shorter_dwell(self):
        ref = ai.osem_weighted(self.sys, self.ps.counts, np.ones(self.sys.n_views, np.float32))
        tgt = ai.target_from_threshold(ref, 0.4)
        info = ai.compute_info(self.sys, self.ps, self.ps.counts, ref, tgt)
        n = info.n_stops
        every = ai.Selection("all, shorter", np.arange(n), "even")
        even = ai.select_even(n, n // 2)
        sels = [ai.select_all(n), every, even]
        kw = dict(noise_free=True, n_pairs=1, seed=7)
        full = ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels, **kw)
        r1 = {x["name"]: x for x in full["results"]}
        half = ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels, dwell=0.5, **kw)
        r5 = {x["name"]: x for x in half["results"]}
        again = ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels, dwell=0.5, nf_have={every.key, even.key}, **kw)
        ra = {x["name"]: x for x in again["results"]}
        quarter = ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels[:2], dwell=0.25, noise_free=False,
                                         n_pairs=1, seed=7)
        self.assertLess(abs(r1["all, shorter"]["voi_pct"]), 0.01)                 # acquired dwell: the reference again
        # half the counts: a different (noisy) image, still on the scale of the full scan
        self.assertGreater(r5["all, shorter"]["image_rms_pct"], 1.0)
        self.assertLess(abs(r5["all, shorter"]["voi_pct"]), 15.0)
        self.assertEqual(r5["all, shorter"]["voi_pct"], ra["all, shorter"]["voi_pct"])   # same seed, same draw
        # the noise-free check does not depend on the dwell, and is skipped when already known
        self.assertAlmostEqual(r5[even.name]["nf_voi_pct"], r1[even.name]["nf_voi_pct"], places=5)
        self.assertNotIn("nf_voi_pct", ra[even.name])
        # pairs are drawn at the chosen dwell, but never above half the acquired one
        self.assertEqual((full["all_half"]["pair_dwell"], half["all_half"]["pair_dwell"],
                          quarter["all_half"]["pair_dwell"]), (0.5, 0.5, 0.25))
        self.assertEqual(r5["all, shorter"]["half_paired_pct"], 0.0)              # every stop: it is the pairs' baseline
        self.assertEqual(r5["all, shorter"]["half_sd_pct"], half["all_half"]["half_sd_pct"])
        self.assertEqual(len(half["rows"]), 2 * len(sels))
        self.assertEqual(half["dwell"], 0.5)
        with self.assertRaises(ValueError):
            ai.evaluate_selections(self.sys, self.ps, ref, tgt, info, sels, dwell=0.0)


if __name__ == "__main__":
    unittest.main()
