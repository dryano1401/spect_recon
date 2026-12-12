"""Counts beyond the acquired dwell: simulated from the smoothed projections, and neighbouring stops combined.

Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import angle_info as ai  # noqa: E402
import pipeline as pl  # noqa: E402
import protocol_study as st  # noqa: E402
import simcounts as sim  # noqa: E402
import wholebody as wb  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()
ALL = ("measured", "combined", "simulated")


class TestProtocolSources(unittest.TestCase):
    def _names(self, **kw):
        s = st.StudyConfig(dwell_s=(16, 8, 4), stops=(48, 24, 16), **kw)
        return s, st.protocols_for(s, 8.001, 48)

    def test_measured_alone_cannot_exceed_the_acquired_dwell(self):
        with self.assertRaises(ValueError):
            self._names()
        with self.assertRaises(ValueError):
            self._names(sources=("measured", "guessed"))

    def test_every_source_gives_what_it_can_make(self):
        s, prot = self._names(sources=ALL)
        by = {p.name: p for p in prot}
        self.assertEqual(len(prot), 20)
        self.assertNotIn("48 stops x 16 s", by)                           # measured data stop at the acquired dwell
        self.assertNotIn("48 stops x 8 s", by)                            # the reference itself
        self.assertNotIn("48 stops x 16 s (combined)", by)                # nothing to combine onto all stops
        self.assertIn("48 stops x 8 s (simulated)", by)
        p = by["24 stops x 16 s (combined)"]                              # all counts of 48 stops on 24
        self.assertEqual((p.dwell_frac, p.data_frac, st.n_draws(p, s)), (2.0, 1.0, 1))
        p = by["16 stops x 16 s (combined)"]                              # 16 stops could hold 3 x: two thirds used
        self.assertAlmostEqual(p.data_frac, 2 / 3, places=3)
        self.assertEqual(st.n_draws(p, s), s.realizations)
        p = by["24 stops x 8 s (combined)"]
        self.assertAlmostEqual(p.data_frac, 0.5, places=3)
        p = by["48 stops x 16 s (simulated)"]
        self.assertAlmostEqual(p.dwell_frac, 16 / 8.001, places=6)       # simulated: the dwell asked for, exactly
        self.assertEqual((p.data_frac, st.n_draws(p, s)), (0.0, s.realizations))
        self.assertEqual(st.n_draws(by["48 stops x 8 s (simulated)"], s), s.realizations)   # always drawn anew
        self.assertEqual(st.n_draws(by["24 stops x 8 s"], s), 1)
        self.assertEqual(len({p.key for p in prot}), len(prot))
        self.assertFalse(by["24 stops x 4 s"].key.startswith("measured"))  # caches of measured protocols keep their names
        self.assertAlmostEqual(st.work_units(prot, s, 48), 2 + sum(st.n_draws(p, s) * len(p.stops) / 48 for p in prot))

    def test_without_the_overlap_check_only_above_the_acquired_dwell(self):
        _s, prot = self._names(sources=ALL, overlap_check=False)
        other = [p for p in prot if p.source != "measured"]
        self.assertTrue(other)
        self.assertTrue(all(p.dwell_frac > 1.0 for p in other))
        self.assertEqual(sum(p.source == "measured" for p in prot), 5)

    def test_combining_needs_stops_that_divide_the_scan(self):
        s = st.StudyConfig(dwell_s=(8,), stops=(36, 24), sources=("combined",), custom=(("arc", "1-24"),))
        prot = st.protocols_for(s, 8.0, 48)
        self.assertEqual([p.name for p in prot], ["24 stops x 8 s (combined)"])
        self.assertEqual(st.selection_of(prot[0], s)["source"], "combined")
        self.assertIn("smooth_mm", st.selection_of(prot[0], s))

    def test_the_smoothing_is_part_of_the_cache_name(self):
        a = st.protocols_for(st.StudyConfig(dwell_s=(16,), stops=(48,), sources=("simulated",)), 8.0, 48)[0]
        b = st.protocols_for(st.StudyConfig(dwell_s=(16,), stops=(48,), sources=("simulated",), sim_smooth_mm=12.0), 8.0, 48)[0]
        self.assertNotEqual(a.key, b.key)

    def test_ladder(self):
        self.assertEqual(sim.smoothing_ladder(20, 0), [0.0, 6.0, 9.0, 13.5, 20.0])
        self.assertEqual(sim.smoothing_ladder(15, None), [15.0])
        self.assertEqual(sim.smoothing_ladder(10, 12), [10.0])
        self.assertEqual(sim._kernel_neff(0.0), 1.0)
        self.assertAlmostEqual(sim._kernel_neff(3.0), 2 * np.sqrt(np.pi) * 3.0, delta=0.05)


class TestOutline(unittest.TestCase):
    """VOIs drawn on a short scan, paired with the VOIs of the reference."""

    @staticmethod
    def _region(shape, sl, peak):
        m = np.zeros(shape, bool)
        m[sl] = True
        idx = np.flatnonzero(m)
        return st.Region("VOI", "voi", idx, {"voxels": int(idx.size), "slice": peak[0], "row": peak[1], "col": peak[2]})

    def test_pairing_and_totals(self):
        shape = (12, 12, 12)
        ref = np.ones(shape, np.float32)
        fast = 2.0 * ref
        refs = [self._region(shape, np.s_[1:5, 1:5, 1:5], (2, 2, 2)),       # 64 voxels
                self._region(shape, np.s_[7:11, 7:11, 7:11], (8, 8, 8)),    # 64 voxels, nothing drawn on it
                self._region(shape, np.s_[1:3, 8:10, 8:10], (1, 8, 8))]     # 8 voxels
        for r in refs:
            r.info["ref_total"] = float(r.index.size)
        drawn = [self._region(shape, np.s_[1:5, 1:5, 3:7], (2, 2, 5)),      # half of reference VOI 1
                 self._region(shape, np.s_[1:3, 8:10, 8:10], (1, 8, 8)),    # exactly reference VOI 3
                 self._region(shape, np.s_[6:8, 1:3, 1:3], (6, 1, 1)),      # on no reference VOI
                 self._region(shape, np.s_[2:3, 2:3, 1:2], (2, 2, 1)),      # one voxel of VOI 1: the larger overlap wins
                 self._region(shape, np.s_[6:11, 0:6, 0:6], (8, 2, 2))]     # on no reference VOI either
        refs.append(self._region(shape, np.s_[5:6, 0:1, 3:4], (5, 0, 3)))   # 1 voxel, swallowed by the drawn VOI below
        refs[-1].info["ref_total"] = 1.0
        drawn[0] = self._region(shape, np.s_[1:6, 0:5, 3:7], (2, 2, 5))     # 32 voxels of VOI 1 and the 1-voxel VOI
        m = st.outline_measure(drawn, refs, fast, ref, 5.0)
        nan = np.nan
        np.testing.assert_array_equal(m["found"], [1, 0, 1, 0])           # the swallowed VOI is not found
        np.testing.assert_allclose(m["dice"], [2 * 32 / (100 + 64), nan, 1.0, nan])
        np.testing.assert_allclose(m["voxels"], [100, nan, 8, nan])
        np.testing.assert_allclose(m["fast_total"], [200, nan, 16, nan])
        np.testing.assert_allclose(m["ref_total"], [100, nan, 8, nan])
        np.testing.assert_allclose(m["peak_mm"], [15.0, nan, 0.0, nan])
        self.assertEqual((m["n"], m["extra"]), (5.0, 2.0))
        none = st.outline_measure([], refs, fast, ref, 5.0)
        np.testing.assert_array_equal(none["found"], [0, 0, 0, 0])
        self.assertEqual((none["n"], none["extra"]), (0.0, 0.0))

        d = [{f"augmented_{k}": v for k, v in m.items()}, {f"augmented_{k}": v for k, v in none.items()}]
        o = st.outline_stats(d, "augmented", refs, 2.0)
        s_ = o["summary"]
        self.assertAlmostEqual(s_["found_pct"], 100.0 * 2 / 8)
        self.assertEqual((s_["vois_always_found"], s_["vois_never_found"]), (0, 2))
        np.testing.assert_allclose(o["per_voi"]["workflow_bias_pct"], [212.5, nan, 100.0, nan])   # 200 against 64
        np.testing.assert_allclose(o["per_voi"]["outline_effect_pct"], [56.25, nan, 0.0, nan])    # 100 against 64
        np.testing.assert_allclose(o["per_voi"]["measure_effect_pct"], [100.0, nan, 100.0, nan])  # fast = 2 x reference
        np.testing.assert_allclose(o["per_voi"]["volume_ratio"], [100 / 64, nan, 1.0, nan])
        self.assertAlmostEqual(s_["workflow_bias_maxabs_pct"], 212.5)
        self.assertAlmostEqual(s_["drawn_per_scan"], 2.5)
        only = st.outline_stats(d, "augmented", refs, 2.0, [False, True, True, False])["summary"]
        self.assertAlmostEqual(only["found_pct"], 25.0)
        self.assertAlmostEqual(only["workflow_bias_maxabs_pct"], 100.0)
        self.assertEqual(only["vois_never_found"], 1)
        self.assertTrue(np.isnan(s_["workflow_sd_median_pct"]))                               # one found draw per VOI

    def test_work_and_cache_names(self):
        base = st.StudyConfig(dwell_s=(4,), stops=(48, 24))
        chk = st.StudyConfig(dwell_s=(4,), stops=(48, 24), outline_check=True)
        a, b = st.protocols_for(base, 8.0, 48), st.protocols_for(chk, 8.0, 48)
        self.assertEqual([p.key for p in a], [p.key for p in b])                 # the same reconstructions are reused
        self.assertAlmostEqual(st.work_units(b, chk, 48), 2 * (st.work_units(a, base, 48) - 1) + 2)
        sim_only = st.StudyConfig(dwell_s=(16,), stops=(48,), sources=("simulated",), outline_check=True)
        p = st.protocols_for(sim_only, 8.0, 48)
        self.assertFalse(any(st.wants_outline(x, sim_only) for x in p))          # only measured short scans


@unittest.skipUnless(HAVE, "real projection data not available")
class TestSimOnData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")

    def _window_totals(self, a):
        return np.array([float(a[self.ps.index[w].ravel()].sum(dtype=np.float64)) for w in range(self.ps.n_win)])

    def test_views_close_the_circle(self):
        r = sim.view_ring(self.ps)
        self.assertEqual(r.n, self.ps.n_det * self.ps.n_view)
        self.assertTrue(r.closed)
        self.assertAlmostEqual(np.degrees(r.step) * r.n, 360.0, places=3)

    def test_smoothed_mean(self):
        ps = self.ps
        raw = self._window_totals(ps.counts)
        m = sim.smoothed_mean(ps)
        self.assertEqual(m.shape, ps.counts.shape)
        self.assertGreaterEqual(float(m.min()), 0.0)
        np.testing.assert_allclose(self._window_totals(m), raw, rtol=1e-4)
        flat = sim.smoothed_mean(ps, 20.0, 0.5, None)
        np.testing.assert_allclose(self._window_totals(flat), raw, rtol=1e-4)
        pp = ps.index[0].ravel()
        self.assertGreater(float(m[pp].max()), 1.5 * float(flat[pp].max()))          # the hot spot keeps its height
        self.assertGreater(float(m[pp].max()), 0.85 * float(ps.counts[pp].max()))
        self.assertLess(float((m[pp] < 1e-3).mean()), 0.7 * float((ps.counts[pp] == 0).mean()))   # the background is filled in
        np.testing.assert_array_equal(sim.smoothed_mean(ps, 0.0, 0.0, None), ps.counts.astype(np.float32))

    def test_smoothed_mean_of_a_short_scan_uses_its_stops_only(self):
        ps = self.ps
        np.testing.assert_array_equal(sim.smoothed_mean(ps, stops=np.arange(ps.n_view)), sim.smoothed_mean(ps))
        stops = ai.select_even(ps.n_view, 24).stops
        thin = ai.thinned_scan(ps, 0.25, 7)
        m = sim.smoothed_mean(ps, counts=thin, stops=stops)
        kept = np.isin(np.tile(np.arange(ps.n_view), ps.n_det), stops)
        for w in range(ps.n_win):
            fr = ps.index[w].ravel()
            self.assertEqual(float(m[fr[~kept]].sum()), 0.0)
            self.assertAlmostEqual(float(m[fr[kept]].sum(dtype=np.float64)), float(thin[fr[kept]].sum()), delta=1.0)
        other = thin.copy()                                                # counts of the unused stops change nothing
        other[ps.index[0].ravel()[~kept]] += 50
        np.testing.assert_array_equal(sim.smoothed_mean(ps, counts=other, stops=stops), m)
        with self.assertRaises(ValueError):
            sim.smoothed_mean(ps, stops=[ps.n_view])

    def test_poisson_scan(self):
        m = sim.smoothed_mean(self.ps)
        tot = float(m.sum(dtype=np.float64))
        a = sim.poisson_scan(m, 4.0, ai.rng_for(1, "t"))
        b = sim.poisson_scan(m, 4.0, ai.rng_for(1, "t"))
        c = sim.poisson_scan(m, 4.0, ai.rng_for(2, "t"))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertAlmostEqual(float(a.sum()), 4.0 * tot, delta=5 * np.sqrt(4.0 * tot))
        self.assertAlmostEqual(float(sim.poisson_scan(m, 0.25, ai.rng_for(1, "t")).sum()), 0.25 * tot, delta=5 * np.sqrt(0.25 * tot))

    def test_combined_stops_use_every_count_once(self):
        ps = self.ps
        for k, weight in ((24, 2.0), (16, 3.0), (12, 4.0)):
            stops = ai.select_even(ps.n_view, k).stops
            kept, share = sim.combine_shares(ps, stops)
            np.testing.assert_allclose(share.sum(axis=0), 1.0)
            self.assertEqual(len(kept), k * ps.n_det)
            c = sim.combine_scan(ps, stops, 1.0, ai.rng_for(3, "c"))
            np.testing.assert_allclose(c["weight"][kept], weight)
            self.assertEqual(float(c["weight"].sum()), weight * len(kept))
            np.testing.assert_array_equal(self._window_totals(c["counts"]), self._window_totals(ps.counts))
            unused = np.setdiff1d(np.arange(ps.n_det * ps.n_view), kept)
            self.assertEqual(int(c["counts"][ps.index[0].ravel()[unused]].sum()), 0)
        # a view between two kept views is split, the one on a kept stop is taken whole
        stops = ai.select_even(ps.n_view, 24).stops
        kept, share = sim.combine_shares(ps, stops)
        self.assertEqual(sorted(set(np.round(share[share > 0], 6))), [0.5, 1.0])
        half = sim.combine_scan(ps, stops, 0.5, ai.rng_for(3, "c"))
        tot = float(ps.counts.sum())
        self.assertAlmostEqual(float(half["counts"].sum()), 0.5 * tot, delta=5 * np.sqrt(0.25 * tot))
        np.testing.assert_allclose(half["weight"][kept], 1.0)
        with self.assertRaises(ValueError):
            sim.combine_scan(ps, stops, 1.2)

    def test_correction_is_the_neighbours_minus_the_kept_view(self):
        ps = self.ps
        comb = sim.combine_scan(ps, ai.select_even(ps.n_view, 24).stops, 1.0, ai.rng_for(3, "c"))
        self.assertEqual(float(np.abs(sim.combine_correction(ps, np.ones(ps.counts.shape, np.float32), comb)).max()), 0.0)
        m = sim.smoothed_mean(ps)
        c = sim.combine_correction(ps, m, comb)
        frames = ps.index[0].ravel()
        i = comb["kept"][5]                                               # an inner kept view: neighbours i - 1 and i + 1
        nb = np.flatnonzero(comb["share"][5] == 0.5)
        self.assertEqual(len(nb), 2)
        np.testing.assert_allclose(c[frames[i]], 0.5 * (m[frames[nb[0]]] + m[frames[nb[1]]]) - m[frames[i]], atol=1e-4)
        self.assertLess(abs(float(c[frames].sum())), 0.02 * float(ps.counts[frames].sum()))   # it moves counts, adds few

    def test_reconstructions_of_the_new_sources(self):
        ps = self.ps
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False, rows=(40, 80))
        ctx = pl.ReconContext(None)
        allst, s24 = np.arange(ps.n_view), ai.select_even(ps.n_view, 24).stops
        sels = [{"name": "ref", "stops": allst},
                {"name": "raw mean", "stops": allst, "source": "simulated", "noise_free": True, "smooth_mm": 0.0,
                 "smooth_stops": 0.0, "smooth_min_mm": None},
                {"name": "sim x4", "stops": allst, "dwell": 4.0, "source": "simulated"},
                {"name": "comb", "stops": s24, "dwell": 2.0, "source": "combined"},
                {"name": "comb half", "stops": s24, "dwell": 1.0, "source": "combined"},
                {"name": "too long", "stops": s24, "dwell": 1.0, "source": "combined"}]
        try:
            res = wb.reconstruct_wholebody(ctx, [ps], cfg, sels[:5], ps)
            v = {i["name"]: i["vol"] for i in res["items"]}
            np.testing.assert_allclose(v["raw mean"], v["ref"], rtol=1e-5, atol=1e-6)     # unsmoothed mean = the data
            for name in ("sim x4", "comb", "comb half"):                              # all on the full-dwell scale
                self.assertAlmostEqual(float(v[name].sum()) / float(v["ref"].sum()), 1.0, delta=0.08, msg=name)
            with self.assertRaises(ValueError):
                wb.reconstruct_wholebody(ctx, [ps], cfg, [{**sels[5], "dwell": 2.5}], ps)
            with self.assertRaises(ValueError):
                wb.reconstruct_wholebody(ctx, [ps], cfg, [{"name": "x", "stops": allst, "source": "other"}], ps)
        finally:
            ctx.close()

    def test_study_with_all_sources(self):
        ps = self.ps
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False)
        study = st.StudyConfig(dwell_s=(16, 4), stops=(24,), sources=ALL, realizations=2, voi_min_ml=0.5)
        ctx = pl.ReconContext(None)
        try:
            with tempfile.TemporaryDirectory() as d:
                res = st.run_study(ctx, [ps], cfg, study, d)
                out = Path(d)
                by = {p["protocol"]: p for p in res["protocols"]}
                self.assertEqual(set(by), {"24 stops x 16 s (combined)", "24 stops x 16 s (simulated)", "24 stops x 4 s",
                                           "24 stops x 4 s (combined)", "24 stops x 4 s (simulated)"})
                self.assertEqual(res["settings"]["sources"], list(ALL))
                self.assertEqual(by["24 stops x 16 s (combined)"]["draws"], 1)
                self.assertEqual(by["24 stops x 16 s (simulated)"]["compared_with"], "simulated reference")
                self.assertEqual(by["24 stops x 4 s"]["compared_with"], "reference")
                full = res["reference"]["counts_total"]
                self.assertAlmostEqual(by["24 stops x 16 s (combined)"]["counts_total"], full, delta=1.0)
                self.assertAlmostEqual(by["24 stops x 4 s (combined)"]["counts_total"], 0.25 * full, delta=0.001 * full)
                self.assertAlmostEqual(by["24 stops x 16 s (simulated)"]["counts_total"], full, delta=0.03 * full)
                self.assertAlmostEqual(by["24 stops x 16 s (simulated)"]["scan_time_pct_of_reference"], 100.0, delta=0.1)
                rows = {(r["protocol"], r["kind"]): r for r in res["summary"] if r["kind"] == "whole"}
                r = rows[("24 stops x 4 s (simulated)", "whole")]
                self.assertAlmostEqual(r["sd_corr_pct"], r["sd_pct"], places=9)           # independent draws
                r = rows[("24 stops x 4 s (combined)", "whole")]
                self.assertAlmostEqual(r["sd_corr_pct"], r["sd_pct"] / np.sqrt(1 - 0.25), delta=1e-3 * max(r["sd_pct"], 1e-9))
                self.assertEqual({c["protocol"] for c in res["checks"]},
                                 {"24 stops x 4 s (combined)", "24 stops x 4 s (simulated)"})
                self.assertTrue(all(c["measured_protocol"] == "24 stops x 4 s" for c in res["checks"]))
                self.assertLess(abs(res["simulated_reference"]["whole_diff_pct"]), 10.0)
                names = {f.name for f in out.iterdir()}
                for f in ("checks.csv", "fig1_protocol_grid.png", "fig1_protocol_grid_combined.png",
                          "fig1_protocol_grid_simulated.png", "fig2_bias_by_intensity_band_simulated.png",
                          "fig4_worst_voi_against_counts.png", "fig6_check_of_data_sources.png", "REPORT.md"):
                    self.assertIn(f, names)
                report = (out / "REPORT.md").read_text(encoding="utf-8")
                for text in ("combining neighbouring stops", "independent Poisson draw", "Table 6", "Table 7", "Seventhly",
                             "Eighthly"):
                    self.assertIn(text, report)
                self.assertNotIn(str(DATA), report)
        finally:
            ctx.close()


@unittest.skipUnless(HAVE, "real projection data not available")
class TestOutlineOnData(unittest.TestCase):
    def test_outline_check_extends_a_finished_study(self):
        ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False)
        kw = dict(dwell_s=(4,), stops=(24,), realizations=2, voi_min_ml=0.5)
        ctx = pl.ReconContext(None)
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                plain = st.run_study(ctx, [ps], cfg, st.StudyConfig(**kw), d)
                self.assertIsNone(plain["outline"])
                self.assertFalse((out / "outline_protocols.csv").exists())
                res = st.run_study(ctx, [ps], cfg, st.StudyConfig(outline_check=True, **kw), d)
                a, b = plain["protocols"][0], res["protocols"][0]                # the same draws as before
                self.assertEqual(a["voi_bias_maxabs_pct"], b["voi_bias_maxabs_pct"])
                o = res["outline"]
                rows = {(r["protocol"], r["outline_on"]): r for r in o["protocols"]}
                self.assertEqual(set(rows), {("Reference", "augmented"), ("24 stops x 4 s", "augmented"),
                                             ("24 stops x 4 s", "own"), ("24 stops x 4 s", "reference")})
                self.assertGreater(o["vois"], 0)
                hot = rows[("24 stops x 4 s", "augmented")]
                self.assertEqual(hot["draws"], 2)
                self.assertGreater(hot["found_pct"], 0.0)
                self.assertLessEqual(hot["found_pct"], 100.0)
                self.assertGreater(hot["dice_mean"], 0.0)
                self.assertGreater(rows[("Reference", "augmented")]["found_pct"], 0.0)
                fixed = rows[("24 stops x 4 s", "reference")]
                self.assertAlmostEqual(fixed["workflow_bias_maxabs_pct"], b["voi_bias_maxabs_pct"])
                v1 = [r for r in o["per_voi"] if r["region"] == "VOI 1" and r["protocol"] == "24 stops x 4 s"
                      and r["outline_on"] == "augmented"][0]
                self.assertEqual(v1["found_pct"], 100.0)                         # the source itself is always found
                self.assertLess(abs(v1["workflow_bias_pct"]), 40.0)
                self.assertIsNotNone(res["simulated_reference"])                # the augmented image of the full scan
                names = {f.name for f in out.iterdir()}
                for f in ("outline_protocols.csv", "outline_vois.csv", "fig7_outline_check.png",
                          "fig8_augmented_images.png"):
                    self.assertIn(f, names)
                report = (out / "REPORT.md").read_text(encoding="utf-8")
                for text in ("Table 8", "Outline check", "augmented image of the full scan", "No values were taken"):
                    self.assertIn(text, report)
                self.assertNotIn("Simulated reference against", report)
        finally:
            ctx.close()


@unittest.skipUnless(HAVE, "real projection data not available")
class TestStudyVolumes(unittest.TestCase):
    def test_volumes_of_a_simulated_long_scan_are_saved_also_after_the_run(self):
        import pydicom
        ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False)
        kw = dict(dwell_s=(30,), stops=(48,), sources=("simulated",), realizations=1, voi_min_ml=0.5)
        ctx = pl.ReconContext(None)
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                res = st.run_study(ctx, [ps], cfg, st.StudyConfig(**kw), d)             # nothing asked for
                self.assertEqual((res["volumes"]["numpy"], res["volumes"]["dicom"]), (0, 0))
                self.assertFalse((out / "volumes").exists())
                self.assertIn("No patient-identifying information is contained in this folder's files.",
                              (out / "REPORT.md").read_text(encoding="utf-8"))
                # asked for afterwards: the cached draw is reconstructed once more and written
                res2 = st.run_study(ctx, [ps], cfg, st.StudyConfig(save_volumes=True, save_dicom=True, **kw), d)
                self.assertEqual(res2["protocols"][0]["voi_bias_maxabs_pct"], res["protocols"][0]["voi_bias_maxabs_pct"])
                names = sorted(f.name for f in (out / "volumes").iterdir())
                self.assertEqual(names, ["48_stops_x_30_s__simulated.npy", "reference.npy", "simulated_reference.npy"])
                vol = np.load(out / "volumes" / "48_stops_x_30_s__simulated.npy")
                ref = np.load(out / "volumes" / "reference.npy")
                self.assertEqual(vol.shape, ref.shape)
                self.assertEqual(vol.dtype, np.float32)
                self.assertAlmostEqual(float(vol.sum()) / float(ref.sum()), 1.0, delta=0.1)   # on the acquired-dwell scale
                self.assertEqual((res2["volumes"]["numpy"], res2["volumes"]["dicom"]), (3, 3))
                dcm = sorted((out / "volumes_dicom").glob("*.dcm"))
                self.assertEqual(len(dcm), 3)
                self.assertTrue((out / "volumes_dicom" / "volumes_index.csv").exists())
                ds = pydicom.dcmread(dcm[-1])
                self.assertEqual(int(ds.NumberOfFrames), vol.shape[0])
                self.assertIn("Simulated acquisition", str(ds.ImageComments))
                self.assertIn("30.00 s per stop", str(ds.ImageComments))
                back = ds.pixel_array.astype(np.float64) * float(getattr(ds, "RescaleSlope", 1.0))
                self.assertEqual(back.shape, vol.shape)
                report = (out / "REPORT.md").read_text(encoding="utf-8")
                self.assertIn("`volumes/`", report)
                self.assertIn("carry the header of the scan", report)
                # a third run finds everything and reconstructs nothing
                t = []
                st.run_study(ctx, [ps], cfg, st.StudyConfig(save_volumes=True, save_dicom=True, **kw), d, log=t.append)
                self.assertFalse([m for m in t if "building the projector" in m])
        finally:
            ctx.close()


if __name__ == "__main__":
    unittest.main()
