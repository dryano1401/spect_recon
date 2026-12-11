"""Batch protocol study.  Run:  python -m unittest discover -s tests -v"""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import pipeline as pl  # noqa: E402
import protocol_study as st  # noqa: E402
import study_report  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()
REF = SimpleNamespace(frame_duration_ms=8000.0, n_view=48, name="bed")


class TestProtocols(unittest.TestCase):
    def test_grid_leaves_out_the_reference_and_sorts_by_scan_time(self):
        ps = st.build_protocols(st.StudyConfig(dwell_s=(8, 4, 2), stops=(48, 24)), REF)
        self.assertEqual(len(ps), 5)                                    # 6 combinations minus the reference
        self.assertNotIn("48 stops x 8 s", [p.name for p in ps])
        times = [len(p.stops) * p.dwell_s for p in ps]
        self.assertEqual(times, sorted(times, reverse=True))
        p = next(q for q in ps if q.name == "24 stops x 2 s")
        self.assertEqual(len(p.stops), 24)
        self.assertAlmostEqual(p.dwell_frac, 0.25)
        self.assertEqual(st.n_draws(p, st.StudyConfig(realizations=7)), 7)
        full = next(q for q in ps if q.name == "24 stops x 8 s")
        self.assertEqual(st.n_draws(full, st.StudyConfig(realizations=7)), 1)        # nothing to draw at the full dwell

    def test_pairs_and_custom(self):
        ps = st.build_protocols(st.StudyConfig(dwell_s=(4,), stops=(), pairs=((4, 48), (8, 12)),
                                               custom=(("front", "1-7, 11-20"),)), REF)
        self.assertEqual(sorted(p.name for p in ps), ["12 stops x 8 s", "48 stops x 4 s", "front x 4 s"])
        self.assertEqual(next(p for p in ps if p.kind == "custom").stops.tolist(), list(range(7)) + list(range(10, 20)))

    def test_impossible_requests(self):
        for cfg in (st.StudyConfig(dwell_s=(16,), stops=(48,)), st.StudyConfig(dwell_s=(4,), stops=(96,)),
                    st.StudyConfig(dwell_s=(8,), stops=(48,))):          # last one: only the reference itself
            with self.assertRaises(ValueError):
                st.build_protocols(cfg, REF)

    def test_work_units(self):
        cfg = st.StudyConfig(dwell_s=(8, 4), stops=(48, 24), realizations=4)
        ps = st.build_protocols(cfg, REF)
        # reference 1 + 24x8 (one draw, half the stops) + 48x4 (4 draws) + 24x4 (4 draws, half)
        self.assertAlmostEqual(st.work_units(ps, cfg, 48), 1 + 0.5 + 4 + 2)


def _phantom():
    vol = np.zeros((40, 32, 32), np.float32)
    zz, yy, xx = np.indices(vol.shape)
    vol += 1.0 * (((yy - 16) ** 2 + (xx - 16) ** 2) < 12 ** 2)                       # body
    for (z, y, x), a in (((10, 16, 12), 100.0), ((28, 18, 20), 20.0)):               # two hot spots, 5:1
        vol += a * np.exp(-((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.5 ** 2))
    plan = SimpleNamespace(beds=[SimpleNamespace(offset=0.0, n=22, ps=SimpleNamespace(name="A")),
                                 SimpleNamespace(offset=18.0, n=22, ps=SimpleNamespace(name="B"))], voxel_mm=4.8)
    return vol, plan


class TestRegions(unittest.TestCase):
    def test_regions_of_a_two_hot_spot_phantom(self):
        vol, plan = _phantom()
        regs = st.define_regions(vol, 4.8, plan, st.StudyConfig(voi_min_ml=0.5))
        kinds = [r.kind for r in regs]
        self.assertEqual(kinds.count("whole"), 1)
        self.assertEqual(kinds.count("bed"), 2)
        vois = [r for r in regs if r.kind == "voi"]
        self.assertEqual(len(vois), 2)
        self.assertGreater(vois[0].info["peak_pct"], 90)                # strongest first
        self.assertTrue(10 < vois[1].info["peak_pct"] < 35)
        self.assertEqual((vois[0].info["slice"], vois[1].info["slice"]), (10, 28))
        self.assertEqual(len(np.intersect1d(vois[0].index, vois[1].index)), 0)
        bands = [r for r in regs if r.kind == "band"]
        self.assertEqual(sum(len(np.intersect1d(a.index, b.index)) for a in bands for b in bands if a is not b), 0)
        whole = regs[0]
        self.assertAlmostEqual(whole.info["ref_total"], float(vol.sum(dtype=np.float64)), delta=1e-3 * float(vol.sum()))

    def test_measure(self):
        vol, plan = _phantom()
        regs = st.define_regions(vol, 4.8, plan, st.StudyConfig(voi_min_ml=0.5))
        m = st.measure(1.1 * vol, vol, regs)
        np.testing.assert_allclose(m["totals"], 1.1 * np.array([r.info["ref_total"] for r in regs]), rtol=1e-5)
        self.assertAlmostEqual(m["pearson_r"], 1.0, places=6)
        self.assertGreater(m["nrmse_pct"], 0)
        self.assertAlmostEqual(st.measure(vol, vol, regs)["nrmse_pct"], 0.0, places=6)


@unittest.skipUnless(HAVE, "real projection data not available")
class TestStudyOnData(unittest.TestCase):
    def test_small_study_writes_tables_figures_and_report(self):
        ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False)
        study = st.StudyConfig(dwell_s=(8, 2), stops=(48, 24), pairs=((2, 48), (2, 24), (8, 24)), realizations=2,
                               voi_min_ml=0.5)
        ctx = pl.ReconContext(None)
        calls = []
        try:
            with tempfile.TemporaryDirectory() as d:
                res = st.run_study(ctx, [ps], cfg, study, d, progress=lambda a, b, m: calls.append(a / b))
                out = Path(d)
                names = {f.name for f in out.iterdir()}
                for f in ("REPORT.md", "protocols.csv", "regions.csv", "region_results.csv", "draws.csv", "results.json",
                          "images.npz", "fig1_protocol_grid.png", "fig1_protocol_grid.pdf", "fig5_images.png"):
                    self.assertIn(f, names)
                self.assertEqual(len(res["protocols"]), 3)
                by = {p["protocol"]: p for p in res["protocols"]}
                self.assertEqual(by["24 stops x 8 s"]["draws"], 1)
                self.assertFalse(by["24 stops x 8 s"]["noise_measured"])
                p = by["48 stops x 2 s"]
                self.assertEqual(p["draws"], 2)
                self.assertAlmostEqual(p["scan_time_pct_of_reference"], 25.0, delta=0.05)      # 2 s of 8.001 s
                self.assertAlmostEqual(p["counts_total"], res["reference"]["counts_total"] * p["dwell_fraction"], delta=1.0)
                self.assertLess(abs(p["whole_image_bias_pct"]), 30)
                with open(out / "region_results.csv", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 3 * len(res["regions"]))
                r = next(x for x in res["summary"] if x["protocol"] == "48 stops x 2 s" and x["kind"] == "whole")
                self.assertAlmostEqual(r["sd_corr_pct"], r["sd_pct"] / np.sqrt(1 - p["dwell_fraction"]), places=6)
                self.assertIn(ps.name, p["bed_voi"])
                report = (out / "REPORT.md").read_text(encoding="utf-8")
                self.assertIn("binomial thinning", report)
                self.assertNotIn(str(DATA), report)                       # no file paths in the outputs
                self.assertNotIn(str(DATA), (out / "results.json").read_text(encoding="utf-8"))
                json.loads((out / "results.json").read_text(encoding="utf-8"))
                # a second run takes everything from the cache and gives the same numbers
                n_before = len(calls)
                res2 = st.run_study(ctx, [ps], cfg, study, d, progress=lambda a, b, m: calls.append(a / b))
                self.assertLess(res2["elapsed_s"], 0.5 * res["elapsed_s"] + 5)
                self.assertEqual([q["whole_image_bias_pct"] for q in res2["protocols"]],
                                 [q["whole_image_bias_pct"] for q in res["protocols"]])
                self.assertGreater(len(calls), n_before)
                results, images = st.load_results(d)
                self.assertIn("Reference", images)
                self.assertTrue(study_report.best_protocol(results) is None or "protocol" in study_report.best_protocol(results))
        finally:
            ctx.close()
        self.assertAlmostEqual(calls[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
