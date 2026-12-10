"""Joining the beds of a multi-bed acquisition into one volume."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import pipeline as pl  # noqa: E402
import wholebody as wb  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
BEDS = ("IMG-0002-00001.dcm", "IMG-0003-00001.dcm", "IMG-0004-00001.dcm")
HAVE = all((DATA / f).exists() for f in BEDS)


def fake_plan(offsets, n=10, scales=None):
    beds = [wb.BedPlan(SimpleNamespace(name=f"bed{i + 1}"), (0, n), float(o), (scales or [1.0] * len(offsets))[i])
            for i, o in enumerate(offsets)]
    return wb.WholeBodyPlan(beds, int(round(max(b.offset + b.n for b in beds))), 4.0)


class JoinTests(unittest.TestCase):
    def test_edge_weights(self):
        np.testing.assert_array_equal(wb.edge_weights(6), [1, 2, 3, 3, 2, 1])
        np.testing.assert_array_equal(wb.edge_weights(5), [1, 2, 3, 2, 1])

    def test_overlap_is_cross_faded(self):
        plan = fake_plan([0, 6])                                  # 10-slice beds, 4 shared slices (6..9)
        self.assertEqual((plan.n_slices, plan.overlaps()), (16, [4]))
        a, b = np.full((10, 2, 2), 1.0, np.float32), np.full((10, 2, 2), 3.0, np.float32)
        out = wb.join_beds(plan, [a, b])
        np.testing.assert_allclose(out[:6, 0, 0], 1.0)
        np.testing.assert_allclose(out[10:, 0, 0], 3.0)
        # weights: first bed 4, 3, 2, 1 against the second bed's 1, 2, 3, 4
        np.testing.assert_allclose(out[6:10, 0, 0], [(4 * 1 + 1 * 3) / 5, (3 * 1 + 2 * 3) / 5, (2 * 1 + 3 * 3) / 5,
                                                     (1 * 1 + 4 * 3) / 5], rtol=1e-6)

    def test_equal_beds_join_without_a_step(self):
        plan = fake_plan([0, 6, 12])
        v = [np.full((10, 3, 3), 2.5, np.float32)] * 3
        np.testing.assert_allclose(wb.join_beds(plan, v), 2.5, rtol=1e-6)

    def test_gap_stays_empty_and_dwell_scale_applies(self):
        plan = fake_plan([0, 12], scales=[1.0, 2.0])              # 2 empty slices between the beds
        out = wb.join_beds(plan, [np.ones((10, 2, 2), np.float32), np.ones((10, 2, 2), np.float32)])
        self.assertEqual(plan.overlaps(), [-2])
        np.testing.assert_allclose(out[10:12], 0.0)
        np.testing.assert_allclose(out[12:], 2.0)

    def test_fractional_table_step_is_resampled(self):
        plan = fake_plan([0, 6.5])
        ramp = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), np.float32)
        out = wb.join_beds(plan, [np.zeros((10, 2, 2), np.float32), ramp])
        # the second bed's slice t sits at 6.5 + t, so joined slice 12 (well past the overlap) reads its value at 5.5
        self.assertAlmostEqual(float(out[12, 0, 0]), 5.5, places=5)

    def test_wrong_volume_size_is_refused(self):
        with self.assertRaises(ValueError):
            wb.join_beds(fake_plan([0, 6]), [np.ones((10, 2, 2)), np.ones((9, 2, 2))])


@unittest.skipUnless(HAVE, "real SPECT data not available")
class RealBedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = [ProjectionSet(DATA / f) for f in BEDS]

    def test_detector_rows_follow_the_field_of_view(self):
        for ps in self.sets:
            r0, r1 = wb.detector_rows(ps)
            self.assertEqual((r0, r1), (24, 104))
            rows = ps.counts[ps.win_vec0 == 0].sum(axis=(0, 2))
            self.assertTrue((rows[r0:r1] > 0).all())
            self.assertEqual(int(rows[:r0 - 1].sum() + rows[r1 + 1:].sum()), 0)    # only half-covered rows are dropped

    def test_layout(self):
        plan = wb.plan_wholebody([self.sets[1], self.sets[2], self.sets[0]])        # any order in
        self.assertEqual([b.ps.name[-4:] for b in plan.beds], ["BED1", "BED2", "BED3"])   # head-most first out
        self.assertEqual((plan.n_slices, plan.overlaps(), plan.rows), (232, [4, 4], (24, 256)))
        for b, o in zip(plan.beds, (0, 76, 152)):
            self.assertAlmostEqual(b.offset, o, delta=0.02)
            self.assertEqual(b.scale, 1.0)
        limited = wb.plan_wholebody(self.sets, lambda ps: (30, 90) if ps is self.sets[2] else (0, 128))
        self.assertEqual(limited.beds[2].rows, (30, 90))
        self.assertTrue(any("limited to rows 30-90" in n for n in limited.notes))
        gone = wb.plan_wholebody(self.sets, lambda ps: (0, 0) if ps is self.sets[1] else (0, 128))
        self.assertEqual(len(gone.beds), 2)
        self.assertTrue(any("gap of" in n for n in gone.notes))

    def test_stops_are_matched_by_gantry_angle(self):
        b1, b2, b3 = self.sets
        np.testing.assert_array_equal(wb.match_stops(b1, b3, [0, 5, 47]), [0, 5, 47])    # same direction
        np.testing.assert_array_equal(wb.match_stops(b1, b2, [0, 5, 47]), [47, 42, 0])   # bed 2 rotates the other way
        np.testing.assert_array_equal(wb.match_stops(b2, b1, [47, 42, 0]), [0, 5, 47])
        a1, a2 = wb.stop_angles(b1), wb.stop_angles(b2)
        d = np.abs(np.sort(a1[5]) - np.sort(a2[42]))
        self.assertLess(float(np.degrees(np.minimum(d, 2 * np.pi - d)).max()), 0.5)

    def test_reconstruct_and_join(self):
        ctx = pl.ReconContext(None)
        cfg = ReconConfig(iterations=1, subsets=4, attenuation=False, psf=False, rows=(30, 50))
        sels = [{"name": "12 evenly spaced", "kind": "even", "stops": np.arange(0, 48, 4)}]
        seen = []
        try:
            res = wb.reconstruct_wholebody(ctx, self.sets, cfg, sels, self.sets[0],
                                           progress=lambda d, t, m: seen.append((d, t, m)))
        finally:
            ctx.close()
        plan, item = res["plan"], res["items"][0]
        self.assertEqual(item["vol"].shape, (232, 128, 128))
        self.assertTrue(np.isfinite(item["vol"]).all())
        np.testing.assert_array_equal(item["bed_stops"]["Lu-177 Dosimetry-BED2"], np.arange(3, 48, 4))
        np.testing.assert_array_equal(item["bed_stops"]["Lu-177 Dosimetry-BED3"], np.arange(0, 48, 4))
        beds = res["bed_volumes"]["12 evenly spaced"]
        self.assertEqual([v.shape[0] for v in beds], [80, 80, 80])                 # the row range of cfg is not used
        np.testing.assert_allclose(item["vol"][10:70], beds[0][10:70], rtol=1e-6)  # away from a joint: that bed alone
        np.testing.assert_allclose(item["vol"][90:140], beds[1][14:64], rtol=1e-6)
        k = int(np.unravel_index(int(np.argmax(item["vol"][:76])), item["vol"][:76].shape)[0])
        self.assertTrue(10 <= k <= 25, k)                                          # the point source, in bed 1 (row ~41)
        self.assertEqual(seen[-1][0], seen[-1][1])                                 # progress reaches the end
        self.assertGreater(wb.estimate_seconds(plan, sels, 10.0, 80, 48), 0)

    def test_shorter_dwell_thins_every_bed(self):
        ctx = pl.ReconContext(None)
        cfg = ReconConfig(iterations=1, subsets=4, attenuation=False, psf=False)
        stops = np.arange(0, 48, 4)
        sels = [{"name": "full", "stops": stops}, {"name": "half", "stops": stops, "dwell": 0.5},
                {"name": "half again", "stops": stops, "dwell": 0.5}]
        try:
            res = wb.reconstruct_wholebody(ctx, self.sets[:1], cfg, sels, self.sets[0], seed=3)
        finally:
            ctx.close()
        full, half, again = (it["vol"] for it in res["items"])
        np.testing.assert_array_equal(half, again)                 # one thinned scan per bed and dwell
        self.assertFalse(np.array_equal(full, half))
        # scaled to the acquired dwell (not half of it).  The whole-volume sum of a low-count, 1-iteration image
        # reads several percent high (the known low-count bias), hence the wide limits.
        ratio = float(half.sum()) / float(full.sum())
        self.assertGreater(ratio, 0.8)
        self.assertLess(ratio, 1.25)


if __name__ == "__main__":
    unittest.main()
