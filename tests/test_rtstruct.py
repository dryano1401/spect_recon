"""RT structure sets on the SPECT grid and organ statistics.  Run:  python -m unittest discover -s tests -v

No structure set comes with the test data, so the tests write their own (make_rtstruct).
"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pydicom  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

import ct as ctmod  # noqa: E402
import pipeline as pl  # noqa: E402
import protocol_study as st  # noqa: E402
import rtstruct as rs  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()
V = 4.7952


def circle(cx, cy, r, n=120):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def cylinder(cx, cy, r, z0, z1, dz):
    """{z: [circle]} on planes dz apart that cover z0..z1."""
    return {round(float(z), 2): [circle(cx, cy, r)] for z in np.arange(z0 + dz / 2.0, z1, dz)}


def make_rtstruct(path, rois, frame_uid="1.2.3.4", series_uid="1.2.3.5", label="TEST"):
    """Write a structure set.  rois: (name, type, {z: [polygons (n, 2)]}) or (name, type, planes, geometric type)."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.StructureSetLabel = "RTSTRUCT", label
    ds.PatientName, ds.PatientID = "TEST^PHANTOM", "TEST"
    ref = Dataset()
    ref.FrameOfReferenceUID = frame_uid
    study, series = Dataset(), Dataset()
    series.SeriesInstanceUID = series_uid
    study.RTReferencedSeriesSequence = [series]
    ref.RTReferencedStudySequence = [study]
    ds.ReferencedFrameOfReferenceSequence = [ref]
    ds.StructureSetROISequence, ds.ROIContourSequence, ds.RTROIObservationsSequence = [], [], []
    for i, roi in enumerate(rois, 1):
        name, kind, planes = roi[:3]
        geom = roi[3] if len(roi) > 3 else "CLOSED_PLANAR"
        s = Dataset()
        s.ROINumber, s.ROIName, s.ReferencedFrameOfReferenceUID = i, name, frame_uid
        ds.StructureSetROISequence.append(s)
        o = Dataset()
        o.ObservationNumber, o.ReferencedROINumber, o.RTROIInterpretedType = i, i, kind
        ds.RTROIObservationsSequence.append(o)
        c = Dataset()
        c.ReferencedROINumber, c.ContourSequence = i, []
        for z, polys in planes.items():
            for p in polys:
                k = Dataset()
                k.ContourGeometricType, k.NumberOfContourPoints = geom, len(p)
                k.ContourData = [f"{v:.3f}" for v in np.c_[p, np.full(len(p), z)].ravel()]
                c.ContourSequence.append(k)
        ds.ROIContourSequence.append(c)
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)
    return Path(path)


class TestContours(unittest.TestCase):
    def test_even_odd_fill(self):
        xs = np.arange(-60, 60, 0.25) + 0.125
        ring = rs.plane_fill([circle(0, 0, 40, 720), circle(0, 0, 20, 720)], xs, xs)
        self.assertAlmostEqual(ring.sum() * 0.0625, np.pi * 1200.0, delta=3.0)           # the inner contour is a hole
        self.assertFalse(ring[240, 240])
        sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        for pts in (np.arange(-5, 15, 1.0) + 0.5, np.arange(-5, 15, 1.0)):               # also with points on the edges
            self.assertEqual(rs.plane_fill([sq], pts, pts).sum(), 100)
            self.assertEqual(rs.plane_fill([sq[::-1]], pts, pts).sum(), 100)             # either winding
        self.assertEqual(rs.plane_fill([sq + 100.0], pts, pts).sum(), 0)                 # outside the grid

    def test_a_sphere_keeps_its_volume_and_its_place(self):
        R, c = 30.0, (10.0, -20.0, 100.0)
        roi = rs.Roi(1, "sphere", "ORGAN")
        for z in np.arange(c[2] - R + 1.5, c[2] + R, 3.0):
            roi.planes[round(float(z), 2)] = [circle(c[0], c[1], np.sqrt(R * R - (z - c[2]) ** 2), 180)]
        x = (np.arange(128) - 63.5) * V
        z = 250.0 - V * np.arange(80)                                # slices run towards -z, as detector rows do
        f = rs.fraction_on_grid(roi, x, x, z)
        self.assertAlmostEqual(f.sum() * V ** 3 / 1000.0, 4.0 / 3.0 * np.pi * R ** 3 / 1000.0, delta=1.0)
        zz, yy, xx = np.meshgrid(z, x, x, indexing="ij")
        for grid, want in ((xx, c[0]), (yy, c[1]), (zz, c[2])):
            self.assertAlmostEqual(float((f * grid).sum() / f.sum()), want, delta=0.1)
        self.assertEqual(float(f.max()), 1.0)
        f2 = rs.fraction_on_grid(roi, x, x, z[::-1])                 # the other slice order gives the same volume, flipped
        np.testing.assert_allclose(f2[::-1], f, atol=1e-6)
        one = rs.Roi(2, "disc", "ORGAN", {100.0: [circle(0, 0, 20)]})  # a single plane stands for one slab
        self.assertAlmostEqual(rs.fraction_on_grid(one, x, x, z, slab_mm=5.0).sum() * V ** 3, np.pi * 400 * 5.0, delta=40.0)

    def test_reading_a_structure_set(self):
        with tempfile.TemporaryDirectory() as d:
            tilted = {0.0: [np.c_[circle(0, 0, 10), np.zeros(120)][:, :2]]}
            f = make_rtstruct(Path(d) / "rs.dcm", [
                ("Kidney_L", "ORGAN", cylinder(-60, 0, 25, 0, 30, 3.0)),
                ("Kidney_L", "ORGAN", cylinder(60, 0, 25, 0, 30, 3.0)),          # the same name twice
                ("BODY", "EXTERNAL", cylinder(0, 0, 150, -30, 60, 3.0)),
                ("Marker", "MARKER", tilted, "POINT"),                            # not a closed contour
                ("", "", cylinder(0, 80, 10, 0, 9, 3.0))], frame_uid="9.8.7")
            self.assertEqual(rs.find_structure_sets([d]), [f])
            ss = rs.load_structure_set(f)
        self.assertEqual(ss.frame_of_reference, "9.8.7")
        self.assertEqual(ss.series_uid, "1.2.3.5")
        self.assertEqual([r.name for r in ss.rois], ["Kidney_L", "Kidney_L (2)", "BODY", "Marker", "ROI 5"])
        self.assertEqual(ss.names(), ["Kidney_L", "Kidney_L (2)", "ROI 5"])       # organs: no body outline, nothing empty
        self.assertEqual(ss.names(organs_only=False), ["Kidney_L", "Kidney_L (2)", "BODY", "ROI 5"])
        k = ss.roi("Kidney_L")
        self.assertEqual((len(k.planes), k.n_contours, k.skipped), (10, 10, 0))
        self.assertAlmostEqual(k.spacing(5.0), 3.0)
        self.assertEqual(k.z_range, (1.5, 28.5))
        self.assertEqual(ss.roi("Marker").skipped, 1)
        self.assertNotEqual(ss.digest(), ss.digest(["Kidney_L"]))
        x = (np.arange(128) - 63.5) * V
        masks = rs.masks_on_grid(ss, x, x, 60.0 - V * np.arange(20))
        self.assertEqual(list(masks), ["Kidney_L", "Kidney_L (2)", "ROI 5"])
        self.assertAlmostEqual(masks["Kidney_L"].sum() * V ** 3 / 1000.0, np.pi * 625 * 30 / 1000.0, delta=4.0)
        self.assertFalse((masks["Kidney_L"] & masks["Kidney_L (2)"]).any())
        self.assertEqual(list(rs.masks_on_grid(ss, x, x, 500.0 - V * np.arange(20))), [])      # the grid is elsewhere
        self.assertEqual(list(rs.masks_on_grid(ss, x, x, 60.0 - V * np.arange(20), names=["BODY"])), ["BODY"])

    def test_not_a_structure_set(self):
        with tempfile.TemporaryDirectory() as d:
            f = make_rtstruct(Path(d) / "rs.dcm", [("A", "ORGAN", cylinder(0, 0, 10, 0, 9, 3.0))])
            ds = pydicom.dcmread(f)
            ds.Modality = "CT"
            ds.save_as(Path(d) / "ct.dcm")
            with self.assertRaises(ValueError):
                rs.load_structure_set(Path(d) / "ct.dcm")

    def test_organ_statistics(self):
        rng = np.random.default_rng(1)
        vol = np.zeros((20, 30, 30), np.float32)
        m = np.zeros(vol.shape, bool)
        m[5:15, 8:22, 8:22] = True
        vol[m] = 100.0
        noisy = vol + rng.normal(0.0, 10.0, vol.shape).astype(np.float32) * m
        small = np.zeros(vol.shape, bool)
        small[2, 2, 2:4] = True
        rows = rs.organ_stats(noisy, {"organ": m, "tiny": small, "other grid": np.ones((2, 2, 2), bool)}, 0.1, ref=vol)
        self.assertEqual([r["organ"] for r in rows], ["organ", "tiny"])
        r = rows[0]
        self.assertEqual((r["voxels"], r["core_voxels"]), (1960, 8 * 12 * 12))
        self.assertAlmostEqual(r["volume_ml"], 196.0)
        self.assertAlmostEqual(r["cov_pct"], 10.0, delta=0.6)
        self.assertAlmostEqual(r["core_cov_pct"], 10.0, delta=0.8)
        self.assertAlmostEqual(r["voxel_diff_rms_pct"], 10.0, delta=0.6)          # the noise the reference does not have
        self.assertAlmostEqual(r["mean_diff_pct"], 0.0, delta=1.0)
        self.assertAlmostEqual(r["total"], r["mean"] * r["voxels"], delta=1e-3 * r["total"])
        self.assertEqual(rows[1]["core_voxels"], 0)                               # too small to have a core
        self.assertTrue(np.isnan(rows[1]["core_cov_pct"]))
        edge = vol.copy()
        edge[5] = 50.0                                                            # an edge effect: gone in the core
        e = rs.organ_stats(edge, {"organ": m}, 0.1)[0]
        self.assertGreater(e["cov_pct"], 10.0)
        self.assertAlmostEqual(e["core_cov_pct"], 0.0, delta=1e-4)
        self.assertNotIn("mean_diff_pct", e)

    def test_organs_are_regions_of_the_study(self):
        ref = np.zeros((24, 32, 32), np.float32)
        ref[8:16, 10:20, 10:20] = 50.0
        ref[10:12, 12:14, 12:14] = 100.0
        organ = np.zeros(ref.shape, bool)
        organ[8:16, 10:20, 10:20] = True

        class Bed:
            def __init__(self):
                self.ps = type("P", (), {"name": "BED1"})()
                self.offset, self.n = 0.0, 24

        plan = type("Plan", (), {"beds": [Bed()], "voxel_mm": V})()
        study = st.StudyConfig(region_smooth_mm=0.0, voi_min_ml=0.1)
        regs = st.define_regions(ref, V, plan, study, {"Liver": organ, "Empty": np.zeros(ref.shape, bool)})
        liver = [r for r in regs if r.info.get("organ")]
        self.assertEqual([r.name for r in liver], ["Liver"])
        self.assertEqual((liver[0].kind, liver[0].info["voxels"], liver[0].info["bed"]), ("voi", 800, "BED1"))
        self.assertNotIn(regs.index(liver[0]), st.reference_vois(regs))           # not drawn anew in the outline check
        with self.assertRaises(ValueError):
            st.define_regions(ref, V, plan, study, {"Liver": np.ones((2, 2, 2), bool)})
        j = regs.index(liver[0])
        rng = np.random.default_rng(3)
        m = st.measure(ref + rng.normal(0, 5.0, ref.shape).astype(np.float32), ref, regs)
        self.assertAlmostEqual(m["diffs"][j], 100.0 * 5.0 / liver[0].info["ref_mean"], delta=0.5)
        self.assertGreater(m["covs"][j], st.measure(ref, ref, regs)["covs"][j])
        self.assertEqual(st.measure(ref, ref, regs)["diffs"][j], 0.0)


@unittest.skipUnless(HAVE, "real projection data not available")
class TestOrgansOnData(unittest.TestCase):
    """A structure set written round the hot source of bed 1, in the frame of reference of the test CT."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        groups = ctmod.find_ct_series([DATA])
        cls.ct_files = sorted(max(groups.values(), key=len))
        cls.frame = str(pydicom.dcmread(cls.ct_files[0], stop_before_pixels=True).FrameOfReferenceUID)
        cls.cfg = ReconConfig(iterations=1, subsets=8, attenuation=False, psf=False)
        ctx = pl.ReconContext(cls.ct_files)
        try:
            cls.rows = ctx.default_rows(cls.ps, False)
            cls.vol = pl.reconstruct(ctx, cls.ps, cls.ps.counts, 1.0, pl.ReconPlan(cfg=cls.cfg))
            c = ctx.ct()
            cls.dz = c.dz
            cls.axes = rs.bed_axes(c.center_xy, float(cls.ps.header.PixelSpacing[0]), cls.ps.cols,
                                   float(cls.ps.header.DetectorInformationSequence[0].ImagePositionPatient[2]), cls.rows)
        finally:
            ctx.close()
        cls.peak = np.unravel_index(int(np.argmax(cls.vol)), cls.vol.shape)
        x, y, z = (cls.axes[0][cls.peak[2]], cls.axes[1][cls.peak[1]], cls.axes[2][cls.peak[0]])
        cls.rs_file = make_rtstruct(Path(cls.tmp.name) / "rs.dcm", [
            ("Source", "ORGAN", cylinder(x, y, 15.0, z - 15.0, z + 15.0, cls.dz)),
            ("Background", "ORGAN", cylinder(x + 60.0, y, 15.0, z - 15.0, z + 15.0, cls.dz)),
            ("Far away", "ORGAN", cylinder(x, y, 15.0, z + 5000.0, z + 5030.0, cls.dz)),
            ("BODY", "EXTERNAL", cylinder(x, y, 150.0, z - 60.0, z + 60.0, cls.dz))], frame_uid=cls.frame)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _ctx(self, names=None):
        ctx = pl.ReconContext(self.ct_files)
        ctx.set_structures(rs.load_structure_set(self.rs_file), names)
        self.addCleanup(ctx.close)
        return ctx

    def test_the_organ_lies_on_the_source(self):
        ctx = self._ctx()
        masks = ctx.organ_masks(self.ps, self.rows)
        self.assertEqual(list(masks), ["Source", "Background"])              # organs that reach the bed, no body outline
        m = masks["Source"]
        self.assertEqual(m.shape, self.vol.shape)
        self.assertTrue(m[self.peak])
        self.assertAlmostEqual(m.sum() * (V / 10.0) ** 3, np.pi * 15.0 ** 2 * 30.0 / 1000.0, delta=3.0)
        com = np.argwhere(m).mean(axis=0)
        np.testing.assert_allclose(com, self.peak, atol=0.6)
        self.assertIs(ctx.organ_masks(self.ps, self.rows), masks)            # kept
        rows = rs.organ_stats(self.vol, masks, (V / 10.0) ** 3)
        self.assertGreater(rows[0]["mean"], 5.0 * rows[1]["mean"])           # the source against the background
        # a part of the bed, and rows past the detector (a whole-body volume): the same voxels
        part = ctx.organ_masks(self.ps, (self.rows[0] + 10, self.rows[1] - 5))["Source"]
        np.testing.assert_array_equal(part, m[10:-5])
        wide = ctx.organ_masks(self.ps, (self.rows[0] - 20, self.rows[1] + 20))["Source"]
        np.testing.assert_array_equal(wide[20:-20], m)
        self.assertFalse(wide[:20].any() or wide[-20:].any())
        ctx.set_structures(ctx.structures, ["BODY"])
        self.assertEqual(list(ctx.organ_masks(self.ps, self.rows)), ["BODY"])
        ctx.set_structures(None)
        self.assertEqual(ctx.organ_masks(self.ps, self.rows), {})

    def test_contours_traced_on_the_ct_land_on_the_attenuation_map(self):
        """Independent of how the test organs were made: the outline of the object in the CT, traced slice by slice in
        CT coordinates, must cover the voxels where the attenuation map of the same CT is dense."""
        import contourpy
        ctx = pl.ReconContext(self.ct_files)
        self.addCleanup(ctx.close)
        c = ctx.ct()
        mu, covered = ctx.mu(self.ps)
        rows = (int(np.flatnonzero(covered).min()), int(np.flatnonzero(covered).max()) + 1)
        dense = mu[rows[0]:rows[1]] > 0.5 * ctmod.CtToMu().mu_water
        self.assertGreater(dense.sum(), 2000)
        hu = ndi.gaussian_filter(c.hu, (0, 1.5, 1.5))
        planes = {}
        for k in range(hu.shape[0]):
            img = np.pad(hu[k], 1, constant_values=-1000.0)                 # closes outlines that reach the image edge
            lines = contourpy.contour_generator(z=img).lines(-500.0)
            polys = [np.c_[c.x0 + (p[:, 0] - 1.0) * c.dx, c.y0 + (p[:, 1] - 1.0) * c.dy] for p in lines if len(p) > 8]
            if polys:
                planes[round(float(c.z0 + k * c.dz), 2)] = polys
        f = make_rtstruct(Path(self.tmp.name) / "ct_outline.dcm", [("Object", "ORGAN", planes)], frame_uid=self.frame)
        ctx.set_structures(rs.load_structure_set(f))
        m = ctx.organ_masks(self.ps, rows)["Object"]
        dice = 2.0 * (m & dense).sum() / (m.sum() + dense.sum())
        self.assertGreater(dice, 0.93)
        np.testing.assert_allclose(np.argwhere(m).mean(axis=0), np.argwhere(dense).mean(axis=0), atol=0.5)

    def test_organs_need_the_ct(self):
        ctx = pl.ReconContext(None)
        ctx.set_structures(rs.load_structure_set(self.rs_file))
        with self.assertRaises(RuntimeError):
            ctx.organ_masks(self.ps, self.rows)

    def test_study_with_organs(self):
        ctx = self._ctx()
        kw = dict(dwell_s=(4,), stops=(48, 24), realizations=2, voi_min_ml=0.5)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            plain = st.run_study(ctx, [self.ps], self.cfg, st.StudyConfig(**kw), d)
            self.assertEqual(plain["organs"], [])
            self.assertNotIn("Table 10", (out / "REPORT.md").read_text(encoding="utf-8"))
            log = []
            res = st.run_study(ctx, [self.ps], self.cfg, st.StudyConfig(organs=True, **kw), d, log=log.append)
            self.assertIn("Reference: taken from the cache", log)                    # organs do not cost the reference
            self.assertEqual(res["organs"], ["Source", "Background"])
            self.assertEqual(res["protocols"][0]["vois"], plain["protocols"][0]["vois"] + 2)
            src = [x for x in res["summary"] if x["region"] == "Source"]
            self.assertEqual(len(src), 2)
            for x, y in zip(src, [x for x in plain["summary"] if x["region"] == "VOI 1"]):
                self.assertTrue(x["organ"])
                self.assertLess(abs(x["bias_pct"]), 10.0)
                self.assertGreater(x["voxel_diff_rms_pct"], 0.0)
                self.assertGreater(x["ref_voxel_cov_pct"], 0.0)
                self.assertFalse(y["organ"])
            self.assertLess(src[0]["voxel_diff_rms_pct"], src[1]["voxel_diff_rms_pct"])    # 48 stops against 24
            names = sorted(f.name for f in next((out / "cache").iterdir()).iterdir())
            self.assertTrue(any("_org" in n for n in names) and any("_r0.npz" in n for n in names))
            report = (out / "REPORT.md").read_text(encoding="utf-8")
            for text in ("Table 10. Organ VOIs from the structure set", "Table 11. Voxel noise inside the organs",
                         "Organ VOIs were taken from the RT structure set", "hot-spot VOIs and 2 organs"):
                self.assertIn(text, report)
            with open(out / "regions.csv", newline="") as fh:
                reg = {r["region"]: r for r in csv.DictReader(fh)}
            self.assertEqual(reg["Source"]["organ"], "True")
            # a second run finds everything
            log2 = []
            st.run_study(ctx, [self.ps], self.cfg, st.StudyConfig(organs=True, **kw), d, log=log2.append)
            self.assertFalse([m for m in log2 if "building the projector" in m.lower()])
        ctx.set_structures(None)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            st.run_study(ctx, [self.ps], self.cfg, st.StudyConfig(organs=True, **kw), d)

    def test_dose_study_of_the_main_tool(self):
        ctx = self._ctx(["Source"])
        plan = pl.ReconPlan(cfg=self.cfg, voi_thresholds=(0.4,))
        with tempfile.TemporaryDirectory() as d:
            res = pl.run_study([self.ps], [50.0], 2, 5, [0, 1, 2, 3], d, write_dicom=False, plan=plan, ctx=ctx)
        vois = {r["voi"] for r in res["summary"]}
        self.assertIn("Source", vois)
        self.assertEqual(len(vois), 2)
        s = next(r for r in res["summary"] if r["voi"] == "Source")
        self.assertLess(abs(s["bias_pct"]), 10.0)
        self.assertGreater(s["voxel_cov_pct"], 0.0)

    def test_tools(self):
        from PyQt6 import QtWidgets

        import angle_gui
        import gui
        import gui_structs
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
        w = gui.MainWindow()
        last = w.settings.value("last_dir", "")
        self.addCleanup(lambda: (w.settings.setValue("last_dir", last), w.close()))
        w.add_paths([str(DATA / "IMG-0002-00001.dcm")])
        self.assertTrue(w.ctx.ct_files)
        self.assertEqual(w.rs_lbl.text(), gui_structs.NO_RS)                  # none next to the CT
        self.assertTrue(w._load_structures(self.rs_file, quiet=True))
        self.assertIn("3 organ(s): Source, Background, Far away", w.rs_lbl.text())      # as chosen; one is off this bed
        dlg = gui_structs.RoiDialog(w.ctx.structures, w.ctx.organ_names, w)
        self.assertEqual(dlg.names(), ["Source", "Background", "Far away"])
        dlg._tick(lambda r: True)
        self.assertEqual(len(dlg.names()), 4)
        ps = w.cur()
        ref = {"key": ps.key, "vol": self.vol, "rows": self.rows, "unit": "cps/voxel", "plan": pl.ReconPlan(cfg=self.cfg),
               "vois": {}}
        w._set_organs(ref, w._organs_for(ps, self.rows))
        self.assertEqual(list(ref["organs"]), ["Source", "Background"])
        w.ref_recon[ps.key] = ref
        w._organ_run(ps, ref, "Reference")
        prev = {**ref, "vol": self.vol * 1.1, "retain": 0.5}
        w._organ_run(ps, prev, "Thinned 50%", ref)
        self.assertEqual((w.org_table.rowCount(), w.org_table.columnCount()), (2, 4))
        self.assertIn("1 it x 8 sub", w.org_table.horizontalHeaderItem(2).text())
        w.org_metric.setCurrentIndex(w.org_metric.findData("mean_diff_pct"))
        self.assertEqual((w.org_table.item(0, 2).text(), w.org_table.item(0, 3).text()), ("-", "+10.0"))
        w.org_metric.setCurrentIndex(w.org_metric.findData("mean"))
        w.org_rel.setChecked(True)
        self.assertEqual((w.org_table.item(1, 2).text(), w.org_table.item(1, 3).text()), ("+0.0", "+10.0"))
        w.tabs.setCurrentWidget(w.recon_tab)                                   # draws the outlines
        with tempfile.TemporaryDirectory() as d:
            gui_structs.write_organ_csv(Path(d) / "o.csv", w.organ_runs)
            with open(Path(d) / "o.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual([(r["run"], r["organ"]) for r in rows],
                         [("1", "Source"), ("1", "Background"), ("2", "Source"), ("2", "Background")])
        self.assertEqual(rows[0]["mean_diff_pct"], "")
        self.assertAlmostEqual(float(rows[2]["mean_diff_pct"]), 10.0, places=3)
        w.remove_structures()
        self.assertEqual((w.rs_lbl.text(), ref["organs"]), (gui_structs.NO_RS, {}))
        self.assertEqual(w.org_table.columnCount(), 4)                         # earlier columns stay
        self.assertTrue(w._load_structures(self.rs_file, quiet=True))
        self.assertTrue(w.clear_all(confirm=False))
        self.assertEqual((w.rs_lbl.text(), w.organ_runs, w.ctx.structures), (gui_structs.NO_RS, [], None))

        a = angle_gui.AngleWindow()
        last_a = a.settings.value("last_dir", "")
        self.addCleanup(lambda: (a.settings.setValue("last_dir", last_a), a.close()))
        a.add_paths([str(DATA / "IMG-0002-00001.dcm")])
        self.assertTrue(a._load_structures(self.rs_file, quiet=True))
        import angle_study_gui
        d0 = angle_study_gui.StudyDialog(a, 8.001, 48, 1, "note", 60.0, organs=tuple(a.ctx.organ_names))
        self.assertTrue(d0.organs_chk.isChecked() and d0.study().organs)
        d1 = angle_study_gui.StudyDialog(a, 8.001, 48, 1, "note", 60.0)
        self.assertFalse(d1.organs_chk.isEnabled() or d1.study().organs)
        self.assertTrue(a.new_patient(confirm=False))
        self.assertEqual((a.rs_lbl.text(), a.ctx.structures), (gui_structs.NO_RS, None))


if __name__ == "__main__":
    unittest.main()
