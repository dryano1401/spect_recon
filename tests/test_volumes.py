"""Export of reconstructed volumes (DICOM NM reconstruction + NumPy)."""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pydicom  # noqa: E402

import angle_info as ai  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import (ProjectionSet, ReconAlignment, build_recon_dataset, find_recon_alignments,  # noqa: E402
                      read_recon_volume, recon_slope, rotation_axis_xy, write_dataset)

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


def fake_volume(nz=32, n=128, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.random((nz, n, n)).astype(np.float32) * 0.01
    v[10, 76, 78] = 6.0                                   # one hot voxel, off-centre in every direction
    return v


class SlopeTests(unittest.TestCase):
    def test_common_scale_uses_the_largest_volume(self):
        a, b = np.full((2, 2, 2), 3.0), np.full((2, 2, 2), 6.5535)
        self.assertAlmostEqual(recon_slope([a, b]), 1e-4)
        self.assertEqual(recon_slope([np.zeros((2, 2, 2))]), 1.0)


class AlignmentTests(unittest.TestCase):
    """Placing a volume as a (synthetic) scanner reconstruction is placed."""

    def scanner(self, tilt=0.0, shape=(233, 128, 128), d=4.0, origin=(-254.0, -371.0, 800.0)):
        c, s = np.cos(tilt), np.sin(tilt)                         # tilt about x: rows lean towards -z
        return ReconAlignment(np.array(origin, float), np.array([1.0, 0.0, 0.0]), np.array([0.0, c, -s]), (d, d, d), shape)

    def test_no_tilt_matches_the_plain_position(self):
        a = self.scanner()
        pos, iop = a.place(128, 128, 4.0, 1000.0)
        np.testing.assert_allclose(pos, [-254.0, -371.0, 1000.0], atol=1e-9)
        np.testing.assert_allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-12)
        self.assertAlmostEqual(a.tilt_deg, 0.0)

    def test_tilt_pivots_on_the_rotation_axis(self):
        a = self.scanner(tilt=np.radians(0.5))
        self.assertAlmostEqual(a.tilt_deg, 0.5, places=6)
        pos, iop = a.place(128, 128, 4.0, 1000.0)
        pos, col, row = np.array(pos), np.array(iop[:3]), np.array(iop[3:])
        n = np.cross(col, row)
        # same indices -> same position as the scanner's volume, whatever the frame
        k = (1000.0 - (a.origin + 63.5 * 4.0 * a.row_dir + 63.5 * 4.0 * a.col_dir)[2]) / (4.0 * a.normal[2])
        np.testing.assert_allclose(pos, a.origin + k * 4.0 * a.normal, atol=1e-9)
        axis = pos + 63.5 * 4.0 * row + 63.5 * 4.0 * col            # our first frame, on the rotation axis
        self.assertAlmostEqual(float(axis[2]), 1000.0, places=9)    # frames keep their z there
        self.assertGreater(float((axis + 100 * 4.0 * n)[1]), float(axis[1]) + 3.0)   # and the stack leans in y

    def test_smaller_matrix_stays_centred(self):
        a = self.scanner()
        pos, _ = a.place(64, 64, 8.0, 900.0)                       # 64 x 64 at 8 mm against a 128 x 128 at 4 mm
        np.testing.assert_allclose(np.array(pos[:2]) + 31.5 * 8.0, np.array([-254.0, -371.0]) + 63.5 * 4.0, atol=1e-9)


@unittest.skipUnless(HAVE, "real SPECT data not available")
class ReconDicomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")
        cls.dx = float(cls.ps.header.PixelSpacing[0])
        cls.z_row0 = float(cls.ps.header.DetectorInformationSequence[0].ImagePositionPatient[2])

    def test_round_trip_values_and_position(self):
        vol = fake_volume()
        with tempfile.TemporaryDirectory() as td:
            ds = build_recon_dataset(self.ps, vol, rows=(24, 56), center_xy=(0.0, -117.0), description="test volume",
                                     corrected=("UNIF", "ATTN"), kernel=("OSEM,6i,8s", "Gauss,4.00mm"))
            write_dataset(ds, Path(td) / "v.dcm")
            g = read_recon_volume(Path(td) / "v.dcm")
            h = g["header"]
        slope = float(h.RescaleSlope)
        self.assertAlmostEqual(slope, 6.0 / 65535.0, places=12)
        self.assertEqual(g["vol"].shape, vol.shape)
        self.assertLessEqual(float(np.abs(g["vol"][::-1] - vol).max()), slope / 2 * 1.001)   # frames are in ascending z
        np.testing.assert_allclose(g["normal"], [0, 0, 1], atol=1e-12)
        self.assertEqual(g["spacing"], (self.dx, self.dx, self.dx))
        # hot voxel: row 24 + 10 of the bed, y index 76, x index 78
        k, r, c = np.unravel_index(int(np.argmax(g["vol"])), g["vol"].shape)
        p = g["origin"] + k * self.dx * g["normal"] + r * self.dx * g["row_dir"] + c * self.dx * g["col_dir"]
        np.testing.assert_allclose(p, [(78 - 63.5) * self.dx, -117.0 + (76 - 63.5) * self.dx,
                                       self.z_row0 - self.dx * 34], atol=1e-6)

    def test_header_describes_a_reconstruction(self):
        ds = build_recon_dataset(self.ps, fake_volume(), rows=(24, 56), center_xy=(0.0, -117.0), description="a" * 80,
                                 comment="stops 1-48", series_number=2003)
        self.assertEqual(list(ds.ImageType), ["DERIVED", "PRIMARY", "RECON TOMO", "EMISSION"])
        self.assertEqual((int(ds.NumberOfFrames), ds.NumberOfSlices, len(ds.SliceVector)), (32, 32, 32))
        self.assertEqual(ds.FrameIncrementPointer, pydicom.tag.Tag(0x0054, 0x0080))
        for kw in ("EnergyWindowVector", "DetectorVector", "RotationVector", "AngularViewVector"):
            self.assertNotIn(kw, ds)
        self.assertFalse(any(e.tag.is_private for e in ds))
        self.assertEqual((ds.NumberOfEnergyWindows, ds.NumberOfDetectors, len(ds.DetectorInformationSequence)), (1, 1, 1))
        self.assertEqual(len(ds.SeriesDescription), 64)
        self.assertIn("stops 1-48", ds.ImageComments)
        self.assertIn("counts per view per voxel", ds.ImageComments)
        self.assertEqual(ds.FrameOfReferenceUID, self.ps.header.FrameOfReferenceUID)     # same space as the CT
        self.assertNotEqual(ds.SOPInstanceUID, self.ps.header.SOPInstanceUID)
        self.assertNotEqual(ds.SeriesInstanceUID, self.ps.header.SeriesInstanceUID)
        self.assertAlmostEqual(float(ds.RealWorldValueMappingSequence[0].RealWorldValueSlope), float(ds.RescaleSlope))

    def test_rejects_wrong_shape_and_negative_values(self):
        with self.assertRaises(ValueError):
            build_recon_dataset(self.ps, fake_volume(nz=30), rows=(24, 56), center_xy=(0, 0), description="x")
        with self.assertRaises(ValueError):
            build_recon_dataset(self.ps, -fake_volume(), rows=(24, 56), center_xy=(0, 0), description="x")

    def test_rotation_axis_without_ct(self):
        x, y = rotation_axis_xy(self.ps)
        self.assertEqual(x, 0.0)
        self.assertAlmostEqual(y, -117.1, places=3)       # table height; the CT matrix centre is at -117.0

    def test_scanner_reconstruction_is_found_and_used(self):
        frame = str(self.ps.header.FrameOfReferenceUID)
        found = find_recon_alignments(DATA, frame)
        self.assertGreaterEqual(len(found), 1)
        self.assertEqual(find_recon_alignments(DATA, "1.2.3"), [])              # another study: nothing to use
        with self.assertRaises(ValueError):
            ReconAlignment.from_file(DATA / "IMG-0002-00001.dcm")               # projections are not a reconstruction
        a = found[0]
        self.assertAlmostEqual(a.tilt_deg, 0.41, places=1)
        vol = fake_volume()
        with tempfile.TemporaryDirectory() as td:
            write_dataset(build_recon_dataset(self.ps, vol, rows=(24, 56), center_xy=(0.0, -117.0), description="t",
                                              align=a), Path(td) / "v.dcm")
            g = read_recon_volume(Path(td) / "v.dcm")
            self.assertEqual(find_recon_alignments(td, frame), [])              # our own exports are never picked up
        # the hot voxel (frame 21 = row 34, y index 76, x index 78) lies where the scanner puts those indices:
        # its slice 256 - 34 = 222, to within the 0.5 mm by which its slices miss the detector rows
        k, r, c = np.unravel_index(int(np.argmax(g["vol"])), g["vol"].shape)
        self.assertEqual((int(k), int(r), int(c)), (21, 76, 78))
        p = g["origin"] + k * self.dx * g["normal"] + r * self.dx * g["row_dir"] + c * self.dx * g["col_dir"]
        d = a.spacing[0]
        q = a.origin + 222 * d * a.normal + 76 * d * a.row_dir + 78 * d * a.col_dir
        np.testing.assert_allclose(p[:2], q[:2], atol=0.05)
        self.assertLess(abs(float(p[2] - q[2])), 0.7)
        plain_y = -117.0 + (76 - 63.5) * self.dx
        self.assertGreater(float(p[1]) - plain_y, 5.0)                          # about 7 mm from the untilted position

    def test_export_volumes(self):
        a, b = fake_volume(seed=1), fake_volume(seed=2) * 0.5
        items = [{"name": "All stops", "kind": "all", "stops": np.arange(48), "vol": a, "voi_pct": 0.0},
                 {"name": "24 evenly spaced", "kind": "even", "stops": np.arange(0, 48, 2), "vol": b, "voi_pct": 0.3},
                 {"name": "not reconstructed", "kind": "custom", "stops": np.arange(3), "vol": None}]
        cfg = ReconConfig(iterations=6, subsets=8)
        with tempfile.TemporaryDirectory() as td:
            idx = ai.export_volumes(Path(td) / "out", self.ps, items, rows=(24, 56), center_xy=(0.0, -117.0), cfg=cfg,
                                    dwell_s=8.0, n_stops_total=48, dicom=True, numpy=True, stamp="s1")
            self.assertEqual([r["dicom_file"] for r in idx], ["01_All_stops.dcm", "02_24_evenly_spaced.dcm"])
            np.testing.assert_array_equal(np.load(Path(td) / "out" / idx[1]["numpy_file"]), b)       # exact, tool order
            g = [read_recon_volume(Path(td) / "out" / r["dicom_file"]) for r in idx]
            with open(Path(td) / "out" / "volumes_index.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
            again = ai.export_volumes(Path(td) / "again", self.ps, items[:1], rows=(24, 56), center_xy=(0.0, -117.0),
                                      cfg=cfg, stamp="s2")
            h2 = pydicom.dcmread(Path(td) / "again" / again[0]["dicom_file"], stop_before_pixels=True)
            al = ReconAlignment(np.array([-300.0, -420.0, 800.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                (self.dx, self.dx, self.dx), (233, 128, 128), description="vendor")
            moved = ai.export_volumes(Path(td) / "moved", self.ps, items[:1], rows=(24, 56), center_xy=(0.0, -117.0),
                                      cfg=cfg, stamp="s3", align=al)
            g3 = read_recon_volume(Path(td) / "moved" / moved[0]["dicom_file"])
            self.assertFalse((Path(td) / "again" / "01_All_stops.npy").exists())
        s = [float(x["header"].RescaleSlope) for x in g]
        self.assertEqual(s[0], s[1])                                    # one scale for the whole save
        self.assertAlmostEqual(float(g[1]["vol"].max()) / float(g[0]["vol"].max()), 0.5, places=3)
        self.assertEqual(rows[1]["stops"], "1-47:2")
        c = g[1]["header"].ImageComments
        self.assertIn("1-47:2", c)
        self.assertIn("24 of 48 gantry stops at 8.00 s", c)
        self.assertIn("OSEM 6 iterations x 8 subsets", c)
        self.assertEqual(list(g[1]["header"].CorrectedImage), ["UNIF", "ATTN", "SCAT"])
        uids = {x["header"].SeriesInstanceUID for x in g} | {h2.SeriesInstanceUID}
        self.assertEqual(len(uids), 3)                                  # a later save never reuses a series UID
        self.assertIn("no tilt", idx[0]["dicom_position"])
        self.assertIn("vendor", moved[0]["dicom_position"])
        self.assertIn("taken from the scanner reconstruction 'vendor", g3["header"].ImageComments)
        np.testing.assert_allclose(g3["origin"][:2], [-300.0, -420.0], atol=1e-6)   # the scanner's corner, not the CT centre
        with self.assertRaises(ValueError):
            ai.export_volumes(tempfile.gettempdir(), self.ps, items, rows=(24, 56), center_xy=(0, 0), dicom=False)
        with self.assertRaises(ValueError):
            ai.export_volumes(tempfile.gettempdir(), self.ps, items[2:], rows=(24, 56), center_xy=(0, 0))


if __name__ == "__main__":
    unittest.main()
