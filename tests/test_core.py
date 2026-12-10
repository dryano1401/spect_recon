"""Core tests.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pydicom  # noqa: E402

from spect_io import ProjectionSet, build_output_dataset, write_dataset  # noqa: E402
from thinning import binomial_z, spawn_rng, thin_counts, thin_frames  # noqa: E402

DATA = Path(os.environ.get(
    "SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))


class ThinningStats(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_identity_and_zero(self):
        a = self.rng.poisson(3, (4, 8, 8)).astype(np.uint16)
        np.testing.assert_array_equal(thin_counts(a, 1.0, self.rng), a)
        self.assertEqual(thin_counts(a, 0.0, self.rng).sum(), 0)

    def test_bounds_and_dtype(self):
        a = self.rng.poisson(5, (4, 32, 32)).astype(np.uint16)
        t = thin_counts(a, 0.4, self.rng)
        self.assertEqual(t.dtype, a.dtype)
        self.assertTrue((t <= a).all())

    def test_rejects_float_and_bad_p(self):
        with self.assertRaises(TypeError):
            thin_counts(np.ones(3, float), 0.5, self.rng)
        with self.assertRaises(ValueError):
            thin_counts(np.ones(3, np.uint16), 1.5, self.rng)

    def test_mean_scales_with_p(self):
        a = self.rng.poisson(8.0, 2_000_000).astype(np.uint16)
        t = thin_counts(a, 0.3, self.rng)
        z = binomial_z(float(t.sum()), float(a.sum()), 0.3)
        self.assertLess(abs(z), 5)

    def test_result_is_still_poisson(self):
        """Fano factor (var/mean) of Poisson counts must stay 1 after thinning."""
        a = self.rng.poisson(12.0, 2_000_000).astype(np.uint16)
        for p in (0.5, 0.1):
            t = thin_counts(a, p, self.rng).astype(float)
            self.assertAlmostEqual(t.var() / t.mean(), 1.0, delta=0.02)

    def test_thinning_composes(self):
        a = self.rng.poisson(20.0, 1_000_000).astype(np.uint16)
        t = thin_counts(thin_counts(a, 0.5, self.rng), 0.4, self.rng)
        self.assertLess(abs(binomial_z(float(t.sum()), float(a.sum()), 0.2)), 5)

    def test_frame_mask(self):
        a = self.rng.poisson(10, (6, 16, 16)).astype(np.uint16)
        mask = np.array([1, 0, 1, 0, 0, 0], bool)
        t = thin_frames(a, 0.2, self.rng, mask)
        np.testing.assert_array_equal(t[~mask], a[~mask])
        self.assertTrue((t[mask].sum(axis=(1, 2)) < a[mask].sum(axis=(1, 2))).all())

    def test_rng_streams(self):
        a = np.full(1000, 20, np.uint16)
        x = thin_counts(a, 0.5, spawn_rng(7, 0.5, 0, 1))
        y = thin_counts(a, 0.5, spawn_rng(7, 0.5, 0, 1))
        np.testing.assert_array_equal(x, y)  # reproducible
        for other in (spawn_rng(8, 0.5, 0, 1), spawn_rng(7, 0.5, 1, 1), spawn_rng(7, 0.5, 0, 2)):
            self.assertFalse(np.array_equal(x, thin_counts(a, 0.5, other)))


@unittest.skipUnless((DATA / "IMG-0002-00001.dcm").exists(), "real SPECT data not available")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = ProjectionSet(DATA / "IMG-0002-00001.dcm")

    def test_geometry(self):
        ps = self.ps
        self.assertEqual((ps.n_win, ps.n_det, ps.n_view), (4, 2, 48))
        self.assertEqual(ps.counts.shape, (384, 128, 128))
        self.assertEqual(ps.frame_duration_ms, 8001)
        # frame layout from the DICOM vectors: window -> detector -> view
        self.assertEqual(ps.index[1, 0, 0], 96)
        self.assertEqual(ps.index[0, 1, 0], 48)
        self.assertEqual(len(np.unique(ps.index)), 384)
        self.assertAlmostEqual(ps.angles[0, 1] - ps.angles[0, 0], 3.75)

    def test_write_roundtrip(self):
        ps = self.ps
        p = 0.25
        rng = spawn_rng(42, p, 0, ps.key)
        th = thin_frames(ps.counts, p, rng, ps.frame_mask([0, 1, 2, 3]))
        ds = build_output_dataset(ps, th, retain=p, realization=0, seed=42,
                                  windows_thinned=[0, 1, 2, 3], scale_duration=True)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "t.dcm"
            write_dataset(ds, out)
            back = pydicom.dcmread(out)
            self.assertEqual(back.file_meta.TransferSyntaxUID, pydicom.uid.ExplicitVRLittleEndian)
            np.testing.assert_array_equal(back.pixel_array, th)
            self.assertNotEqual(back.SOPInstanceUID, ps.header.SOPInstanceUID)
            self.assertNotEqual(back.SeriesInstanceUID, ps.header.SeriesInstanceUID)
            self.assertEqual(back.StudyInstanceUID, ps.header.StudyInstanceUID)
            self.assertEqual(back.RotationInformationSequence[0].ActualFrameDuration, 2000)
            self.assertEqual(back.LargestImagePixelValue, int(th.max()))
            self.assertEqual(back.NumberOfFrames, 384)
            # everything else (energy windows, vectors, geometry, private tags) is unchanged
            for kw in ("EnergyWindowInformationSequence", "DetectorInformationSequence", "AngularViewVector",
                       "PixelSpacing", "FrameOfReferenceUID"):
                self.assertEqual(str(back[kw].value), str(ps.header[kw].value), kw)
            self.assertEqual(back[(0x0033, 0x1030)].value, "Lu-177_Quant")
            # the file must load back as a valid ProjectionSet
            again = ProjectionSet(out)
            self.assertEqual(again.index.shape, ps.index.shape)

    def test_real_counts_thin_correctly(self):
        ps = self.ps
        p = 0.1
        th = thin_frames(ps.counts, p, spawn_rng(3, p, 0, ps.key))
        z = binomial_z(float(th.sum()), float(ps.counts.sum()), p)
        self.assertLess(abs(z), 5)


if __name__ == "__main__":
    unittest.main()
