"""Pipeline tests on the real data.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pydicom  # noqa: E402

import pipeline as pl  # noqa: E402
from spect_io import ProjectionSet  # noqa: E402
from thinning import spawn_rng, thin_frames  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
HAVE = (DATA / "IMG-0002-00001.dcm").exists()


@unittest.skipUnless(HAVE, "real SPECT data not available")
class StudyExport(unittest.TestCase):
    def test_dicom_only_study_matches_direct_thinning(self):
        sets = [ProjectionSet(DATA / f"IMG-000{i}-00001.dcm") for i in (3, 4)]  # the two low-count beds: fast to load
        with tempfile.TemporaryDirectory() as td:
            res = pl.run_study(sets, [50.0, 10.0], 2, 777, [0, 1, 2, 3], td, write_dicom=True, plan=None)
            self.assertFalse(res["cancelled"], res["message"])
            folders = sorted(p.name for p in Path(td).glob("thin_*"))
            self.assertEqual(folders, ["thin_10pct_0.80s_r01", "thin_10pct_0.80s_r02",
                                       "thin_50pct_4.00s_r01", "thin_50pct_4.00s_r02"])
            out = pydicom.dcmread(Path(td) / "thin_50pct_4.00s_r02" / "IMG-0003-00001.dcm")
            expect = thin_frames(sets[0].counts, 0.5, spawn_rng(777, 0.5, 1, sets[0].key), sets[0].frame_mask([0, 1, 2, 3]))
            np.testing.assert_array_equal(out.pixel_array, expect)
            self.assertEqual(out.RotationInformationSequence[0].ActualFrameDuration, 4000)
            self.assertTrue(list(Path(td).glob("thinning_manifest_*.json")))

    def test_cancel_stops_cleanly(self):
        sets = [ProjectionSet(DATA / "IMG-0004-00001.dcm")]
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] > 1

        with tempfile.TemporaryDirectory() as td:
            res = pl.run_study(sets, [50.0, 25.0], 3, 1, [0], td, write_dicom=True, plan=None, cancel=cancel)
            self.assertTrue(res["cancelled"])
            self.assertIn("Cancelled", res["message"])


if __name__ == "__main__":
    unittest.main()
