"""Reset for the next patient in both tools.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt6 import QtWidgets  # noqa: E402

import angle_gui  # noqa: E402
import gui  # noqa: E402

DATA = Path(os.environ.get("SPECT_TEST_DIR", str(Path(__file__).resolve().parent.parent / "SourceTest" / "SOURCE_TEST SOURCETEST" / "2025-04-03 152823")))
ONE = DATA / "IMG-0002-00001.dcm"
HAVE = ONE.exists()


class _Set:
    def __init__(self, uid):
        self.header = {"StudyInstanceUID": uid}


class TestOtherStudy(unittest.TestCase):
    def test_only_a_wholly_different_study_counts(self):
        a, b, blank = _Set("1.2.3"), _Set("1.2.4"), _Set("")
        self.assertTrue(gui.other_study([a], [b]))
        self.assertFalse(gui.other_study([a], [a]))
        self.assertFalse(gui.other_study([a], [a, b]))        # shares a study with the loaded data
        self.assertFalse(gui.other_study([], [b]))            # nothing loaded yet
        self.assertFalse(gui.other_study([a], []))
        self.assertFalse(gui.other_study([a], [blank]))       # no study UID in the file: cannot tell


@unittest.skipUnless(HAVE, "real projection data not available")
class TestResetOnData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _angle(self):
        w = angle_gui.AngleWindow()
        last = w.settings.value("last_dir", "")
        self.addCleanup(lambda: (w.settings.setValue("last_dir", last), w.close()))
        return w

    def test_angle_tool_new_patient(self):
        w = self._angle()
        w.add_paths([str(DATA)])
        n = len(w.sets)
        self.assertGreaterEqual(n, 1)
        self.assertTrue(w.ctx.ct_files)
        w.add_paths([str(DATA)])                               # the same files again are not added twice
        self.assertEqual(len(w.sets), n)

        w.rows_chk.setChecked(True)
        w.r0_spin.setValue(30)
        w._dt_impact = {"tau": 0.55, "rows": [], "note": ""}
        self.assertTrue(w._stats_cache)
        self.assertTrue(w.new_patient(confirm=False))
        self.assertEqual((len(w.sets), w.bed_combo.count(), w.cur()), (0, 0, None))
        self.assertFalse(w.ctx.ct_files)
        self.assertEqual((w.ct_lbl.text(), w.ct_for, w.data_lbl.text()), ("CT: none", "", ""))
        self.assertEqual((w.state, w.eval_res, w.sug_res, w._dt_impact), (None, None, None, None))
        self.assertEqual((w._stats_cache, w._sel_store, w.sel_list), ({}, {}, []))
        self.assertFalse(w.rows_chk.isChecked())
        self.assertEqual(w.r0_spin.value(), 0)
        self.assertEqual(w.stats_table.rowCount(), 0)

        w.add_paths([str(DATA)])                               # the next patient starts from an empty list
        self.assertEqual((len(w.sets), w.bed_combo.count()), (n, n))
        self.assertTrue(w.ctx.ct_files)

    def test_angle_tool_refuses_while_a_job_runs(self):
        w = self._angle()
        w.add_paths([str(ONE)])
        shown, old = [], QtWidgets.QMessageBox.information
        QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        try:
            w._thread = object()
            self.assertFalse(w.new_patient(confirm=False))
        finally:
            w._thread = None
            QtWidgets.QMessageBox.information = old
        self.assertEqual(len(w.sets), 1)
        self.assertEqual(len(shown), 1)

    def test_angle_tool_asks_about_another_study(self):
        for answer in ("cancel", "add", "new"):
            with self.subTest(answer=answer):
                w = self._angle()
                w.add_paths([str(ONE)])
                first = w.sets[0]
                first.header.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.1"      # pretend it is another patient
                asked = []
                w._ask_other_study = lambda: asked.append(1) or answer
                w.add_paths([str(DATA)])
                self.assertEqual(len(asked), 1)
                if answer == "cancel":
                    self.assertEqual(w.sets, [first])
                elif answer == "add":
                    self.assertGreater(len(w.sets), 1)
                    self.assertIs(w.sets[0], first)
                else:
                    self.assertGreaterEqual(len(w.sets), 1)
                    self.assertNotIn(first, w.sets)
                    self.assertEqual(w.bed_combo.count(), len(w.sets))

    def test_main_tool_new_patient(self):
        w = gui.MainWindow()
        self.addCleanup(w.close)
        w.add_paths([str(DATA)])
        n = len(w.sets)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(w.list.count(), n)
        self.assertTrue(w.ctx.ct_files)
        w.ref_recon[w.sets[0].key] = {"stale": True}
        w.rows_chk.setChecked(True)
        self.assertTrue(w.clear_all(confirm=False))
        self.assertEqual((len(w.sets), w.list.count(), w.cur(), w.thinned), (0, 0, None, None))
        self.assertFalse(w.ctx.ct_files)
        self.assertEqual((w.ref_recon, w.prev_recon, w.study_summary, w.ct_for), ({}, {}, [], None))
        self.assertTrue(w.ct_lbl.text().startswith("CT: none"))
        self.assertFalse(w.rows_chk.isChecked())

        w.add_paths([str(DATA)])
        self.assertEqual((len(w.sets), w.list.count()), (n, n))
        self.assertTrue(w.ctx.ct_files)

        w.clear_all(confirm=False)
        w.add_paths([str(ONE)])
        old = w.sets[0]
        old.header.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.1"                # pretend it is another patient
        w._ask_other_study = lambda: "new"
        w.add_paths([str(DATA)])                               # another study, answer "new": only the new files stay
        self.assertNotIn(old, w.sets)
        self.assertGreaterEqual(len(w.sets), 1)
        self.assertEqual(w.list.count(), len(w.sets))


if __name__ == "__main__":
    unittest.main()
