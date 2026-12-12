"""Projection-angle information explorer (stand-alone window; shares the reader, projector and OSEM with the thinning tool).

    python angles_main.py [projection.dcm ...]
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402

import angle_info as ai  # noqa: E402
import ct as ctmod  # noqa: E402
from angle_sel_gui import SelectionMixin, _spin  # noqa: E402
from angle_stats_gui import StatsMixin  # noqa: E402
from angle_study_gui import StudyMixin  # noqa: E402
from angle_sug_gui import SuggestMixin  # noqa: E402
import pipeline as pl  # noqa: E402
from gui import JobWorker, PlotPanel, ask_other_study, other_study  # noqa: E402
from gui_structs import StructuresMixin, describe_cfg, write_organ_csv  # noqa: E402
from recon import ReconConfig  # noqa: E402
from spect_io import NotProjectionData, ProjectionSet, scan_for_projections  # noqa: E402

APP = "SPECT Projection-Angle Information"
COLORS = {"uniform": "tab:gray", "proportional": "tab:blue", "crb_optimal": "tab:red", "sparse_even": "tab:green",
          "sparse_greedy": "tab:purple"}


class AngleWindow(SuggestMixin, SelectionMixin, StatsMixin, StudyMixin, StructuresMixin, QtWidgets.QMainWindow):
    TITLE = APP

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1500, 950)
        self.settings = QtCore.QSettings("PoissonThinning", "AngleInfo")
        self.sets: list[ProjectionSet] = []
        self.ctx = pl.ReconContext(None)
        self.ct_for = ""
        self.state: dict | None = None        # reference recon + info for the current bed
        self.designs: list[ai.Design] = []
        self.eval_res: dict | None = None
        self._thread = None
        self._worker = None
        self._job_done = None
        self._init_selection_state()
        self._init_suggest_state()
        self._init_stats_state()

        split = QtWidgets.QSplitter()
        self.setCentralWidget(split)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(self._build_data_group())
        lv.addWidget(self._build_model_group())
        self.modes = QtWidgets.QTabWidget()
        self.modes.addTab(self._build_selection_group(), "3. Angle selection")
        sw = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(sw)
        sl.addWidget(self._build_suggest_group())
        sl.addStretch(1)
        self.modes.addTab(sw, "4. Suggest stops")
        dw = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(dw)
        dl.addWidget(self._build_design_group())
        dl.addWidget(self._build_eval_group())
        dl.addStretch(1)
        self.modes.addTab(dw, "Dwell time per angle (thinning)")
        lv.addWidget(self.modes)
        lv.addWidget(self._build_job_bar())
        save = QtWidgets.QPushButton("Save results (CSV)...")
        save.clicked.connect(self.save_results)
        lv.addWidget(save)
        save_vol = QtWidgets.QPushButton("Save reconstructed volumes (DICOM / NumPy)...")
        save_vol.setToolTip("Writes the reconstructed images of the selections you tick (and the all-stops reference) to "
                            "files that open in a DICOM viewer or in Python.")
        save_vol.clicked.connect(self.save_selection_volumes)
        lv.addWidget(save_vol)
        study = QtWidgets.QPushButton("Batch protocol study (times x stops)...")
        study.setToolTip("Runs a chosen mix of seconds per stop and numbers of stops on all loaded beds, compares each "
                         "whole-body reconstruction with the full scan, and writes tables, figures and a report.")
        study.clicked.connect(self.open_study_dialog)
        lv.addWidget(study)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(540)
        split.addWidget(scroll)

        self.tabs = QtWidgets.QTabWidget()
        self.tab_info, self.tab_sel, self.tab_img = (self._build_info_tab(), self._build_selection_tab(),
                                                     self._build_selection_image_tab())
        self.tab_eval = self._build_eval_tab()
        self.tab_sug = self._build_suggest_tab()
        self.tabs.addTab(self.tab_info, "Information by angle")
        self.tabs.addTab(self._build_ref_tab(), "Reference + target")
        self.tabs.addTab(self.tab_sel, "Angle selections")
        self.tabs.addTab(self.tab_img, "Selection images")
        self.tabs.addTab(self.tab_sug, "Suggested stops")
        self.tabs.addTab(self._build_design_tab(), "Dwell designs")
        self.tabs.addTab(self.tab_eval, "Dwell evaluation")
        self.tabs.addTab(self._build_stats_tab(), "Projection statistics")
        self.tabs.addTab(self._build_help_tab(), "Method")
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        self.setAcceptDrops(True)
        self.statusBar().showMessage("Open a SPECT projection file (multi-frame NM TOMO) to start.")

    # ================================================================== left panel
    def _build_data_group(self):
        g = QtWidgets.QGroupBox("1. Data and reference reconstruction")
        v = QtWidgets.QVBoxLayout(g)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Open files...")
        b1.clicked.connect(self.open_files)
        b2 = QtWidgets.QPushButton("Open folder...")
        b2.clicked.connect(self.open_folder)
        b3 = QtWidgets.QPushButton("New patient (clear all)")
        b3.setToolTip("Clears the loaded beds, the CT and every result, ready for the next patient. Settings are kept.")
        b3.clicked.connect(lambda _checked=False: self.new_patient())
        row.addWidget(b1)
        row.addWidget(b2)
        row.addWidget(b3)
        v.addLayout(row)
        self.bed_combo = QtWidgets.QComboBox()
        self.bed_combo.currentIndexChanged.connect(self.on_bed_changed)
        v.addWidget(self.bed_combo)
        self.data_lbl = QtWidgets.QLabel("")
        self.data_lbl.setWordWrap(True)
        v.addWidget(self.data_lbl)
        crow = QtWidgets.QHBoxLayout()
        self.ct_lbl = QtWidgets.QLabel("CT: none")
        self.ct_lbl.setWordWrap(True)
        cb = QtWidgets.QPushButton("Select CT folder...")
        cb.clicked.connect(self.choose_ct)
        crow.addWidget(self.ct_lbl, 1)
        crow.addWidget(cb)
        v.addLayout(crow)
        v.addLayout(self._build_struct_row())

        form = QtWidgets.QFormLayout()
        corr = QtWidgets.QHBoxLayout()
        self.ac_chk, self.sc_chk, self.psf_chk = (QtWidgets.QCheckBox(t) for t in ("CT attenuation", "DEW scatter",
                                                                                  "Resolution recovery"))
        for c in (self.ac_chk, self.sc_chk, self.psf_chk):
            c.setChecked(True)
            corr.addWidget(c)
        form.addRow(corr)
        osr = QtWidgets.QHBoxLayout()
        self.it_spin = _spin(1, 100, 6)
        self.sub_spin = _spin(1, 48, 8)
        osr.addWidget(self.it_spin)
        osr.addWidget(QtWidgets.QLabel("iterations x"))
        osr.addWidget(self.sub_spin)
        osr.addWidget(QtWidgets.QLabel("subsets"))
        form.addRow("OSEM", osr)
        self.filt_spin = _spin(0, 30, 4.0, 0.5, 1, " mm", "Gaussian post-filter FWHM, used for every reconstruction here.")
        form.addRow("Post-filter", self.filt_spin)
        self.sck_spin = _spin(0.0, 2.0, 0.5, 0.05, 2, "", "Scatter in the photopeak window = k x (photopeak width / scatter-window width) x lower-window counts. 0.5 is the standard triple-energy-window formula with an empty upper window. 1.0 (the value used here before December 2026) subtracts twice that and wipes out low activity next to hot organs such as the bladder.")
        form.addRow("Scatter multiplier k", self.sck_spin)
        rr = QtWidgets.QHBoxLayout()
        self.rows_chk = QtWidgets.QCheckBox("Limit rows")
        self.rows_chk.setToolTip("Reconstruct only detector rows [first, last). Strongly recommended: the evaluation runs "
                                 "many reconstructions. Keep about 10 rows of margin around the target.")
        self.r0_spin = _spin(0, 4096, 0)
        self.r1_spin = _spin(0, 4096, 128)
        rr.addWidget(self.rows_chk)
        rr.addWidget(self.r0_spin)
        rr.addWidget(QtWidgets.QLabel("to"))
        rr.addWidget(self.r1_spin)
        crop = QtWidgets.QPushButton("Crop to target")
        crop.clicked.connect(self.crop_to_target)
        rr.addWidget(crop)
        form.addRow("Rows", rr)
        self.voi_spin = _spin(5, 95, 40, 5, None, " % of max", "Target VOI: threshold on the reference reconstruction "
                              "(largest connected part).")
        form.addRow("Target VOI", self.voi_spin)
        v.addLayout(form)
        self.ref_btn = QtWidgets.QPushButton("Reconstruct reference + compute information")
        self.ref_btn.clicked.connect(self.run_reference)
        v.addWidget(self.ref_btn)
        return g

    def _build_model_group(self):
        g = QtWidgets.QGroupBox("2. Information model")
        form = QtWidgets.QFormLayout(g)
        self.resolved_chk = QtWidgets.QCheckBox("Resolve the target (8 parts + 8 shell sectors)")
        self.resolved_chk.setChecked(True)
        self.resolved_chk.setToolTip(
            "On: the bound also requires the data to determine how activity is distributed in and around the target, which "
            "needs many directions.\nOff: the target is one region of known shape; the bound then simply favours the nearest, "
            "least attenuated views, and designs from it bunch onto one arc (which biases OSEM, see the Method tab).")
        form.addRow(self.resolved_chk)
        self.sector_spin = _spin(0, 16, 4, tip="Other activity is split into this many transverse sectors around the "
                                               "target (nuisance parameters).")
        form.addRow("Body sectors", self.sector_spin)
        self.shell_spin = _spin(0, 50, 10.0, 1, 1, " mm", "Width of the shell around the target (spill-in/out nuisance). "
                                                          "0 = no shell.")
        form.addRow("Shell", self.shell_spin)
        self.info_btn = QtWidgets.QPushButton("Recompute information (keeps the reference)")
        self.info_btn.clicked.connect(self.run_info)
        form.addRow(self.info_btn)
        return g

    def _build_design_group(self):
        g = QtWidgets.QGroupBox("Dwell designs (same total time)")
        form = QtWidgets.QFormLayout(g)
        self.budget_spin = _spin(0.05, 100, 2.0, 0.25, 2, " s / stop", "Average dwell per gantry stop for every design.")
        self.pmin_spin = _spin(0.0, 100, 1.0, 0.25, 2, " s", "Shortest dwell at any stop (not used by the fewer-stops "
                                                             "designs). A floor keeps every angle sampled.")
        self.pmax_spin = _spin(0.05, 100, 4.0, 0.25, 2, " s", "Longest dwell at any stop. Thinning cannot add counts, so it "
                                                              "is at most the acquired dwell; the evaluation needs <= half.")
        form.addRow("Average dwell", self.budget_spin)
        form.addRow("Min dwell", self.pmin_spin)
        form.addRow("Max dwell", self.pmax_spin)
        self.budget_lbl = QtWidgets.QLabel("")
        self.budget_lbl.setWordWrap(True)
        form.addRow(self.budget_lbl)
        self.gamma_spin = _spin(0.1, 3.0, 1.0, 0.1, 2, tip="Proportional design: dwell ~ information^gamma.")
        form.addRow("Proportional gamma", self.gamma_spin)
        self.keep_spin = _spin(2, 512, 24, tip="Fewer-stops designs: number of stops acquired.")
        form.addRow("Fewer stops: keep", self.keep_spin)
        self.meth_chks = {}
        mw = QtWidgets.QWidget()
        ml = QtWidgets.QGridLayout(mw)
        ml.setContentsMargins(0, 0, 0, 0)
        for i, (k, lab) in enumerate(ai.METHOD_LABELS.items()):
            c = QtWidgets.QCheckBox(lab)
            c.setChecked(True)
            c.toggled.connect(lambda _b: self.update_designs())
            ml.addWidget(c, i // 2, i % 2)
            self.meth_chks[k] = c
        form.addRow(mw)
        for s in (self.budget_spin, self.pmin_spin, self.pmax_spin, self.gamma_spin, self.keep_spin):
            s.valueChanged.connect(lambda _x: self.update_designs())
        return g

    def _build_eval_group(self):
        g = QtWidgets.QGroupBox("Evaluate by thinning + OSEM")
        form = QtWidgets.QFormLayout(g)
        self.pairs_spin = _spin(0, 100, 5, tip="Pairs of independent thinned scans per design (2 reconstructions each). "
                                               "0 = noise-free check only.")
        form.addRow("Independent pairs", self.pairs_spin)
        self.seed_spin = _spin(0, 2 ** 31 - 1, 12345)
        form.addRow("Seed", self.seed_spin)
        self.pilot_spin = _spin(0.0, 100, 0.0, 0.25, 2, " s / stop",
                                "0 = 'oracle': designs come from the full-data reference.\n>0 = adaptive acquisition: every "
                                "simulated scan starts with a uniform pilot of this dwell, the design is computed from the "
                                "pilot reconstruction alone, and the rest of the budget is then acquired by that design.")
        form.addRow("Pilot scan", self.pilot_spin)
        self.nf_chk = QtWidgets.QCheckBox("Noise-free check (reconstruct each design's expected data once)")
        self.nf_chk.setChecked(True)
        self.nf_chk.setToolTip("Separates systematic bias caused by the design itself from noise.")
        form.addRow(self.nf_chk)
        self.eval_btn = QtWidgets.QPushButton("Evaluate designs")
        self.eval_btn.clicked.connect(self.run_eval)
        form.addRow(self.eval_btn)
        self.eval_est = QtWidgets.QLabel("")
        self.eval_est.setWordWrap(True)
        form.addRow(self.eval_est)
        for s in (self.pairs_spin, self.pilot_spin):
            s.valueChanged.connect(lambda _x: self._update_eval_estimate())
        self.nf_chk.toggled.connect(lambda _b: self._update_eval_estimate())
        return g

    def _build_job_bar(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_job)
        self.job_lbl = QtWidgets.QLabel("")
        self.job_lbl.setWordWrap(True)
        h.addWidget(self.progress, 1)
        h.addWidget(self.cancel_btn)
        v = QtWidgets.QVBoxLayout()
        box = QtWidgets.QWidget()
        box.setLayout(v)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(w)
        v.addWidget(self.job_lbl)
        return box

    # ================================================================== tabs
    def _build_info_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.info_plot = PlotPanel()
        fig = self.info_plot.fig
        self.ax_polar = fig.add_subplot(2, 2, 1, projection="polar")
        self.ax_loss = fig.add_subplot(2, 2, 2)
        self.ax_geom = fig.add_subplot(2, 2, 3)
        self.ax_counts = fig.add_subplot(2, 2, 4)
        v.addWidget(self.info_plot, 1)
        self.info_lbl = QtWidgets.QLabel("Reconstruct the reference to compute the information carried by each angle.")
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.info_lbl)
        return w

    def _build_ref_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.ref_plot = PlotPanel()
        self.ref_axes = self.ref_plot.fig.subplots(1, 3)
        v.addWidget(self.ref_plot, 1)
        return w

    def _build_design_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.des_plot = PlotPanel()
        fig = self.des_plot.fig
        gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1])
        self.ax_dwell = fig.add_subplot(gs[:, 0])
        self.ax_crb = fig.add_subplot(gs[0, 1])
        self.ax_dpolar = fig.add_subplot(gs[1, 1], projection="polar")
        v.addWidget(self.des_plot, 1)
        self.des_table = QtWidgets.QTableWidget(0, 7)
        self.des_table.setHorizontalHeaderLabels(["Design", "Stops used", "Dwell min-max (s)", "Bound on VOI SD %",
                                                  "vs uniform", "Equivalent uniform time", "Note"])
        self.des_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.des_table.setMaximumHeight(190)
        self.des_table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.des_table)
        return w

    def _build_eval_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.ev_plot = PlotPanel()
        self.ax_ev, self.ax_ev2 = self.ev_plot.fig.subplots(1, 2)
        v.addWidget(self.ev_plot, 1)
        self.ev_lbl = QtWidgets.QLabel("Run 'Evaluate designs' to measure each design with independent thinned scans.")
        self.ev_lbl.setWordWrap(True)
        v.addWidget(self.ev_lbl)
        self.ev_table = QtWidgets.QTableWidget(0, 8)
        self.ev_table.setHorizontalHeaderLabels(["Design", "Scans", "Bias %", "Noise-free bias %", "SD %", "Total error %",
                                                 "Bound %", "Voxel NRMSE %"])
        self.ev_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ev_table.setMaximumHeight(200)
        v.addWidget(self.ev_table)
        return w

    def _build_help_tab(self):
        t = QtWidgets.QTextBrowser()
        t.setOpenExternalLinks(False)
        t.setHtml(HELP_HTML)
        return t

    # ================================================================== loading
    def dragEnterEvent(self, e: QtGui.QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QtGui.QDropEvent):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def _start_dir(self) -> str:
        return str(self.settings.value("last_dir", str(Path.home())))

    def open_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "SPECT projection files", self._start_dir(),
                                                          "DICOM (*.dcm *.DCM *.ima *.IMA);;All files (*)")
        if files:
            self.add_paths(files)

    def open_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with SPECT projections", self._start_dir())
        if d:
            self.add_paths([d])

    def add_paths(self, paths):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            found, skipped = scan_for_projections([Path(p) for p in paths])
            new: list[ProjectionSet] = []
            for f in found:
                if any(ps.path == f for ps in self.sets):
                    continue
                try:
                    new.append(ProjectionSet(f))
                except (NotProjectionData, Exception) as exc:  # noqa: BLE001
                    skipped.append((f, str(exc)))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if other_study(self.sets, new):                       # the next patient: do not mix it with the loaded one
            ans = self._ask_other_study()
            if ans == "cancel" or (ans == "new" and not self.new_patient(confirm=False)):
                self.statusBar().showMessage("Nothing loaded.")
                return
        self.sets.extend(new)
        added = len(new)
        if paths:
            p0 = Path(paths[0])
            self.settings.setValue("last_dir", str(p0 if p0.is_dir() else p0.parent))
        self.bed_combo.blockSignals(True)
        self.bed_combo.clear()
        self.bed_combo.addItems([ps.name for ps in self.sets])
        self.bed_combo.blockSignals(False)
        if self.sets:
            self.bed_combo.setCurrentIndex(len(self.sets) - added if added else 0)
            self.on_bed_changed(self.bed_combo.currentIndex())
        if not self.ctx.ct_files and self.sets:
            groups = ctmod.find_ct_series(sorted({ps.path.parent for ps in self.sets}))
            if groups:
                self._set_ct(groups)
        self._draw_stats()
        self.statusBar().showMessage(f"Loaded {added} projection set(s)" + (f", skipped {len(skipped)} file(s)" if skipped else ""))

    def _ask_other_study(self) -> str:
        return ask_other_study(self, APP)

    def new_patient(self, confirm: bool = True) -> bool:
        """Forget the loaded beds, the CT and every result, ready for the next patient.  Settings are kept, except the
        row crop, which was chosen on the previous patient's image."""
        if self._thread is not None:
            QtWidgets.QMessageBox.information(self, APP, "A job is running. Cancel it or wait for it to finish first.")
            return False
        results = (self.state is not None or self.eval_res is not None or self.sug_res is not None
                   or bool(self._sel_store) or self._dt_impact is not None)
        if confirm and results:
            ans = QtWidgets.QMessageBox.question(
                self, APP, "Clear the loaded beds, the CT and all results, to start the next patient?\n\n"
                "Results that were not saved are lost. Settings are kept.")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        self._sel_timer.stop()
        self.sets = []
        self.ctx.close()
        self.ctx = pl.ReconContext(None)
        self.ct_for = ""
        self.ct_lbl.setText("CT: none")
        self._update_struct_label()
        self.bed_combo.blockSignals(True)
        self.bed_combo.clear()
        self.bed_combo.blockSignals(False)
        self.data_lbl.setText("")
        self.rows_chk.setChecked(False)
        self.r0_spin.setValue(0)
        self._stats_cache, self._dt_impact = {}, None
        self.on_bed_changed(-1)                 # drops the reference, designs, selections and suggestions
        self._redraw_all()
        self._draw_stats()
        self.progress.setVisible(False)
        self.job_lbl.setText("")
        self.statusBar().showMessage("Cleared. Open the next patient's projection files.")
        return True

    def cur(self) -> ProjectionSet | None:
        i = self.bed_combo.currentIndex()
        return self.sets[i] if 0 <= i < len(self.sets) else None

    def on_bed_changed(self, _i):
        ps = self.cur()
        self.state, self.designs, self.eval_res = None, [], None
        self.reset_suggestions()
        self.reset_selections()
        if ps is None:
            return
        t = ps.frame_duration_ms / 1000.0 if ps.frame_duration_ms else None
        self.data_lbl.setText(f"{ps.n_det} head(s) x {ps.n_view} stops, {ps.rows}x{ps.cols} at "
                              f"{float(ps.header.PixelSpacing[0]):.2f} mm, {ps.n_win} energy window(s); acquired dwell "
                              + (f"{t:.2f} s per stop." if t else "unknown."))
        if t:
            self.sel_dwell.setMaximum(t)
            self.sel_dwell.setValue(t)
            self.sug_dwell.setValue(t)
            self.budget_spin.setValue(min(self.budget_spin.value(), t / 2))
            self.pmax_spin.setValue(t / 2)
        self.r1_spin.setValue(ps.rows)
        self._redraw_all()

    def choose_ct(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with the CT series", self._start_dir())
        if d:
            groups = ctmod.find_ct_series([d])
            if not groups:
                QtWidgets.QMessageBox.information(self, APP, "No CT series found in that folder.")
                return
            self._set_ct(groups)

    def _set_ct(self, groups):
        import pydicom
        files = max(groups.values(), key=len)
        h = pydicom.dcmread(files[0], stop_before_pixels=True)
        self.ctx.close()
        self.ctx = pl.ReconContext(sorted(files))
        self.ct_for = str(h.get("FrameOfReferenceUID", ""))
        self.ct_lbl.setText(f"CT: {str(h.get('SeriesDescription', '?')).strip()} ({len(files)} slices)")
        self._after_ct_changed()

    def save_organs_csv(self, folder: Path, stamp: str) -> str | None:
        """Organ statistics of the all-stops reference and of every reconstructed selection of this bed."""
        ps = self.cur()
        if ps is None or self.state is None or self.ctx.structures is None:
            return None
        import rtstruct
        st = self.state
        masks = {k: m for k, m in self.ctx.organ_masks(ps, st["rows"]).items() if m.shape == st["ref"].shape}
        if not masks:
            return None
        cores = {k: rtstruct.core(m) for k, m in masks.items()}
        vox_ml = (float(ps.header.PixelSpacing[0]) / 10.0) ** 3
        runs = []
        for r in self._sel_rows():
            if not r["done"] or r.get("vol") is None or r["vol"].shape != st["ref"].shape:
                continue
            ref = None if r["kind"] == "all" else st["ref"]
            runs.append({"run": len(runs) + 1, "bed": ps.name,
                         "image": f"{r['name']} ({r['n']} stops x {r['dwell_s']:.2f} s)", "settings": describe_cfg(st["cfg"]),
                         "unit": "counts per view per voxel",
                         "rows": rtstruct.organ_stats(r["vol"], masks, vox_ml, ref, cores)})
        if not runs:
            return None
        name = f"angle_organs_{stamp}.csv"
        write_organ_csv(folder / name, runs)
        return name

    # ================================================================== settings
    def _cfg(self) -> ReconConfig:
        rows = (self.r0_spin.value(), self.r1_spin.value()) if self.rows_chk.isChecked() else None
        return ReconConfig(iterations=self.it_spin.value(), subsets=self.sub_spin.value(),
                           attenuation=self.ac_chk.isChecked(), scatter=self.sc_chk.isChecked(), psf=self.psf_chk.isChecked(),
                           postfilter_fwhm=self.filt_spin.value(), scatter_k=self.sck_spin.value(), rows=rows)

    def _acq_s(self) -> float:
        ps = self.cur()
        return ps.frame_duration_ms / 1000.0 if ps is not None and ps.frame_duration_ms else 1.0

    def _eval_settings(self) -> ai.EvalSettings:
        t0 = self._acq_s()
        return ai.EvalSettings(budget=self.budget_spin.value() / t0, p_min=self.pmin_spin.value() / t0,
                               p_max=self.pmax_spin.value() / t0, n_pairs=self.pairs_spin.value(),
                               seed=self.seed_spin.value(), pilot=self.pilot_spin.value() / t0,
                               voi_frac=self.voi_spin.value() / 100.0, gamma=self.gamma_spin.value(),
                               keep=self.keep_spin.value(),
                               methods=tuple(k for k, c in self.meth_chks.items() if c.isChecked()),
                               n_sectors=self.sector_spin.value(), shell_mm=self.shell_spin.value(),
                               resolved=self.resolved_chk.isChecked(), noise_free_check=self.nf_chk.isChecked())

    def _check_ready(self, ps) -> bool:
        if self.ac_chk.isChecked():
            if not self.ctx.ct_files:
                QtWidgets.QMessageBox.warning(self, APP, "CT attenuation is ticked but no CT is loaded.")
                return False
            if self.ct_for and str(ps.header.get("FrameOfReferenceUID", "")) != self.ct_for:
                ans = QtWidgets.QMessageBox.question(self, APP, "CT and SPECT have different Frames of Reference. Continue?")
                if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                    return False
        return True

    # ================================================================== jobs
    def start_job(self, fn, on_done, status):
        if self._thread is not None:
            return
        self._worker = JobWorker(fn)
        self._thread = QtCore.QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.log.connect(self.job_lbl.setText)
        self._worker.finished.connect(self._on_finished)
        self._job_done = on_done
        self.progress.setRange(0, 0)
        self.job_lbl.setText(status)
        self._set_busy(True)
        self._thread.start()

    def cancel_job(self):
        if self._worker is not None:
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.job_lbl.setText("Cancelling after the current step ...")

    def _set_busy(self, busy):
        for b in (self.ref_btn, self.info_btn, self.eval_btn, self.sel_btn, self.sug_btn, self.sug_confirm_btn):
            b.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)

    def _on_progress(self, d, t, m):
        self.progress.setRange(0, max(t, 1))
        self.progress.setValue(d)
        if m:
            self.job_lbl.setText(f"{d}/{t}  {m}")

    def _on_finished(self, result, message, failed):
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self._set_busy(False)
        cb, self._job_done = self._job_done, None
        if failed:
            self.job_lbl.setText(message)
            self.statusBar().showMessage(message)
            return
        cb(result)

    # ================================================================== actions
    def run_reference(self):
        ps = self.cur()
        if ps is None or not self._check_ready(ps):
            return
        cfg = self._cfg()
        st = self._eval_settings()
        ctx = self.ctx

        def job(progress, log, cancel):
            system = ctx.system(ps, cfg, log=log)
            t0 = time.time()                      # OSEM only: the time estimates for further reconstructions use it
            log("Reference reconstruction ...")
            ref = ai.osem_weighted(system, ps.counts, np.ones(system.n_views, np.float32), cancel=cancel,
                                   progress=lambda d, t: progress(d, t + 1, f"OSEM update {d}/{t}"))
            t_rec = time.time() - t0
            target = ai.target_from_threshold(ref, st.voi_frac)
            log("Information per view ...")
            info = ai.compute_info(system, ps, ps.counts, ref, target, st.n_sectors, st.shell_mm,
                                   resolved=st.resolved, cancel=cancel)
            return {"key": ps.key, "ref": ref, "target": target, "info": info, "rows": (system.r0, system.r1),
                    "recon_s": t_rec, "cfg": cfg, "voi_frac": st.voi_frac}

        def done(res):
            self.state = res
            self.eval_res = None
            self.job_lbl.setText(f"Reference in {res['recon_s']:.0f} s; rows {res['rows'][0]}-{res['rows'][1]}; "
                                 f"target {int(res['target'].sum())} voxels.")
            self.update_designs()
            self.reset_suggestions()
            self.reset_selections()
            self._redraw_all()
            self.tabs.setCurrentWidget(self.tab_info)

        self.start_job(job, done, "Reconstructing reference ...")

    def run_info(self):
        ps = self.cur()
        if ps is None or self.state is None:
            QtWidgets.QMessageBox.information(self, APP, "Reconstruct the reference first.")
            return
        st = self._eval_settings()
        cfg, ref = self.state["cfg"], self.state["ref"]
        ctx = self.ctx

        def job(progress, log, cancel):
            system = ctx.system(ps, cfg, log=log)
            target = ai.target_from_threshold(ref, st.voi_frac)
            info = ai.compute_info(system, ps, ps.counts, ref, target, st.n_sectors, st.shell_mm, resolved=st.resolved,
                                   progress=lambda d, t: progress(d, t, "forward projections"), cancel=cancel)
            return {**self.state, "target": target, "info": info, "voi_frac": st.voi_frac}

        def done(res):
            self.state = res
            self.eval_res = None
            self.update_designs()
            self.reset_suggestions()
            self.reset_selections()
            self._redraw_all()

        self.start_job(job, done, "Computing information ...")

    def crop_to_target(self):
        if self.state is None:
            QtWidgets.QMessageBox.information(self, APP, "Reconstruct the reference first.")
            return
        z = np.flatnonzero(self.state["target"].any(axis=(1, 2)))
        r0 = self.state["rows"][0]
        self.rows_chk.setChecked(True)
        self.r0_spin.setValue(max(r0 + int(z.min()) - 10, 0))
        self.r1_spin.setValue(min(r0 + int(z.max()) + 11, self.cur().rows))
        self.job_lbl.setText("Rows set around the target; re-run the reference so everything uses them.")

    def update_designs(self):
        t0 = self._acq_s()
        b, lo, hi = self.budget_spin.value(), self.pmin_spin.value(), self.pmax_spin.value()
        ps = self.cur()
        txt = f"Average {b:.2f} s/stop = {100 * b / t0:.0f}% of the acquired {t0:.2f} s"
        if ps is not None:
            txt += f"; total {b * ps.n_view / 60:.1f} min for {ps.n_view} stops."
        if hi > t0 / 2 + 1e-9:
            txt += "  Max dwell above half the acquired dwell: evaluation is not possible (no independent pairs)."
        if not (lo <= b <= hi):
            txt += "  Average must lie between min and max."
        self.budget_lbl.setText(txt)
        self.designs = []
        if self.state is not None:
            st = self._eval_settings()
            info = self.state["info"]
            for m in st.methods:
                try:
                    self.designs.append(ai.make_design(m, info, st))
                except ValueError as exc:
                    self.designs.append(ai.Design(ai.METHOD_LABELS[m], np.full(info.n_stops, np.nan), f"not possible: {exc}"))
                self.designs[-1].method = m
        self._draw_designs()
        self._update_eval_estimate()

    def _update_eval_estimate(self):
        if self.state is None:
            self.eval_est.setText("")
            return
        st = self._eval_settings()
        n_rec = st.n_pairs * 2 * len(st.methods) + (len(st.methods) if st.noise_free_check else 0) \
            + (2 * st.n_pairs if st.pilot > 0 else 0)
        per = self.state["recon_s"]
        self.eval_est.setText(f"{n_rec} reconstructions, about {n_rec * per / 60:.0f} min at {per:.0f} s each"
                              + (" (plus information for every pilot)" if st.pilot > 0 else "") + ".")

    def run_eval(self):
        ps = self.cur()
        if ps is None or self.state is None:
            QtWidgets.QMessageBox.information(self, APP, "Reconstruct the reference first.")
            return
        st = self._eval_settings()
        if not st.methods:
            QtWidgets.QMessageBox.information(self, APP, "Tick at least one design.")
            return
        if st.p_max > 0.5 + 1e-9:
            QtWidgets.QMessageBox.warning(self, APP, f"Max dwell must be at most half the acquired dwell "
                                          f"({self._acq_s() / 2:.2f} s) so that pairs of independent scans can be drawn.")
            return
        bad = [d for d in self.designs if np.isnan(d.p).any()]
        if bad:
            QtWidgets.QMessageBox.warning(self, APP, "\n".join(f"{d.name}: {d.note}" for d in bad))
            return
        cfg, ref, target, info = self.state["cfg"], self.state["ref"], self.state["target"], self.state["info"]
        ctx = self.ctx

        def job(progress, log, cancel):
            system = ctx.system(ps, cfg, log=log)
            return ai.evaluate(system, ps, ref, target, info, st, progress=progress, cancel=cancel, log=log)

        def done(res):
            self.eval_res = res
            self._draw_eval()
            self.tabs.setCurrentWidget(self.tab_eval)
            self.job_lbl.setText("Evaluation finished.")

        self.start_job(job, done, "Evaluating designs ...")

    def save_results(self):
        if self.state is None:
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the CSV files", self._start_dir())
        if not d:
            return
        info, t0 = self.state["info"], self._acq_s()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        loss = info.loss_without_stop()
        ti = info.target_info_view()
        with open(Path(d) / f"angle_info_{stamp}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            nd = info.angle_deg.shape[1]
            w.writerow(["stop"] + [f"head{h + 1}_angle_deg" for h in range(nd)] + [f"head{h + 1}_target_info" for h in range(nd)]
                       + [f"head{h + 1}_target_dist_mm" for h in range(nd)] + [f"head{h + 1}_photopeak_counts" for h in range(nd)]
                       + ["stop_target_info", "bound_increase_without_stop_pct"]
                       + [f"dwell_s_{dd.name}" for dd in self.designs])
            for s in range(info.n_stops):
                w.writerow([s + 1] + list(np.round(info.angle_deg[s], 2)) + list(ti[s]) + list(np.round(info.target_dist_mm[s], 1))
                           + list(info.counts_pp[s]) + [info.target_info_stop()[s], loss[s]]
                           + [dd.p[s] * t0 for dd in self.designs])
        files = [f"angle_info_{stamp}.csv"]
        sel = self.save_selection_csv(Path(d), stamp)
        if sel:
            files.append(sel)
        sug = self.save_suggest_csv(Path(d), stamp)
        if sug:
            files.append(sug)
        files += self.save_stats_csv(Path(d), stamp)
        try:
            org = self.save_organs_csv(Path(d), stamp)
        except Exception as exc:  # noqa: BLE001
            org = None
            self.statusBar().showMessage(f"Organ statistics not saved: {exc}")
        if org:
            files.append(org)
        if self.eval_res:
            with open(Path(d) / f"angle_eval_{stamp}.csv", "w", newline="") as fh:
                rows = self.eval_res["rows"]
                if rows:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            with open(Path(d) / f"angle_eval_summary_{stamp}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["design", "scans", "bias_pct", "noise_free_bias_pct", "sd_pct", "total_error_pct", "bound_pct",
                            "voxel_nrmse_pct"])
                for r in self.eval_res["designs"]:
                    w.writerow([r["design"], r["n_scans"], r["bias_pct"], r["noise_free_bias_pct"], r["sd_pct"],
                                r["total_error_pct"], r["crb_pct"], r["nrmse_pct"]])
            files += [f"angle_eval_{stamp}.csv", f"angle_eval_summary_{stamp}.csv"]
        self.job_lbl.setText("Saved " + ", ".join(files) + f" in {d}")

    # ================================================================== drawing
    def _redraw_all(self):
        self._draw_info()
        self._draw_ref()
        self._draw_designs()
        self._draw_eval()
        self._draw_selections()

    def _draw_info(self):
        for a in (self.ax_polar, self.ax_loss, self.ax_geom, self.ax_counts):
            a.clear()
        for a in getattr(self, "_twins", []):
            a.remove()
        self._twins = []
        if self.state is None:
            self.info_plot.canvas.draw_idle()
            return
        info = self.state["info"]
        ti = info.target_info_view()
        nd = ti.shape[1]
        ang = np.radians(info.angle_deg)
        for h in range(nd):
            o = np.argsort(ang[:, h])
            th = np.r_[ang[o, h], ang[o[0], h]]
            self.ax_polar.plot(th, np.r_[ti[o, h], ti[o[0], h]] / ti.max(), label=f"head {h + 1}")
        self.ax_polar.set_title("Target information by gantry angle\n(per head, relative)", fontsize=9)
        self.ax_polar.legend(fontsize=7, loc="lower left")
        self.ax_polar.set_theta_zero_location("N")
        x = np.arange(1, info.n_stops + 1)
        loss = info.loss_without_stop()
        self.ax_loss.bar(x, loss, color="tab:red", alpha=0.7)
        self.ax_loss.set_xlabel(f"gantry stop (head 1 from {info.angle_deg[0, 0]:.0f} to {info.angle_deg[-1, 0]:.0f} deg)")
        self.ax_loss.set_ylabel("% increase of the bound (bars)")
        self.ax_loss.set_title("Cost of skipping one stop (bars) and stop information (line)", fontsize=9)
        ts = info.target_info_stop()
        ax2 = self.ax_loss.twinx()
        ax2.plot(x, ts / ts.mean(), "k.-", lw=1)
        ax2.set_ylabel("target information / mean")
        self._twins.append(ax2)
        for h in range(nd):
            self.ax_geom.plot(x, info.target_dist_mm[:, h], label=f"distance to head {h + 1}")
        self.ax_geom.set_xlabel("gantry stop")
        self.ax_geom.set_ylabel("target centre to collimator (mm)")
        axg = self.ax_geom.twinx()
        self._twins.append(axg)
        for h in range(nd):
            axg.plot(x, 100 * info.target_contrast[:, h], "--", lw=1, label=f"target share head {h + 1}")
        axg.set_ylabel("target share of counts in its footprint (%)")
        self.ax_geom.legend(fontsize=7, loc="upper left")
        axg.legend(fontsize=7, loc="upper right")
        self.ax_geom.set_title("Geometry: distance and target contrast", fontsize=9)
        for h in range(nd):
            self.ax_counts.plot(x, info.counts_pp[:, h] / 1e3, label=f"photopeak head {h + 1}")
            if info.scatter.any():
                self.ax_counts.plot(x, info.scatter[:, h] / 1e3, ":", label=f"scatter est. head {h + 1}")
        self.ax_counts.set_xlabel("gantry stop")
        self.ax_counts.set_ylabel("kcounts per view")
        self.ax_counts.legend(fontsize=7)
        self.ax_counts.set_title("Measured counts per view (reconstructed rows)", fontsize=9)
        for a in (self.ax_loss, self.ax_geom, self.ax_counts):
            a.grid(alpha=0.3)
        self.info_plot.canvas.draw_idle()

        st = self._eval_settings()
        u = info.crb_pct(np.full(info.n_stops, st.budget))
        best, worst = int(np.argmax(ts)), int(np.argmin(ts))
        self.info_lbl.setText(
            f"Regions: {len(info.region_names)} ({'target resolved into parts' if self.resolved_chk.isChecked() else 'single target'}). "
            f"Stop information ranges {ts.min() / ts.mean():.2f}-{ts.max() / ts.mean():.2f} x the mean (most: stop {best + 1}, head 1 at "
            f"{info.angle_deg[best, 0]:.0f} deg; least: stop {worst + 1}, {info.angle_deg[worst, 0]:.0f} deg). "
            f"Heads differ up to {ti.max() / max(ti.min(), 1e-12):.1f}x at a stop (near vs far side). "
            f"Bound on the VOI SD with uniform {self.budget_spin.value():.2f} s/stop: {u:.2f}% "
            f"(full acquired time: {info.crb_pct(np.ones(info.n_stops)):.2f}%). Skipping a single stop costs "
            f"{loss.min():.2f}-{loss.max():.2f}%.")

    def _draw_ref(self):
        for a in self.ref_axes:
            a.clear()
            a.set_xticks([])
            a.set_yticks([])
        if self.state is None:
            self.ref_plot.canvas.draw_idle()
            return
        ref, tg = self.state["ref"], self.state["target"]
        z, y, x = (int(round(c)) for c in np.array(np.nonzero(tg)).mean(axis=1))
        vmax = float(ref.max())
        for a, img, m, t in ((self.ref_axes[0], ref[z], tg[z], f"axial z={z}"),
                             (self.ref_axes[1], ref[:, y, :], tg[:, y, :], f"coronal y={y}"),
                             (self.ref_axes[2], ref[:, :, x], tg[:, :, x], f"sagittal x={x}")):
            a.imshow(img, cmap="gray_r", vmin=0, vmax=vmax, interpolation="nearest")
            if m.any():
                a.contour(m.astype(float), levels=[0.5], colors="red", linewidths=0.9)
            a.set_title(t)
        self.ref_plot.fig.suptitle(f"Reference (100%), target VOI in red: {int(tg.sum())} voxels", fontsize=10)
        self.ref_plot.canvas.draw_idle()

    def _draw_designs(self):
        for a in (self.ax_dwell, self.ax_crb, self.ax_dpolar):
            a.clear()
        self.des_table.setRowCount(0)
        if self.state is None or not self.designs:
            self.des_plot.canvas.draw_idle()
            return
        info, t0 = self.state["info"], self._acq_s()
        x = np.arange(1, info.n_stops + 1)
        u_crb = info.crb_pct(np.full(info.n_stops, self.budget_spin.value() / t0))
        names, crbs, cols = [], [], []
        for d in self.designs:
            col = COLORS.get(getattr(d, "method", ""), None)
            if np.isnan(d.p).any():
                names.append(d.name)
                crbs.append(np.nan)
                cols.append(col)
                self._add_design_row(d, info, t0, u_crb)
                continue
            self.ax_dwell.step(x, d.p * t0, where="mid", label=d.name, color=col, lw=1.5)
            ang = np.radians(info.angle_deg[:, 0])
            o = np.argsort(ang)
            self.ax_dpolar.plot(np.r_[ang[o], ang[o[0]]], np.r_[d.p[o], d.p[o[0]]] * t0, color=col, lw=1)
            names.append(d.name)
            crbs.append(info.crb_pct(d.p))
            cols.append(col)
            self._add_design_row(d, info, t0, u_crb)
        self.ax_dwell.set_xlabel("gantry stop")
        self.ax_dwell.set_ylabel("dwell (s)")
        self.ax_dwell.set_title("Dwell per stop (all designs have the same total time)", fontsize=9)
        self.ax_dwell.legend(fontsize=7)
        self.ax_dwell.grid(alpha=0.3)
        self.ax_crb.barh(range(len(names)), crbs, color=cols)
        self.ax_crb.set_yticks(range(len(names)))
        self.ax_crb.set_yticklabels(names, fontsize=7)
        self.ax_crb.invert_yaxis()
        self.ax_crb.set_xlabel("bound on VOI SD (%)")
        self.ax_crb.set_title("Predicted noise bound", fontsize=9)
        self.ax_dpolar.set_theta_zero_location("N")
        self.ax_dpolar.set_title("dwell by head-1 angle", fontsize=8)
        self.des_plot.canvas.draw_idle()

    def _add_design_row(self, d, info, t0, u_crb):
        i = self.des_table.rowCount()
        self.des_table.insertRow(i)
        if np.isnan(d.p).any():
            vals = [d.name, "-", "-", "-", "-", "-", d.note]
        else:
            c = info.crb_pct(d.p)
            eq = (u_crb / c) ** 2 * self.budget_spin.value() if c > 0 else float("nan")
            used = int((d.p > 1e-9).sum())
            vals = [d.name, f"{used} / {info.n_stops}", f"{d.p[d.p > 1e-9].min() * t0:.2f} - {d.p.max() * t0:.2f}", f"{c:.2f}",
                    f"{100 * (c / u_crb - 1):+.1f}%", f"{eq:.2f} s/stop", d.note]
        for j, s in enumerate(vals):
            self.des_table.setItem(i, j, QtWidgets.QTableWidgetItem(s))

    def _draw_eval(self):
        for a in (self.ax_ev, self.ax_ev2):
            a.clear()
        self.ev_table.setRowCount(0)
        if not self.eval_res:
            self.ev_plot.canvas.draw_idle()
            return
        ds = self.eval_res["designs"]
        names = [r["design"] for r in ds]
        cols = [COLORS.get(r["method"]) for r in ds]
        y = np.arange(len(ds))
        h = 0.27
        self.ax_ev.barh(y - h, [r["bias_pct"] for r in ds], h, color=cols, alpha=0.9, label="bias (noisy scans)")
        self.ax_ev.barh(y, [r["noise_free_bias_pct"] for r in ds], h, color=cols, alpha=0.45, hatch="//",
                        label="bias (noise-free)")
        self.ax_ev.set_yticks(y)
        self.ax_ev.set_yticklabels(names, fontsize=8)
        self.ax_ev.invert_yaxis()
        self.ax_ev.axvline(0, color="k", lw=0.8)
        self.ax_ev.set_xlabel("VOI total vs full-data reference (%)")
        self.ax_ev.set_title("Bias", fontsize=9)
        self.ax_ev.legend(fontsize=7)
        self.ax_ev.grid(alpha=0.3, axis="x")
        self.ax_ev2.barh(y - 0.2, [r["sd_pct"] for r in ds], 0.4, color=cols, label="measured SD (independent pairs)")
        self.ax_ev2.plot([r["crb_pct"] for r in ds], y + 0.2, "kD", ms=5, label="bound (information model)")
        self.ax_ev2.set_yticks(y)
        self.ax_ev2.set_yticklabels([])
        self.ax_ev2.invert_yaxis()
        self.ax_ev2.set_xlabel("% of VOI total")
        self.ax_ev2.set_title("Noise", fontsize=9)
        self.ax_ev2.legend(fontsize=7)
        self.ax_ev2.grid(alpha=0.3, axis="x")
        self.ev_plot.canvas.draw_idle()
        for r in ds:
            i = self.ev_table.rowCount()
            self.ev_table.insertRow(i)
            vals = [r["design"], str(r["n_scans"]), f"{r['bias_pct']:+.2f}", f"{r['noise_free_bias_pct']:+.2f}",
                    f"{r['sd_pct']:.2f}", f"{r['total_error_pct']:.2f}", f"{r['crb_pct']:.2f}", f"{r['nrmse_pct']:.1f}"]
            for j, s in enumerate(vals):
                self.ev_table.setItem(i, j, QtWidgets.QTableWidgetItem(s))
        ok = [r for r in ds if not math.isnan(r["total_error_pct"])]
        txt = ""
        if ok:
            best = min(ok, key=lambda r: r["total_error_pct"])
            txt = (f"Lowest total error: {best['design']} ({best['total_error_pct']:.2f}%). ")
        n = min((r["n_scans"] for r in ds), default=0) // 2
        txt += (f"SD from {n} independent pair(s) per design" + (" (rough; use 10+ pairs)." if 0 < n < 10 else ".")
                if n else "Noise-free check only.")
        txt += " Bias is relative to the full-data reference, which has its own noise. A design whose noise-free bias is " \
               "not near 0 changes what OSEM converges to (incomplete angular sampling or uneven convergence), whatever its " \
               "noise advantage."
        self.ev_lbl.setText(txt)

    def closeEvent(self, e):
        if self._thread is not None:
            self._worker.cancel()
            self._thread.quit()
            self._thread.wait(8000)
        self.ctx.close()
        super().closeEvent(e)


HELP_HTML = """
<h3>What this tool asks</h3>
<p>Which gantry angles carry the information about a target VOI? Can a chosen subset of the acquired angles,
evenly spaced or not, give the same result as the full acquisition? And, separately, would a different split of the
dwell time between angles help?</p>
<h3>Next patient</h3>
<p><b>New patient (clear all)</b> removes the loaded beds, the CT and every result, so nothing of the previous patient
is carried over. The settings stay, except the row limit, which was set on the previous image. Opening files adds them
to the loaded beds when they belong to the same study; files of a different study ask whether to start a new patient
or to add them.</p>
<h3>Batch protocol study</h3>
<p><b>Batch protocol study (times x stops)...</b> runs a mix of seconds per stop and numbers of evenly spaced stops
that you tick in a grid. Every combination is made from the loaded scan (unused stops dropped, shorter dwell by
thinning), all loaded beds are reconstructed with the settings on the left and joined, and each shortened protocol is
repeated with independent draws. Each whole-body image is compared with the full scan in regions defined once on the
reference: the whole image, each bed, intensity bands (the low bands are the low-count part of the image) and hot-spot
VOIs round the local maxima. The results folder receives a report with a methods text and tables, CSV files with every
number, and figures as PNG and PDF. Nothing identifying is written (no names, dates or file paths). A stopped study
continues where it was when it is run again into the same folder. The same study runs without the window with
<code>python study_main.py</code> (see the README).</p>
<p><b>Data from</b> chooses where the counts of a protocol come from. <i>Measured</i> is the thinning above and stops
at the acquired seconds per stop. <i>Combined stops</i> adds the counts of neighbouring stops onto fewer stops (24
stops with up to twice the acquired dwell, 16 with three times, 12 with four times): real counts only, corrected for
the change of the projection between the neighbouring angles. <i>Simulated</i> draws new scans from the smoothed
projections at any seconds per stop, also above the acquired value; they are scans of the smoothed projections, so
they are compared with the reconstruction of those (the simulated reference) and the report says how far that is from
the measured reference. With <b>also where measured data exist</b> ticked, a protocol is run from every source that
can make it and the report compares them, which shows how far the other two can be trusted on this scan. Each grid
cell names the sources that will run it.</p>
<p><b>Save reconstructed volumes</b> writes the reference and the first draw of each protocol into the results folder:
as NumPy files in the subfolder <code>volumes</code> (ticked by default) and, if you tick it, as DICOM for an image
viewer in <code>volumes_dicom</code>. The DICOM files carry the header of the scan, including the patient's identity,
unlike everything else in the results folder. Volumes of a study that already ran can be had by running it again into
the same folder: only the first draw of each protocol is reconstructed again.</p>
<p><b>Outline check</b> tests working from a short scan alone. For every draw of every measured protocol an
<i>augmented image</i> is made (the projections of that short scan smoothed, then reconstructed), the hot-spot VOIs are
drawn anew on it, and the numbers are taken from the short scan's own reconstruction inside them. The report compares
this with VOIs drawn on the short scan's own image and with the VOIs of the reference: how many reference VOIs were
found, how well the outlines overlap, and the error of the VOI totals. No number is taken from the augmented image
itself. It doubles the work of the measured protocols and can be added to a finished study in the same folder.</p>
<p><b>Organ VOIs from the structure set</b> adds every organ of the loaded RT structure set (Structures... under the
CT, section 1) as a VOI. The organs are counted with the hot-spot VOIs against the tolerance, and the report lists
for each organ and protocol the bias and SD of its total, the spread of the voxel values inside it, and the RMS voxel
difference from the reference. Adding organs to a finished study reconstructs the protocols again; the reference is
kept.</p>
<h3>Organs from an RT structure set</h3>
<p><b>Structures...</b> under the CT loads an RT structure set (RTSTRUCT) that was drawn on the CT; one found next to
the CT is loaded with it. Choose which structures count as organs. The contours are placed on the SPECT grid through
the CT (the grid the attenuation map is sampled on); a voxel belongs to an organ when at least half of it lies inside
the contour. The organs are used by the batch protocol study, and <i>Save results</i> writes
<code>angle_organs_*.csv</code> with every organ in the reference and in each reconstructed selection: mean, voxel
spread (CoV), total, maximum, and the differences from the reference. The CoV holds noise, uptake pattern and edge,
so compare it between reconstructions of one organ.</p>
<h3>Scatter multiplier k</h3>
<p>The scatter estimate is k &times; (photopeak width / scatter-window width) &times; the lower-window counts, smoothed.
<b>k = 0.5</b> (the default) is the standard triple-energy-window formula with an empty upper window; with the 20%
photopeak and 10% lower window it equals the lower-window counts. Before December 2026 this tool used k = 1.0, twice
that. On patient data that over-subtracts: next to a hot organ such as the bladder the estimate exceeded the photopeak
counts, so the surrounding body background was removed and the organ looked blown out. Totals change with k (source
test, BED1: +8.8% in the source VOI going from 1.0 to 0.5), so do not mix results made with different values. The
value is written in the image comment of saved volumes.</p>
<h3>Projection statistics</h3>
<p>The <b>Projection statistics</b> tab is filled as soon as data are loaded; no reconstruction is needed. A
<i>projection</i> is one head at one gantry stop. The upper table gives, for every bed and energy window: the total
counts, the counts of each head, the mean, smallest and largest counts per projection, the largest single pixel, the
count rate, and the total scaled to the seconds per stop set on tab 3. The lower table gives the photopeak counts a
scan of each listed selection of stops would hold (this bed, and all loaded beds at the same gantry angles). These are
the counts as stored in the file: no decay, dead-time or sensitivity correction. <b>Save statistics (CSV)</b> writes
both tables; they are also written by <b>Save results (CSV)</b>.</p>
<p><b>Dead time.</b> The files hold no dead-time value, so the loss is estimated from the recorded count rate of all
energy windows together, per head and projection, with a paralyzable detector model and the <b>Dead-time constant</b>
you enter (in microseconds; measured for the camera and isotope). The table gives, per bed and head, the rate, the
estimated loss and the correction factor. The stored windows end at the top of the photopeak window, so the true
wide-spectrum rate and the loss are somewhat higher than shown. <b>Measure effect on the reconstruction</b>
reconstructs every loaded bed twice with the settings on the left, without and with the correction (each projection
is treated as having counted for 1/factor of its dwell), and lists how much the whole image, the hot region and its
voxels change. A positive value means the uncorrected image is that much too low. The loss differs between beds, so
an uncorrected whole-body image is not uniformly low. The normal reconstructions and saved volumes are not
corrected.</p>
<h3>Angle selections (tab "3. Angle selection")</h3>
<p>A <b>selection</b> is a set of gantry stops; the other stops are left out, as if the camera had skipped them. Each
selection is reconstructed with the same OSEM settings and compared with the reconstruction from all stops.</p>
<p><b>Seconds per stop</b> sets how long each used stop lasts. At the acquired dwell (the default) nothing is thinned.
A shorter dwell is simulated by thinning: every count is kept with probability (chosen dwell / acquired dwell), which
is statistically a scan of that length. All selections then take their stops from that one shorter scan, and an extra
row <i>All stops at x s</i> shows the shorter scan with every stop, so you can separate the effect of the dwell from
the effect of the stops. Everything is still compared with all stops at the full acquired dwell, and the images stay on
that scale. One thinned scan is a single random draw (change <b>Seed</b> for another) and carries its own noise; use
<b>Independent pairs</b> for the SD. Results are kept per dwell, so you can switch back and forth. A dwell longer than
acquired cannot be simulated.</p>
<ul><li><b>Evenly spaced</b>: every k-th stop.</li>
<li><b>Highest information</b>: the N stops with the most target information.</li>
<li><b>Lowest bound</b>: drops, one at a time, the stop whose loss raises the Cram&eacute;r-Rao bound least.</li>
<li><b>Lowest bound, limited gaps</b>: the same, but never more consecutive skipped stops than even spacing plus the
"extra gap", so every direction stays sampled.</li>
<li><b>One arc</b>: N consecutive stops. <b>Random</b>: a baseline for how much the choice matters by chance.</li>
<li><b>Repeat keep/skip</b>, and <b>Custom</b>: your own lists such as <code>1-7, 11-20, 31-48</code> or
<code>1-48:2</code>, one per line, optionally <code>name: stops</code>.</li>
<li><b>Leave out one block</b>: one reconstruction per block position. It shows directly which angles the
reconstruction depends on, without any model.</li></ul>
<p>Columns: <b>VOI total %</b> is the change of the target total from the all-stops reconstruction of the same scan (it
includes having fewer counts). <b>Noise-free</b> repeats this with noise-free projections of the reference, so it is the
effect of the angular sampling alone. <b>Peak</b> is the VOI maximum, <b>Voxel diff in VOI</b> the RMS voxel difference
inside the VOI, <b>Whole-image diff</b> the RMS difference over the whole volume (streaks included), and
<b>Own-threshold VOI</b> the total when the VOI is re-drawn on the selection's own image. <b>Largest gap</b> is the
longest run of skipped stops (and the angle between the used stops on either side). <b>Independent pairs</b> (optional)
draw two independent scans from the data, each at the chosen seconds per stop (at most half the acquired dwell, so
that two fit), and reconstruct every selection from both: this gives each selection's noise (SD) at that dwell and its
paired difference from all stops in the same scan. The noise-free check does not depend on the dwell.</p>
<p>The <b>Selection images</b> tab shows the all-stops image, the selection and their difference.</p>
<p><b>Save reconstructed volumes</b> (button under the progress bar) writes the images themselves: tick the
selections you want (rows selected in the table are ticked for you; the all-stops reference is in the list too).
<b>DICOM</b> gives one multi-frame NM reconstruction series per volume, placed in the frame of reference of the scan (the
rotation axis is the centre of the CT matrix, slices run towards +z as in the scanner's own reconstruction), so it opens
on the CT and beside the vendor image. Values are <b>counts per view per voxel</b>, the units of the reconstruction, not
Bq/mL; a selection of fewer stops is on the same scale as all stops. All files of one save share one pixel scale, given
as RescaleSlope, as a real-world value mapping and in the image comment, which also lists the stops and the
reconstruction settings. <b>NumPy</b> gives the 32-bit float array as held by the tool: slice i is detector row
(first row + i), i.e. descending z. <code>volumes_index.csv</code> lists the files. Only the measured-data
reconstructions are kept; the noise-free and pair reconstructions are not stored. Selections are saved at the
seconds per stop now set on tab 3 (the all-stops reference always at the acquired dwell); the dwell is in the list, in
the image comment and in the index. The whole-body choice thins every bed to the same fraction of its dwell.</p>
<p>Two things to know when using the DICOM files. (1) <b>Position:</b> the scanner writes its SPECT/CT alignment (a
small tilt and offset; 0.4&deg; on the test data) into its own reconstruction, but not into the projection files. If a
scanner reconstruction of the same study lies in the folder of the projection file, the save dialog offers <b>Place them
as the scanner's own reconstruction is placed</b> (ticked by default; "Other file..." picks one from elsewhere). The
volumes then overlay the scanner's image: on bed 1 of the test data the source lands within 0.5 mm of it. Unticked, or
when no scanner reconstruction is found, the volumes are placed with the rotation axis on the CT centre and no tilt,
which is what this tool's attenuation map assumes, and can sit a few mm from the scanner's image (about 7 mm vertically
on bed 1). The image comment and <code>volumes_index.csv</code> say which was used. (2) <b>16-bit storage:</b> values are rounded to 1/65535 of the largest voxel of the save.
Hot regions are unaffected, but the sum over a mostly empty volume reads slightly low (0.2% on the source test); use
the NumPy files when you need exact values.</p>
<p><b>All beds joined into one volume</b> (in the same save dialog, when all beds of the scan are loaded): every bed is
reconstructed from the ticked stops with the settings of the reference, and the beds are joined into a single
whole-body volume. A selection does not have to be reconstructed for the current bed first. How it is done:</p>
<ul><li>Each bed is reconstructed over the detector rows inside the field of view only (80 of the 128 rows on the test
data; the rest never see the patient), limited to the rows the CT covers when attenuation correction is on. The "Limit
rows" setting is not used here.</li>
<li>The stops you ticked are those of the current bed; on the other beds the stops at the <i>same gantry angles</i> are
used. Alternate beds rotate the other way, so the stop numbers differ (stop 1 of bed 1 is stop 48 of bed 2 on the test
data); the image comment lists them.</li>
<li>The beds are placed on one grid of slices from their table positions (76 rows apart on the test data, so
neighbours share 4 slices). Shared slices are cross-faded: each bed's slice is weighted by its distance from that
bed's edge. A table step that is not a whole number of rows is resampled; a gap is left empty and reported.</li>
<li>Files are named <code>WB_...</code>; position, units and scale are as for one bed.</li></ul>
<p>On the test data the joined all-stops volume has 232 slices (the scanner's has 233), the source lies within 0.5 mm of
the scanner's image and the whole-volume correlation with it is 0.94. The joints themselves could not be compared with
the scanner's image, because the source test has no activity there.</p>
<h3>Suggest stops (tab "4. Suggest stops")</h3>
<p>Searches for the selection of stops with the lowest predicted error of the VOI total, for each stop count you list.</p>
<p><b>Why not use the information directly:</b> the stops with the most information are neighbours, so choosing by
information leaves a wedge of angles unsampled and the reconstruction reads the VOI low. The information model cannot
see this. The search therefore scores a selection by what the <i>reconstruction</i> does with it.</p>
<p><b>Fast model:</b> a box around the target is divided into small patches; each is forward-projected once with the
full projector (attenuation, depth-dependent resolution), keeping only the detector pixels the box projects onto. The
same OSEM (same subsets, updates and start) is then run on the few hundred patch values, using only the views of a
selection. This takes a fraction of a second instead of many seconds, so hundreds of selections can be tried.</p>
<ul><li><b>Bias</b>: the fast reconstruction of noise-free data from the selected stops, against all stops.</li>
<li><b>Noise</b>: computed exactly to first order by stepping backwards through the OSEM updates (the sensitivity of
the final VOI total to every detector count), for the planned dwell. No random numbers are used, so two selections are
compared without noise in the comparison.</li>
<li><b>Total</b> = sqrt(bias&sup2; + noise&sup2;) is what the search minimises.</li></ul>
<p><b>Search:</b> starting points are evenly spaced stops (every offset), spacing that follows the target information
(denser where the information is higher, but no empty arc), and the bound-based selection with limited gaps. The best is
refined by moving single stops by one or two positions while the predicted error keeps falling. The winner and plain even
spacing are then run on the same simulated noisy scans; "Clearly better?" is yes only if the winner beats even spacing
there by more than twice the standard error. Random selections show how much the choice matters and how the bias grows
with the widest gap.</p>
<p><b>Confirm:</b> the suggestions are added to the Angle selection list. "Reconstruct the suggestions to confirm" runs
the full OSEM on them; the <i>Predictor check</i> panel then compares the fast model with the full noise-free
reconstruction for every selection reconstructed so far. Trust the suggestions only as far as that check agrees.</p>
<p><b>What it needs:</b> a full acquisition of the same object, for example the first time point of a dosimetry series,
whose suggestion would then apply to the later time points.</p>
<h3>Gantry stops</h3>
<p>Both heads acquire at the same time, so time can only be moved between <b>stops</b>. With two heads 180&deg; apart
and 180&deg; of rotation, each stop is a different projection angle (the second head sees the same line from the other
side, with different attenuation and resolution). Leaving out a block of stops therefore removes a wedge of angles.</p>
<h3>Information model</h3>
<p>The reference reconstruction is split into regions: the target (optionally into 8 parts), a shell around it
(optionally 8 sectors) and the remaining activity in transverse sectors. Each region gets an unknown scale factor. For
Poisson data the Fisher information of stop <i>s</i> is <i>F<sub>s</sub></i> = &Sigma; (A t<sub>j</sub>)(A t<sub>k</sub>) / &#563;
over the stop's views and pixels, computed with the same projector as the reconstruction (attenuation, depth-dependent
resolution and scatter). For dwell fractions <i>p</i>, F = &Sigma; p<sub>s</sub> F<sub>s</sub>, and the Cram&eacute;r-Rao bound
100&middot;sqrt(c&prime;F<sup>-1</sup>c) is the lowest relative SD any unbiased estimate of the target total can have.</p>
<p><b>Limitation found on the supplied data:</b> with a single target region the model already knows the target's
shape, so it only rewards near, less attenuated views. Its optimal designs bunch onto one arc, and OSEM then gives a VOI
total 20-40% low even for noise-free data (a limited-angle effect the model cannot see). Resolving the target into parts
reduces this but does not remove it, so treat the bound as a ranking aid and rely on the evaluation.</p>
<h3>Dwell time per angle (tab "Dwell time per angle (thinning)")</h3>
<p>The second question: with every stop acquired, should some get more time than others? Counts are removed by
Poisson thinning to simulate shorter dwells.</p>
<h3>Designs</h3>
<ul><li><b>Uniform</b>: equal dwell (the routine).</li>
<li><b>Proportional</b>: dwell &prop; (stop information)<sup>gamma</sup>, clipped to [min, max].</li>
<li><b>CRB-optimal</b>: minimises the bound within [min, max] (convex; Frank-Wolfe).</li>
<li><b>Fewer stops</b>: only <i>n</i> stops, evenly spaced or chosen by backward elimination on the bound.</li></ul>
<h3>Evaluation</h3>
<p>Each design is applied by thinning every stop's frames (all energy windows, both heads) with its own fraction, and
reconstructed with OSEM that models the per-view dwell (E[P<sub>v</sub>] = p<sub>v</sub> A<sub>v</sub>f + S<sub>v</sub>).
Two scans of a pair are drawn from <b>disjoint</b> binomial shares of the counts, so they are independent Poisson scans
and Var = mean((x1-x2)<sup>2</sup>)/2 is unbiased with no correction factor. This needs each dwell to be at most half the
acquired dwell. The noise-free check reconstructs the exact expected data of each design once, which shows the bias the
design itself causes.</p>
<p><b>Pilot (adaptive) mode</b>: each simulated scan starts with a uniform pilot; the design is computed from the pilot
reconstruction only (as a camera would have to), and the remaining time is spent on that design. This is the honest test
of an adaptive acquisition; the default oracle mode uses the full-data reference and is optimistic.</p>
<h3>Using this in reconstruction</h3>
<p>OSEM already weights views by their Poisson statistics, so re-weighting views of an existing scan does not add
information. What can help is how time is acquired (this tool) and keeping angular sampling complete.</p>
"""


def main(argv=None) -> int:
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    app.setStyle("Fusion")
    win = AngleWindow()
    win.show()
    paths = [a for a in (argv or sys.argv)[1:] if Path(a).exists()]
    if paths:
        QtCore.QTimer.singleShot(100, lambda: win.add_paths(paths))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
