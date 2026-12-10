"""Angle-selection part of the projection-angle tool: which gantry stops are needed (no thinning).

A selection is a set of stops, used at the acquired dwell or a shorter one.  Each is reconstructed and compared with the
reconstruction from every stop.  Mixed into angle_gui.AngleWindow.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator
from PyQt6 import QtCore, QtWidgets

import angle_info as ai
import wholebody as wb
from gui import PlotPanel
from spect_io import ReconAlignment, find_recon_alignments, rotation_axis_xy

KCOL = {"all": "black", "even": "tab:green", "top_info": "tab:purple", "bound": "tab:red", "bound_gap": "tab:orange",
        "arc": "tab:brown", "random": "tab:gray", "blocks": "tab:blue", "leave_out": "tab:cyan", "custom": "tab:pink",
        "suggested": "goldenrod"}
RULES = {"even": ("Evenly spaced", "Every k-th stop."),
         "top_info": ("Highest information", "The N stops with the most target information (they tend to sit together "
                                             "on the side nearest the target)."),
         "bound": ("Lowest bound", "Drops, one at a time, the stop whose loss raises the predicted noise bound least."),
         "bound_gap": ("Lowest bound, limited gaps", "As 'Lowest bound', but never skips more consecutive stops than even "
                                                     "spacing would plus the number on the right, so every direction "
                                                     "stays sampled."),
         "arc": ("One arc", "N consecutive stops: the arc with the most target information.")}
COLS = ["Selection", "Stops", "Which stops", "Largest gap", "Scan time", "VOI total %", "VOI total %, noise-free",
        "Peak %", "Voxel diff in VOI %", "Voxel diff, noise-free %", "Whole-image diff %", "Own-threshold VOI %",
        "Bound %", "Pairs: bias %", "Pairs: SD %", "Pairs: vs all stops %"]


def _spin(lo, hi, val, step=None, dec=None, suffix="", tip=""):
    s = QtWidgets.QDoubleSpinBox() if dec is not None else QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    if dec is not None:
        s.setDecimals(dec)
    if step:
        s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def _fmt(r: dict, key: str, f: str = "+.2f") -> str:
    v = r.get(key)
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, f)


class VolumeExportDialog(QtWidgets.QDialog):
    """Pick which reconstructed selections to write out, and in which file format."""

    def __init__(self, rows: list[dict], picked: set[str], parent=None, aligns: list[ReconAlignment] | None = None,
                 frame_of_reference: str = "", start_dir: str = "", bed_text: str = "", wb_text: str = "",
                 wb_reason: str = "", wb_seconds=None):
        """rows: every listed selection ("done" + "vol" when reconstructed for this bed).  wb_text describes the
        whole-body option, or wb_reason says why it is not available; wb_seconds(rows) estimates its time."""
        super().__init__(parent)
        self.setWindowTitle("Save reconstructed volumes")
        self.resize(640, 720)
        self._for, self._start_dir = frame_of_reference, start_dir
        self._aligns: list[ReconAlignment] = list(aligns or [])
        self._rows, self._wb_seconds = rows, wb_seconds
        self._has = [bool(r.get("done")) and r.get("vol") is not None for r in rows]
        v = QtWidgets.QVBoxLayout(self)
        what = QtWidgets.QGroupBox("What to save")
        wv = QtWidgets.QVBoxLayout(what)
        self.bed_radio = QtWidgets.QRadioButton("This bed, as already reconstructed" + (f" ({bed_text})" if bed_text else ""))
        self.wb_radio = QtWidgets.QRadioButton("All beds joined into one volume" + (f" ({wb_text})" if wb_text else ""))
        self.wb_radio.setToolTip("Reconstructs every loaded bed from the ticked stops with the settings of the reference, "
                                 "over the detector rows inside the field of view, and joins the beds on one grid of "
                                 "slices. Where two beds overlap their slices are cross-faded. Stops are matched between "
                                 "beds by gantry angle, because alternate beds rotate the other way.")
        self.bed_radio.setChecked(True)
        self.wb_radio.setEnabled(not wb_reason)
        wv.addWidget(self.bed_radio)
        wv.addWidget(self.wb_radio)
        self.wb_lbl = QtWidgets.QLabel(wb_reason)
        self.wb_lbl.setWordWrap(True)
        wv.addWidget(self.wb_lbl)
        v.addWidget(what)
        top = QtWidgets.QLabel("Tick the selections of stops to save. Each image is reconstructed from the measured data "
                               "of its stops at the seconds per stop shown (set on tab 3).")
        top.setWordWrap(True)
        v.addWidget(top)
        self.list = QtWidgets.QListWidget()
        any_picked = any(r["name"] in picked for r, h in zip(rows, self._has) if h)
        for r, has in zip(rows, self._has):
            txt = f"{r['name']}   ({r['n']} stops" + (f" at {r['dwell_s']:.2f} s" if r.get("dwell_s") else "")
            txt += (f", VOI total {r['voi_pct']:+.2f}%)" if has and r["kind"] != "all" else ")")
            it = QtWidgets.QListWidgetItem(txt if has else txt + "   - not reconstructed for this bed")
            on = has and (r["name"] in picked if any_picked else True)
            it.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)
            it.setToolTip("stops " + ai.format_stops(r["stops"]))
            self.list.addItem(it)
        self.list.itemChanged.connect(lambda _i: self._update())
        v.addWidget(self.list, 1)
        br = QtWidgets.QHBoxLayout()
        for lab, state in (("Tick all", True), ("Clear", False)):
            b = QtWidgets.QPushButton(lab)
            b.clicked.connect(lambda _c, st=state: self._set_all(st))
            br.addWidget(b)
        br.addStretch(1)
        v.addLayout(br)
        self.dcm_chk = QtWidgets.QCheckBox("DICOM (one NM reconstruction series per volume, in the position of the scan)")
        self.dcm_chk.setChecked(True)
        self.dcm_chk.setToolTip("Opens in DICOM viewers on top of the CT and next to the scanner's own reconstruction. "
                                "Values are counts per view per voxel, not Bq/mL.")
        self.npy_chk = QtWidgets.QCheckBox("NumPy (.npy, 32-bit float, for analysis in Python)")
        v.addWidget(self.dcm_chk)
        pos = QtWidgets.QGroupBox("Position of the DICOM volumes")
        pv = QtWidgets.QVBoxLayout(pos)
        self.align_chk = QtWidgets.QCheckBox("Place them as the scanner's own reconstruction is placed")
        self.align_chk.setToolTip("The scanner writes its SPECT/CT alignment (a small tilt and offset) into its own "
                                  "reconstruction; the projection files do not carry it. With this ticked the volumes "
                                  "take that position, so they overlay the scanner's image and the CT the same way it "
                                  "does. Unticked: rotation axis on the centre of the CT, no tilt (what this tool's "
                                  "attenuation map assumes).")
        pv.addWidget(self.align_chk)
        ar = QtWidgets.QHBoxLayout()
        self.align_combo = QtWidgets.QComboBox()
        ar.addWidget(self.align_combo, 1)
        other = QtWidgets.QPushButton("Other file...")
        other.setToolTip("Pick a scanner reconstruction (multi-frame NM) of the same study from another folder.")
        other.clicked.connect(self._pick_align)
        ar.addWidget(other)
        pv.addLayout(ar)
        self.align_lbl = QtWidgets.QLabel("")
        self.align_lbl.setWordWrap(True)
        pv.addWidget(self.align_lbl)
        v.addWidget(pos)
        v.addWidget(self.npy_chk)
        self._fill_aligns()
        self.align_chk.setChecked(bool(self._aligns))
        for c in (self.dcm_chk, self.npy_chk, self.align_chk):
            c.toggled.connect(lambda _b: self._update())
        self.count_lbl = QtWidgets.QLabel("")
        v.addWidget(self.count_lbl)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok_btn = bb.button(QtWidgets.QDialogButtonBox.StandardButton.Save)
        v.addWidget(bb)
        self.wb_radio.toggled.connect(lambda _b: self._mode_changed())
        self._mode_changed()

    def whole_body(self) -> bool:
        return self.wb_radio.isChecked()

    def _usable(self, i: int) -> bool:
        return self._has[i] or self.whole_body()

    def _mode_changed(self):
        """A selection not reconstructed for this bed can only be saved as a whole-body volume."""
        on = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsSelectable
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setFlags(on if self._usable(i) else QtCore.Qt.ItemFlag.NoItemFlags)
            if not self._usable(i):
                it.setCheckState(QtCore.Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self._update()

    def _set_all(self, on: bool):
        st = QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked
        for i in range(self.list.count()):
            if self._usable(i):
                self.list.item(i).setCheckState(st)

    def chosen(self) -> list[int]:
        return [i for i in range(self.list.count())
                if self._usable(i) and self.list.item(i).checkState() == QtCore.Qt.CheckState.Checked]

    def _fill_aligns(self):
        self.align_combo.clear()
        self.align_combo.addItems([a.label() for a in self._aligns])
        self.align_combo.setCurrentIndex(len(self._aligns) - 1 if getattr(self, "_picked", False) else 0)

    def _pick_align(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Scanner reconstruction (NM, multi-frame)", self._start_dir,
                                                     "DICOM (*.dcm *.DCM *.ima *.IMA);;All files (*)")
        if not f:
            return
        try:
            a = ReconAlignment.from_file(f)
            if self._for and a.frame_of_reference != self._for:
                raise ValueError("it belongs to a different frame of reference (another study or scan) than the "
                                 "projection data")
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Save reconstructed volumes", f"{Path(f).name} cannot be used: {exc}.")
            return
        self._aligns.append(a)
        self._picked = True
        self._fill_aligns()
        self.align_chk.setChecked(True)
        self._update()

    def alignment(self) -> ReconAlignment | None:
        """The scanner reconstruction whose position the DICOM volumes should take, or None."""
        i = self.align_combo.currentIndex()
        if self.dcm_chk.isChecked() and self.align_chk.isChecked() and 0 <= i < len(self._aligns):
            return self._aligns[i]
        return None

    def _update(self):
        idx = self.chosen()
        n = len(idx)
        txt = f"{n} of {self.list.count()} ticked."
        if self.whole_body() and n and self._wb_seconds is not None:
            t = self._wb_seconds([self._rows[i] for i in idx])
            txt += f" Reconstructing all beds takes about {max(t / 60, 1):.0f} min; it runs in the background."
        self.count_lbl.setText(txt)
        self.ok_btn.setEnabled(n > 0 and (self.dcm_chk.isChecked() or self.npy_chk.isChecked()))
        self.ok_btn.setText("Reconstruct and save" if self.whole_body() else "Save")
        have, dcm = bool(self._aligns), self.dcm_chk.isChecked()
        self.align_chk.setEnabled(have and dcm)
        self.align_combo.setEnabled(have and dcm and self.align_chk.isChecked())
        if not have:
            self.align_lbl.setText("No scanner reconstruction of this study was found next to the projection file, so the "
                                   "volumes are placed with the rotation axis on the CT centre and no tilt. Use 'Other "
                                   "file...' if it is in another folder.")
        elif self.alignment() is not None:
            self.align_lbl.setText("The volumes take the scanner's SPECT/CT alignment and overlay its image.")
        else:
            self.align_lbl.setText("Rotation axis on the CT centre, no tilt: the volumes may sit a few mm from the "
                                   "scanner's image.")


class SelectionMixin:
    """Needs from the window: state, cur(), ctx, start_job, _acq_s(), tabs, job_lbl, voi_spin, _start_dir()."""

    def _init_selection_state(self):
        self.sel_list: list[ai.Selection] = []
        # results for the current reference.  Measured-data and pair results depend on the dwell per stop (and, below
        # the acquired dwell, on the seed of the thinning); the noise-free results do not.
        self._sel_store: dict[tuple, dict[tuple, dict]] = {}   # (dwell fraction, seed) -> stops -> metrics (+ volume)
        self._sel_nf: dict[tuple, dict] = {}                   # stops -> noise-free metrics
        self._sel_all_half: dict[tuple, dict] = {}             # (dwell fraction, seed) -> pair results of all stops
        self._sel_memo: dict = {}
        self._sel_timer = QtCore.QTimer(self)
        self._sel_timer.setSingleShot(True)
        self._sel_timer.setInterval(500)
        self._sel_timer.timeout.connect(self.update_selections)

    def reset_selections(self):
        """The reference, target or information changed: earlier selection results no longer apply."""
        self._sel_store, self._sel_nf, self._sel_all_half, self._sel_memo = {}, {}, {}, {}
        self.update_selections()

    def _dwell_frac(self) -> float:
        """Chosen dwell per stop as a fraction of the acquired dwell (1 = as acquired)."""
        f = self.sel_dwell.value() / max(self._acq_s(), 1e-9)
        return 1.0 if f > 0.9995 else max(f, 1e-4)

    def _dkey(self) -> tuple:
        f = self._dwell_frac()
        return (round(f, 6), self.sel_seed.value() if f < 1.0 else 0)

    @property
    def sel_cache(self) -> dict[tuple, dict]:
        """Measured-data results at the dwell (and seed) now chosen: stops -> metrics (+ volume)."""
        return self._sel_store.setdefault(self._dkey(), {})

    @property
    def sel_all_half(self) -> dict | None:
        return self._sel_all_half.get(self._dkey())

    # ================================================================== left panel
    def _build_selection_group(self):
        g = QtWidgets.QGroupBox("Which stops to use, and for how long")
        form = QtWidgets.QFormLayout(g)
        self.sel_dwell = _spin(0.05, 100000.0, 8.0, 0.5, 2, " s",
                               "Time at each used stop. At the acquired dwell the data are used as they are. A shorter "
                               "dwell is simulated by thinning: every count is kept with probability (this dwell / "
                               "acquired dwell), which is exactly a scan of that length. One random draw (see Seed); use "
                               "'Independent pairs' below for the noise. Longer than acquired is not possible.")
        self.sel_dwell.setKeyboardTracking(False)
        self.sel_dwell.valueChanged.connect(lambda _x: self.update_selections())
        self.sel_dwell_lbl = QtWidgets.QLabel("")
        dr = QtWidgets.QHBoxLayout()
        dr.addWidget(self.sel_dwell)
        dr.addWidget(self.sel_dwell_lbl, 1)
        form.addRow("Seconds per stop", dr)
        self.keep_edit = QtWidgets.QLineEdit("36, 24, 16, 12")
        self.keep_edit.setToolTip("Numbers of stops to try with the rules below, separated by commas.")
        self.keep_edit.editingFinished.connect(self.update_selections)
        form.addRow("Stops to keep", self.keep_edit)
        self.sel_chks = {}
        rw = QtWidgets.QWidget()
        rl = QtWidgets.QGridLayout(rw)
        rl.setContentsMargins(0, 0, 0, 0)
        for i, (k, (lab, tip)) in enumerate(RULES.items()):
            c = QtWidgets.QCheckBox(lab)
            c.setToolTip(tip)
            c.setChecked(k != "arc")
            c.toggled.connect(lambda _b: self.update_selections())
            rl.addWidget(c, i, 0)
            self.sel_chks[k] = c
        self.gap_spin = _spin(0, 20, 1, tip="Extra consecutive skipped stops allowed beyond even spacing.")
        self.gap_spin.valueChanged.connect(lambda _x: self.update_selections())
        rl.addWidget(QtWidgets.QLabel("extra gap"), 3, 1)
        rl.addWidget(self.gap_spin, 3, 2)
        self.rand_spin = _spin(0, 20, 3, tip="Random selections per stop count: shows how much the choice of stops matters "
                                             "by chance alone.")
        self.rand_spin.valueChanged.connect(lambda _x: self.update_selections())
        rl.addWidget(QtWidgets.QLabel("Random selections per count"), len(RULES), 0)
        rl.addWidget(self.rand_spin, len(RULES), 2)
        form.addRow(rw)

        br = QtWidgets.QHBoxLayout()
        self.blk_chk = QtWidgets.QCheckBox("Repeat: keep")
        self.blk_keep = _spin(1, 512, 7)
        self.blk_skip = _spin(1, 512, 3)
        br.addWidget(self.blk_chk)
        br.addWidget(self.blk_keep)
        br.addWidget(QtWidgets.QLabel("skip"))
        br.addWidget(self.blk_skip)
        br.addStretch(1)
        form.addRow(br)
        lr = QtWidgets.QHBoxLayout()
        self.lo_chk = QtWidgets.QCheckBox("Leave out one block of")
        self.lo_chk.setToolTip("One reconstruction per block position, each without that block of stops. Shows directly "
                               "which angles the reconstruction depends on.")
        self.lo_chk.setChecked(True)
        self.lo_spin = _spin(1, 512, 4)
        lr.addWidget(self.lo_chk)
        lr.addWidget(self.lo_spin)
        lr.addWidget(QtWidgets.QLabel("stops, at every position"))
        lr.addStretch(1)
        form.addRow(lr)
        for w in (self.blk_chk, self.lo_chk):
            w.toggled.connect(lambda _b: self.update_selections())
        for w in (self.blk_keep, self.blk_skip, self.lo_spin):
            w.valueChanged.connect(lambda _x: self.update_selections())

        self.custom_edit = QtWidgets.QPlainTextEdit()
        self.custom_edit.setPlaceholderText("Your own selections, one per line (stops are numbered from 1), e.g.\n"
                                            "1-7, 11-20, 31-48\nevery other: 1-48:2\nfront: 1-12, 37-48")
        self.custom_edit.setMaximumHeight(92)
        self.custom_edit.textChanged.connect(self._sel_timer.start)
        form.addRow("Custom", self.custom_edit)
        cp = QtWidgets.QPushButton("Copy the selected table row here to edit it")
        cp.clicked.connect(self.copy_selection_to_custom)
        form.addRow(cp)
        self.sel_msg = QtWidgets.QLabel("")
        self.sel_msg.setWordWrap(True)
        form.addRow(self.sel_msg)

        self.sel_nf_chk = QtWidgets.QCheckBox("Noise-free check (effect of the angles alone)")
        self.sel_nf_chk.setChecked(True)
        self.sel_nf_chk.setToolTip("Also reconstructs noise-free projections of the reference from the same stops, and "
                                   "compares with all stops. Any difference is then due to the angular sampling, not counts.")
        form.addRow(self.sel_nf_chk)
        self.sel_pairs = _spin(0, 50, 0, tip="Optional noise estimate. Two independent scans are drawn from the data, each "
                                             "at the seconds per stop above (at most half the acquired dwell, so that "
                                             "two fit); every selection is reconstructed from both. 0 = off.")
        self.sel_pairs_lbl = QtWidgets.QLabel("")
        pr = QtWidgets.QHBoxLayout()
        pr.addWidget(self.sel_pairs)
        pr.addWidget(self.sel_pairs_lbl, 1)
        form.addRow("Independent pairs", pr)
        self.sel_seed = _spin(0, 2 ** 31 - 1, 12345, tip="Seed for the random selections, the thinning to a shorter dwell "
                                                         "and the independent pairs.")
        self.sel_seed.valueChanged.connect(lambda _x: self.update_selections())
        form.addRow("Seed", self.sel_seed)
        self.sel_btn = QtWidgets.QPushButton("Reconstruct selections")
        self.sel_btn.clicked.connect(self.run_selections)
        form.addRow(self.sel_btn)
        self.sel_est = QtWidgets.QLabel("")
        self.sel_est.setWordWrap(True)
        form.addRow(self.sel_est)
        self.sel_nf_chk.toggled.connect(lambda _b: self._update_sel_estimate())
        self.sel_pairs.valueChanged.connect(lambda _x: self._update_sel_estimate())
        return g

    # ================================================================== tabs
    def _build_selection_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.sel_plot = PlotPanel()
        split.addWidget(self.sel_plot)
        low = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(low)
        lv.setContentsMargins(0, 0, 0, 0)
        self.sel_lbl = QtWidgets.QTextBrowser()
        self.sel_lbl.setMaximumHeight(118)
        lv.addWidget(self.sel_lbl)
        self.sel_table = QtWidgets.QTableWidget(0, len(COLS))
        self.sel_table.setHorizontalHeaderLabels(COLS)
        self.sel_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sel_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.sel_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.sel_table.setToolTip("Double-click a reconstructed row to see its images. Select rows (Ctrl or Shift for "
                                  "several) before 'Save reconstructed volumes' to have them ticked there.")
        self.sel_table.cellDoubleClicked.connect(self._show_selection_images)
        lv.addWidget(self.sel_table, 1)
        split.addWidget(low)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split)
        return w

    def _build_selection_image_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Selection"))
        self.img_combo = QtWidgets.QComboBox()
        self.img_combo.currentIndexChanged.connect(lambda _i: self._draw_selection_images())
        row.addWidget(self.img_combo, 1)
        self.img_zoom = QtWidgets.QCheckBox("Zoom to the target")
        self.img_zoom.setChecked(True)
        self.img_zoom.toggled.connect(lambda _b: self._draw_selection_images())
        row.addWidget(self.img_zoom)
        v.addLayout(row)
        self.img_plot = PlotPanel()
        v.addWidget(self.img_plot, 1)
        return w

    # ================================================================== selections
    def _selection_spec(self) -> tuple[ai.SelectionSpec, list[str]]:
        n = self.state["info"].n_stops
        errs, keeps = [], []
        for tok in self.keep_edit.text().replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                k = int(tok)
            except ValueError:
                errs.append(f"'{tok}' is not a number of stops")
                continue
            if 2 <= k < n:
                if k not in keeps:
                    keeps.append(k)
            else:
                errs.append(f"{k} is outside 2-{n - 1} stops")
        custom = []
        for line in self.custom_edit.toPlainText().splitlines():
            line = line.strip()
            if not line:
                continue
            head, sep, tail = line.partition(":")                 # "name: stops"; a bare "1-48:2" has no name
            name, body = (head, tail) if sep and any(ch.isalpha() for ch in head) else ("", line)
            try:
                custom.append((name.strip(), ai.parse_stops(body, n)))
            except ValueError as exc:
                errs.append(f"custom '{line}': {exc}")
        spec = ai.SelectionSpec(
            keeps=tuple(keeps), even=self.sel_chks["even"].isChecked(), top_info=self.sel_chks["top_info"].isChecked(),
            bound=self.sel_chks["bound"].isChecked(), bound_gap=self.sel_chks["bound_gap"].isChecked(),
            gap_extra=self.gap_spin.value(), arc=self.sel_chks["arc"].isChecked(), n_random=self.rand_spin.value(),
            blocks=(self.blk_keep.value(), self.blk_skip.value()) if self.blk_chk.isChecked() else None,
            leave_out=self.lo_spin.value() if self.lo_chk.isChecked() else 0, custom=tuple(custom),
            extra=tuple(getattr(self, "sug_extra", ())), seed=self.sel_seed.value())
        return spec, errs

    def update_selections(self):
        self.sel_list = []
        t0, f = self._acq_s(), self._dwell_frac()
        self.sel_pairs_lbl.setText(f"two scans at {min(f, 0.5) * t0:.2f} s per stop")
        self.sel_dwell_lbl.setText(f"as acquired ({t0:.2f} s)" if f >= 1.0 else
                                   f"{100 * f:.0f}% of the acquired {t0:.2f} s (counts thinned)")
        if self.state is not None:
            spec, errs = self._selection_spec()
            try:
                self.sel_list = ai.build_selections(self.state["info"], spec, cache=self._sel_memo)
                if f < 1.0 and self.sel_list:       # the shorter scan with every stop: the baseline for its selections
                    n = self.state["info"].n_stops
                    self.sel_list.insert(1, ai.Selection(f"All stops at {f * t0:.2f} s", np.arange(n), "even",
                                                         "every stop, at the shorter dwell"))
            except Exception as exc:  # noqa: BLE001
                errs.append(str(exc))
            self.sel_msg.setText("; ".join(errs))
        self._draw_selections()
        self._update_sel_estimate()
        if hasattr(self, "_draw_stats"):
            self._draw_stats()                    # counts of the listed selections at the chosen dwell

    def copy_selection_to_custom(self):
        i = self.sel_table.currentRow()
        if not 0 <= i < len(self.sel_list):
            QtWidgets.QMessageBox.information(self, "Angle selections", "Select a row of the table on the 'Angle "
                                                                        "selections' tab first.")
            return
        txt = self.custom_edit.toPlainText().rstrip()
        self.custom_edit.setPlainText((txt + "\n" if txt else "") + ai.format_stops(self.sel_list[i].stops))

    def _sel_complete(self, s: ai.Selection) -> bool:
        if s.kind == "all":
            return True
        r = self.sel_cache.get(s.key)
        if r is None or "voi_pct" not in r or (self.sel_nf_chk.isChecked() and s.key not in self._sel_nf):
            return False
        n = self.sel_pairs.value()
        return n == 0 or (r.get("n_pairs") == n and r.get("half_seed") == self.sel_seed.value())

    def _update_sel_estimate(self):
        if self.state is None or not self.sel_list:
            self.sel_est.setText("Reconstruct the reference first." if self.state is None else "")
            return
        n = self.state["info"].n_stops
        need = [s for s in self.sel_list if not self._sel_complete(s)]
        nf, pairs = self.sel_nf_chk.isChecked(), self.sel_pairs.value()
        nf_need = [s for s in need if s.key not in self._sel_nf] if nf else []
        units = (sum(len(s.stops) / n for s in need) * (1 + 2 * pairs) + sum(len(s.stops) / n for s in nf_need)
                 + (1 if nf_need else 0) + (2 * pairs if need else 0))
        t = units * self.state["recon_s"]
        at = "" if self._dwell_frac() >= 1.0 else f" at {self.sel_dwell.value():.2f} s per stop"
        self.sel_est.setText(f"{len(self.sel_list) - 1} selections{at}, {len(need)} still to reconstruct: about "
                             f"{max(t / 60, 1):.0f} min." if need else
                             f"{len(self.sel_list) - 1} selections{at}, all reconstructed.")

    def run_selections(self):
        ps = self.cur()
        if ps is None or self.state is None:
            QtWidgets.QMessageBox.information(self, "Angle selections", "Reconstruct the reference first.")
            return
        self.update_selections()
        need = [s for s in self.sel_list if not self._sel_complete(s)]
        if not need:
            self.job_lbl.setText("Every listed selection is already reconstructed.")
            self.tabs.setCurrentWidget(self.tab_sel)
            return
        st = self.state
        cfg, ref, target, info = st["cfg"], st["ref"], st["target"], st["info"]
        nf, pairs, seed = self.sel_nf_chk.isChecked(), self.sel_pairs.value(), self.sel_seed.value()
        voi_frac = st.get("voi_frac", self.voi_spin.value() / 100.0)
        ctx = self.ctx
        frac, dkey = self._dwell_frac(), self._dkey()         # the dwell may be changed while the job runs
        nf_have = set(self._sel_nf)

        def job(progress, log, cancel):
            system = ctx.system(ps, cfg, log=log)
            return ai.evaluate_selections(system, ps, ref, target, info, need, noise_free=nf, n_pairs=pairs, seed=seed,
                                          voi_frac=voi_frac, cancel=cancel, log=log, dwell=frac, nf_have=nf_have,
                                          progress=lambda d, t, m: progress(round(100 * d / max(t, 1)), 100, m))

        def done(res):
            if self.state is not st:
                return
            store = self._sel_store.setdefault(dkey, {})
            for r in res["results"]:
                if r["kind"] == "all":
                    continue
                if pairs:
                    r["half_seed"] = seed
                key = tuple(int(x) for x in r["stops"])
                nf_part = {k: v for k, v in r.items() if k.startswith("nf_")}
                if nf_part:
                    self._sel_nf[key] = nf_part
                store[key] = {**store.get(key, {}), **{k: v for k, v in r.items() if not k.startswith("nf_")}}
            if res["all_half"]:
                self._sel_all_half[dkey] = {**res["all_half"], "half_seed": seed}
            self._draw_selections()
            self._update_sel_estimate()
            self.tabs.setCurrentWidget(self.tab_sel)
            self.job_lbl.setText(f"Reconstructed {len(need)} selection(s).")
            if hasattr(self, "_draw_suggest"):
                self._draw_suggest()                  # the predictor check uses the reconstructed selections

        self.start_job(job, done, "Reconstructing selections ...")

    # ================================================================== results
    def _sel_rows(self) -> list[dict]:
        """One dict per listed selection, with whatever results exist."""
        if self.state is None:
            return []
        info = self.state["info"]
        n = info.n_stops
        t0 = self._acq_s()
        dwell_s = self._dwell_frac() * t0
        out = []
        for s in self.sel_list:
            r = {"name": s.name, "kind": s.kind, "stops": s.stops, "n": len(s.stops), "note": s.note, "done": False,
                 "dwell_s": t0 if s.kind == "all" else dwell_s, "acquired_s": t0}
            r.update(self._sel_nf.get(s.key, {}))                 # noise-free: the same at every dwell
            if s.kind == "all":
                r.update({"voi_pct": 0.0, "peak_pct": 0.0, "voi_nrmse_pct": 0.0, "image_rms_pct": 0.0,
                          "rethresh_pct": 0.0, "nf_voi_pct": 0.0, "nf_voi_nrmse_pct": 0.0,
                          "bound_pct": info.crb_pct(np.ones(n)), "vol": self.state["ref"], "done": True})
                if self.sel_all_half and self._dwell_frac() >= 1.0:
                    r.update(self.sel_all_half)
                    r["half_paired_pct"] = 0.0
            elif "voi_pct" in self.sel_cache.get(s.key, {}):
                r.update({k: v for k, v in self.sel_cache[s.key].items() if k not in ("name", "kind", "note")})
                r["done"] = True
            else:
                m = np.zeros(n)
                m[s.stops] = 1.0
                r["bound_pct"] = info.crb_pct(m)
            out.append(r)
        return out

    def _draw_selections(self):
        fig = self.sel_plot.fig
        fig.clear()
        self.sel_table.setRowCount(0)
        rows = self._sel_rows()
        self._fill_image_combo(rows)
        if not rows:
            self.sel_lbl.setHtml("Reconstruct the reference (section 1); the selections of stops are then listed here.")
            self.sel_plot.canvas.draw_idle()
            self._draw_selection_images()
            return
        info, t0 = self.state["info"], self._acq_s()
        n = info.n_stops
        circ = ai.stops_circular(info.angle_deg)
        step = ai.angle_step_deg(info.angle_deg)
        done = [r for r in rows if r["done"] and r["kind"] != "all"]
        lo = [r for r in done if r["kind"] == "leave_out"]
        sf_l, sf_r = fig.subfigures(1, 2, width_ratios=[1.25, 1])
        ax_i, ax_m = sf_l.subplots(2, 1, sharex=True, height_ratios=[1, 6])
        axr = sf_r.subplots(3 if lo else 2, 1)
        ax_v, ax_n = axr[0], axr[1]
        ax_l = axr[2] if lo else None

        x = np.arange(1, n + 1)
        ts = info.target_info_stop()
        ax_i.fill_between(x, ts / ts.mean(), step="mid", color="0.8")
        ax_i.step(x, ts / ts.mean(), where="mid", color="k", lw=0.8)
        ax_i.set_ylabel("info / mean", fontsize=7)
        ax_i.set_title("Target information per stop, and the stops each selection uses", fontsize=9)
        ax_i.tick_params(labelbottom=False, labelsize=7)
        img = np.ones((len(rows), n, 3))
        for i, r in enumerate(rows):
            img[i, r["stops"]] = to_rgb(KCOL.get(r["kind"], "k"))
        ax_m.imshow(img, aspect="auto", interpolation="nearest", extent=(0.5, n + 0.5, len(rows), 0))
        for i in range(1, len(rows)):
            ax_m.axhline(i, color="w", lw=0.8)
        ax_m.set_yticks(np.arange(len(rows)) + 0.5)
        ax_m.set_yticklabels([r["name"] for r in rows], fontsize=7 if len(rows) <= 30 else 5.5)
        ax_m.set_xlabel(f"gantry stop (head 1 at {info.angle_deg[0, 0]:.0f} to {info.angle_deg[-1, 0]:.0f} deg)", fontsize=8)
        ax_m.tick_params(axis="x", labelsize=7)

        curve = [r for r in rows if r["done"] and r["kind"] != "leave_out"]
        kinds = [k for k in KCOL if any(r["kind"] == k for r in curve) and k != "all"]
        lined = ("even", "top_info", "bound", "bound_gap", "arc", "suggested")
        for k in kinds:                                   # VOI total against the number of stops, one line per rule
            rs = sorted((r for r in curve if r["kind"] == k), key=lambda r: r["n"])
            xs = [r["n"] for r in rs]
            joined = k in lined
            mk = {"random": ".", "custom": "*", "blocks": "s"}.get(k, "o")
            ms = 9 if mk == "*" else 5
            ax_v.plot(xs, [r["voi_pct"] for r in rs], linestyle="-" if joined else "none", marker=mk, ms=ms,
                      color=KCOL[k], label=ai.KIND_LABELS[k])
            if any("nf_voi_pct" in r for r in rs):
                ax_v.plot(xs, [r.get("nf_voi_pct", np.nan) for r in rs], linestyle="--" if joined else "none", marker=mk,
                          mfc="none", ms=ms, color=KCOL[k], lw=1)
        for r in done:                                    # the same against the widest angular gap, every selection
            gap = (ai.largest_gap(r["stops"], n, circ) + 1) * step
            mk = {"random": ".", "custom": "*", "blocks": "s", "leave_out": "d"}.get(r["kind"], "o")
            ms = 9 if mk == "*" else 5
            ax_n.plot(gap, r["voi_pct"], marker=mk, ms=ms, color=KCOL[r["kind"]])
            if "nf_voi_pct" in r:
                ax_n.plot(gap, r["nf_voi_pct"], marker=mk, ms=ms, mfc="none", color=KCOL[r["kind"]])
        for ax in (ax_v, ax_n):
            ax.axhline(0, color="k", lw=0.8)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
            ax.set_ylabel("VOI total vs all stops (%)", fontsize=8)
        short = self._dwell_frac() < 1.0
        ax_v.set_title((f"{self.sel_dwell.value():.2f} s per stop against all stops at {t0:.2f} s" if short else
                        "Difference from all stops") + " (filled: measured, open: noise-free)", fontsize=9)
        ax_v.set_xlabel("stops used", fontsize=8)
        ax_v.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_n.set_xlabel("widest angle between neighbouring used stops (deg)", fontsize=8)
        if kinds:
            ax_v.legend(fontsize=6.5, ncol=2)
        else:
            ax_v.text(0.5, 0.5, "Press 'Reconstruct selections'", ha="center", va="center", transform=ax_v.transAxes)
        if ax_l is not None:
            ctr = [float(np.setdiff1d(np.arange(n), r["stops"]).mean()) + 1 for r in lo]
            wdt = max(n - lo[0]["n"], 1) * 0.4
            ax_l.bar(np.array(ctr) - wdt / 2, [r["voi_pct"] for r in lo], wdt, color=KCOL["leave_out"], label="measured data")
            if any("nf_voi_pct" in r for r in lo):
                ax_l.bar(np.array(ctr) + wdt / 2, [r.get("nf_voi_pct", np.nan) for r in lo], wdt, color="0.5",
                         label="noise-free")
            ax_l.axhline(0, color="k", lw=0.8)
            ax_l.set_xlim(0.5, n + 0.5)
            ax_l.set_xlabel("position of the block that was left out (stop)", fontsize=8)
            ax_l.set_ylabel("VOI total (%)", fontsize=8)
            ax_l.set_title("One block left out: effect by its position", fontsize=9)
            ax_l.legend(fontsize=6.5)
            ax_l.grid(alpha=0.3)
            ax_l.tick_params(labelsize=7)
        self.sel_plot.canvas.draw_idle()

        for r in rows:
            i = self.sel_table.rowCount()
            self.sel_table.insertRow(i)
            g = ai.largest_gap(r["stops"], n, circ)
            vals = [r["name"], str(r["n"]), ai.format_stops(r["stops"]),
                    f"{g} skipped ({(g + 1) * step:.1f} deg)" if g else "none",
                    f"{r['n'] * r['dwell_s'] / 60:.1f} min ({100 * r['n'] * r['dwell_s'] / (n * t0):.0f}%)",
                    _fmt(r, "voi_pct"), _fmt(r, "nf_voi_pct"), _fmt(r, "peak_pct"), _fmt(r, "voi_nrmse_pct", ".2f"),
                    _fmt(r, "nf_voi_nrmse_pct", ".2f"), _fmt(r, "image_rms_pct", ".2f"), _fmt(r, "rethresh_pct"),
                    _fmt(r, "bound_pct", ".2f"), _fmt(r, "half_bias_pct"), _fmt(r, "half_sd_pct", ".2f"),
                    (_fmt(r, "half_paired_pct") + (f" +/- {r['half_paired_se_pct']:.2f}"
                                                   if r.get("half_paired_se_pct") else ""))]
            for j, s in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(s)
                if j == 0:
                    it.setToolTip(r["note"])
                self.sel_table.setItem(i, j, it)
        self.sel_table.resizeColumnsToContents()
        self.sel_table.setColumnWidth(2, min(self.sel_table.columnWidth(2), 260))
        self.sel_lbl.setHtml(self._selection_summary(rows, lo))
        self._draw_selection_images()

    def _selection_summary(self, rows, lo) -> str:
        done = [r for r in rows if r["done"] and r["kind"] not in ("all", "leave_out")]
        if not done and not lo:
            return ("Coloured cells are the stops each selection uses. Press <b>Reconstruct selections</b> to reconstruct "
                    "each one and compare it with the reconstruction from all stops.")
        short = {"even": "even", "top_info": "highest information", "bound": "lowest bound", "bound_gap": "bound + gap limit",
                 "arc": "one arc", "blocks": "keep/skip", "custom": "custom", "suggested": "suggested"}

        def one(r):
            return f"{r['voi_pct']:+.1f}%" + (f" (noise-free {r['nf_voi_pct']:+.1f}%)" if "nf_voi_pct" in r else "")

        lines = []
        for k in sorted({r["n"] for r in done}, reverse=True):
            parts = [f"{r['name'] if r['kind'] in ('custom', 'blocks') else short[r['kind']]} {one(r)}"
                     for r in done if r["n"] == k and r["kind"] in short]
            rnd = [r["voi_pct"] for r in done if r["n"] == k and r["kind"] == "random"]
            if rnd:
                parts.append(f"random {min(rnd):+.1f} to {max(rnd):+.1f}%")
            lines.append(f"<b>{k} stops</b>: " + "; ".join(parts))
        if lo:
            v = [r["voi_pct"] for r in lo]
            w = max(lo, key=lambda r: abs(r["voi_pct"]))
            lines.append(f"<b>One block left out</b>: VOI total changes by {min(v):+.2f} to {max(v):+.2f}%; largest effect "
                         f"{w['name']} ({one(w)}).")
        t0, f = self._acq_s(), self._dwell_frac()
        if self.sel_all_half and any("half_sd_pct" in r for r in done):
            a = self.sel_all_half
            lines.append(f"<b>Pairs at {a.get('pair_dwell', 0.5) * t0:.2f} s per stop, all stops</b>: bias "
                         f"{a['half_bias_pct']:+.2f}%, SD {a['half_sd_pct']:.2f}% from {a['n_pairs']} pair(s)"
                         + (" (rough; use 10+)." if a["n_pairs"] < 10 else "."))
        if f < 1.0:
            lines.append(f"<b>{f * t0:.2f} s per stop</b>: the counts were thinned from the acquired {t0:.2f} s (one random "
                         f"draw, seed {self.sel_seed.value()}); every selection takes its stops from that one shorter "
                         f"scan. A single draw carries its own noise: use <i>Independent pairs</i> for the SD.")
        lines.append(("VOI total is relative to the reconstruction from all stops at the full acquired dwell. " if f < 1.0
                      else "VOI total is relative to the reconstruction from all stops. ")
                     + "<i>Measured data</i>: the scan without the other stops, so it includes having fewer counts. "
                     "<i>Noise-free</i>: the effect of the angular sampling alone (the same at every dwell).")
        return "<br>".join(lines)

    # ================================================================== images
    def _fill_image_combo(self, rows):
        cur = self.img_combo.currentText()
        names = [r["name"] for r in rows if r["done"] and r.get("vol") is not None and r["kind"] != "all"]
        self.img_combo.blockSignals(True)
        self.img_combo.clear()
        self.img_combo.addItems(names)
        if cur in names:
            self.img_combo.setCurrentText(cur)
        self.img_combo.blockSignals(False)

    def _show_selection_images(self, row, _col):
        if 0 <= row < len(self.sel_list):
            i = self.img_combo.findText(self.sel_list[row].name)
            if i >= 0:
                self.img_combo.setCurrentIndex(i)
                self.tabs.setCurrentWidget(self.tab_img)

    def _draw_selection_images(self):
        fig = self.img_plot.fig
        fig.clear()
        name = self.img_combo.currentText()
        r = next((r for r in self._sel_rows() if r["name"] == name and r.get("vol") is not None), None)
        if self.state is None or r is None:
            fig.text(0.5, 0.5, "Reconstruct selections, then pick one here (or double-click a row of the table).",
                     ha="center", va="center")
            self.img_plot.canvas.draw_idle()
            return
        ref, tg, vol = self.state["ref"], self.state["target"], r["vol"]
        z, y, x = (int(round(c)) for c in np.array(np.nonzero(tg)).mean(axis=1))
        nz, ny, nx = ref.shape
        half = 24 if self.img_zoom.isChecked() else max(ny, nx)
        y0, y1, x0, x1 = max(y - half, 0), min(y + half + 1, ny), max(x - half, 0), min(x + half + 1, nx)
        vmax = float(ref.max())
        diff = vol - ref
        dmax = max(float(np.abs(diff).max()), 1e-9)
        axes = fig.subplots(3, 3, height_ratios=[y1 - y0, nz, nz])
        cuts = ((lambda a: a[z, y0:y1, x0:x1], f"axial (row {z})"), (lambda a: a[:, y, x0:x1], "coronal"),
                (lambda a: a[:, y0:y1, x], "sagittal"))
        for i, (cut, lab) in enumerate(cuts):
            for j, (im, title) in enumerate(((ref, "All stops"), (vol, name), (diff, "Difference"))):
                a = axes[i, j]
                if j < 2:
                    a.imshow(cut(im), cmap="gray_r", vmin=0, vmax=vmax, interpolation="nearest", aspect="equal")
                    m = cut(tg)
                    if m.any():
                        a.contour(m.astype(float), levels=[0.5], colors="red", linewidths=0.8)
                else:
                    a.imshow(cut(im), cmap="RdBu_r", vmin=-dmax, vmax=dmax, interpolation="nearest", aspect="equal")
                a.set_xticks([])
                a.set_yticks([])
                if i == 0:
                    a.set_title(title, fontsize=9)
                if j == 0:
                    a.set_ylabel(lab, fontsize=8)
        fig.suptitle(f"{name}: stops {ai.format_stops(r['stops'])}\nVOI total {r['voi_pct']:+.2f}%, peak "
                     f"{r['peak_pct']:+.2f}%, whole-image difference {r['image_rms_pct']:.1f}% RMS; difference scale "
                     f"+/-{100 * dmax / vmax:.0f}% of the reference maximum", fontsize=9)
        self.img_plot.canvas.draw_idle()

    # ================================================================== export
    def save_selection_csv(self, folder: Path, stamp: str) -> str | None:
        rows = [r for r in self._sel_rows() if r["done"]]
        if len(rows) < 2:
            return None
        info, t0 = self.state["info"], self._acq_s()
        n = info.n_stops
        circ = ai.stops_circular(info.angle_deg)
        keys = ["voi_pct", "nf_voi_pct", "peak_pct", "voi_nrmse_pct", "nf_voi_nrmse_pct", "image_rms_pct", "nf_image_rms_pct",
                "rethresh_pct", "bound_pct", "half_bias_pct", "half_sd_pct", "half_paired_pct", "half_paired_se_pct", "n_pairs"]
        name = f"angle_selections_{stamp}.csv"
        with open(folder / name, "w", newline="") as fh:
            w = csv.writer(fh)
            keys.append("pair_dwell_s")
            w.writerow(["selection", "rule", "n_stops", "stops", "largest_gap_stops", "seconds_per_stop", "scan_time_s"]
                       + keys)
            for r in rows:
                r = {**r, "pair_dwell_s": r["pair_dwell"] * t0 if "pair_dwell" in r else ""}
                w.writerow([r["name"], r["kind"], r["n"], ai.format_stops(r["stops"]), ai.largest_gap(r["stops"], n, circ),
                            r["dwell_s"], r["n"] * r["dwell_s"]] + [r.get(k, "") for k in keys])
        return name

    def save_selection_volumes(self):
        """Write reconstructed volumes of chosen selections as DICOM and/or NumPy files: this bed, or all beds joined."""
        title = "Save reconstructed volumes"
        ps = self.cur()
        rows = self._sel_rows() if self.state is not None else []
        if ps is None or not any(r["done"] and r.get("vol") is not None for r in rows):
            QtWidgets.QMessageBox.information(self, title, "Reconstruct the reference first; it and every selection "
                                              "reconstructed after it can then be saved.")
            return
        st = self.state
        cfg = st["cfg"]
        listed = [s.name for s in self.sel_list]
        picked = {listed[i.row()] for i in self.sel_table.selectionModel().selectedRows() if i.row() < len(listed)}
        frame = str(ps.header.get("FrameOfReferenceUID", ""))
        cache = self.__dict__.setdefault("_align_cache", {})
        plan, wb_text, wb_reason = None, "", ""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if ps.path not in cache:                   # header-only scan of the projection file's folder, once per file
                cache[ps.path] = find_recon_alignments(ps.path.parent, frame)
            beds = [b for b in self.sets if str(b.header.get("FrameOfReferenceUID", "")) == frame]
            if len(beds) < 2:
                wb_reason = ("Only one bed of this scan is loaded. Open the folder that holds all the beds to join them "
                             "into one volume.")
            else:
                try:
                    ctx = self.ctx
                    plan = wb.plan_wholebody(beds, (lambda b: wb.ct_rows(ctx.ct(), b, ctx.shift[2]))
                                             if cfg.attenuation else None)
                    for b in plan.beds:
                        wb.match_stops(ps, b.ps, [0])
                    ov = plan.overlaps()
                    wb_text = (f"{len(plan.beds)} beds, {plan.n_slices} slices"
                               + (f", {min(ov)}-slice overlap" if ov and min(ov) > 0 else ""))
                    if len(plan.beds) < 2:
                        plan, wb_reason = None, "; ".join(plan.notes) or "Only one bed can be reconstructed."
                except Exception as exc:  # noqa: BLE001
                    plan, wb_reason = None, f"The beds cannot be joined: {exc}."
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        ref_rows, n_all = st["rows"][1] - st["rows"][0], st["info"].n_stops
        dlg = VolumeExportDialog(
            rows, picked, self, aligns=cache[ps.path], frame_of_reference=frame, start_dir=str(ps.path.parent),
            bed_text=f"{ps.name}, rows {st['rows'][0]}-{st['rows'][1]}", wb_text=wb_text, wb_reason=wb_reason,
            wb_seconds=(lambda rr: wb.estimate_seconds(plan, rr, st["recon_s"], ref_rows, n_all)) if plan else None)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        whole, align = dlg.whole_body(), dlg.alignment()
        chosen = [rows[i] for i in dlg.chosen()]
        want_dcm, want_npy = dlg.dcm_chk.isChecked(), dlg.npy_chk.isChecked()
        if whole and self._thread is not None:
            QtWidgets.QMessageBox.information(self, title, "Another job is running. Wait for it to finish (or cancel it), "
                                              "then save the whole-body volumes.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the volumes (a subfolder is made in it)",
                                                       self._start_dir())
        if not d:
            return
        note, z_shift = "", 0.0
        try:
            if self.ctx.ct_files:
                c = self.ctx.ct()
                center = (c.center_xy[0] + self.ctx.shift[0], c.center_xy[1] + self.ctx.shift[1])
                z_shift = float(self.ctx.shift[2])
            else:
                center = rotation_axis_xy(ps)
                note = "No CT was loaded: the in-plane position is taken from the table height and is approximate."
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out = Path(d) / f"angle_volumes_{stamp}"
            if not whole:
                index = ai.export_volumes(out, ps, chosen, rows=st["rows"], center_xy=center, cfg=cfg,
                                          dwell_s=self._acq_s(), n_stops_total=n_all, z_shift=z_shift, dicom=want_dcm,
                                          numpy=want_npy, stamp=stamp, position_note=note, align=align)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, title, f"Could not save the volumes: {exc}")
            return
        if align is not None:
            note = f"DICOM position as the scanner reconstruction '{align.label()}'."
        if not whole:
            self.job_lbl.setText(f"Saved {len(index)} volume(s) and volumes_index.csv in {out}" + (f". {note}" if note else ""))
            return

        ctx = self.ctx
        sels = [{"name": r["name"], "kind": r["kind"], "stops": r["stops"],
                 "dwell": min(r["dwell_s"] / max(r["acquired_s"], 1e-9), 1.0)} for r in chosen]
        seed = self.sel_seed.value()
        pos_note = "" if align is not None else note

        def job(progress, log, cancel):
            res = wb.reconstruct_wholebody(ctx, beds, cfg, sels, ps, progress=progress, cancel=cancel, log=log,
                                           seed=seed)
            p = res["plan"]
            t_top = (p.top.frame_duration_ms or 0.0) / 1000.0
            for it in res["items"]:
                if t_top:
                    it["dwell_s"], it["acquired_s"] = it["dwell"] * t_top, t_top
                others = [f"{name} {ai.format_stops(sp)}" for name, sp in it["bed_stops"].items() if name != ps.name]
                it["comment"] = ("Beds, head first: " + ", ".join(b.ps.name for b in p.beds) + "; overlapping slices "
                                 "cross-faded. The stops are those of " + ps.name
                                 + ("; same gantry angles on " + "; ".join(others) if others else "") + ".")
            log("Writing the volumes ...")
            t = p.top.frame_duration_ms
            index = ai.export_volumes(
                out, p.top, res["items"], rows=p.rows, center_xy=center, cfg=cfg, dwell_s=t / 1000.0 if t else None,
                n_stops_total=n_all, z_shift=z_shift, dicom=want_dcm, numpy=want_npy, stamp=stamp, position_note=pos_note,
                align=align, title="Whole body", prefix="WB_",
                rows_text=f"{len(p.beds)} beds joined into {p.n_slices} slices")
            return {"index": index, "plan": p}

        def done(res):
            p = res["plan"]
            extra = ("  " + "; ".join(p.notes) + ".") if p.notes else ""
            self.job_lbl.setText(f"Saved {len(res['index'])} whole-body volume(s) ({len(p.beds)} beds, {p.n_slices} slices) "
                                 f"and volumes_index.csv in {out}" + (f". {note}" if note else "") + extra)

        self.start_job(job, done, "Reconstructing all beds ...")
