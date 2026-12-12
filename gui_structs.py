"""RT structure sets in the tools: loading, choosing the organs, and the table of organ statistics per reconstruction.

Mixed into the main windows of both tools, which provide self.ctx (pipeline.ReconContext), self.ct_for (frame of
reference of the loaded CT), self.sets and self._start_dir().
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets

import rtstruct as rs

NO_RS = "Structures: none"
ORGAN_HINT = ("Load an RT structure set drawn on the CT (section 3). Every reconstruction made after that adds a column "
              "here, so the organs can be compared between reconstruction settings.")
# (label, key of rtstruct.organ_stats, number format)
ORGAN_METRICS = (
    ("Voxel spread in the organ, CoV %", "cov_pct", "{:.1f}"),
    ("CoV % without the outer voxel layer", "core_cov_pct", "{:.1f}"),
    ("Mean", "mean", "{:.4g}"),
    ("SD of the voxels", "sd", "{:.4g}"),
    ("Total", "total", "{:.4g}"),
    ("Maximum", "max", "{:.4g}"),
    ("Mean, % difference from the reference", "mean_diff_pct", "{:+.1f}"),
    ("Voxel difference from the reference, RMS %", "voxel_diff_rms_pct", "{:.1f}"),
)
ORGAN_CSV = ("run", "bed", "image", "settings", "unit", "organ", "voxels", "volume_ml", "mean", "sd", "cov_pct",
             "core_voxels", "core_mean", "core_cov_pct", "total", "max", "ref_mean", "mean_diff_pct", "voxel_diff_rms_pct")


def describe_cfg(cfg) -> str:
    """Short text of the reconstruction settings, for a table heading."""
    f = cfg.filter_spec()
    corr = "+".join(c for c, on in (("AC", cfg.attenuation), ("SC", cfg.scatter), ("RR", cfg.psf)) if on) or "no corrections"
    if f.kind == "none" or (f.kind == "gaussian" and f.fwhm_mm <= 0):
        filt = "no filter"
    else:
        filt = f"{f.fwhm_mm:g} mm Gaussian" if f.kind == "gaussian" else f.label()
    return f"{cfg.iterations} it x {cfg.subsets} sub, {filt}, {corr}" + (f", k {cfg.scatter_k:g}" if cfg.scatter else "")


class RoiDialog(QtWidgets.QDialog):
    """Tick the ROIs of a structure set that are to be used as organ VOIs."""

    def __init__(self, ss: rs.StructureSet, picked, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Organs of the structure set")
        self.resize(560, 480)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel("Tick the structures to use as organ VOIs. Structures of type EXTERNAL (the body "
                                     "outline), SUPPORT and the like start unticked."))
        self.rois = [r for r in ss.rois if r.planes]
        self.table = QtWidgets.QTableWidget(len(self.rois), 4)
        self.table.setHorizontalHeaderLabels(["Structure", "Type", "Contour planes", "From - to along the body, mm"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        picked = set(picked)
        for i, r in enumerate(self.rois):
            it = QtWidgets.QTableWidgetItem(r.name)
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked if r.name in picked else QtCore.Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, it)
            z0, z1 = r.z_range
            for c, text in enumerate((r.kind or "-", str(len(r.planes)), f"{z0:.0f} to {z1:.0f}"), 1):
                self.table.setItem(i, c, QtWidgets.QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Organs", lambda r: r.is_organ), ("All", lambda r: True), ("None", lambda r: False)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _c=False, fn=fn: self._tick(fn))
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _tick(self, fn):
        for i, r in enumerate(self.rois):
            self.table.item(i, 0).setCheckState(QtCore.Qt.CheckState.Checked if fn(r) else QtCore.Qt.CheckState.Unchecked)

    def names(self) -> list[str]:
        return [r.name for i, r in enumerate(self.rois)
                if self.table.item(i, 0).checkState() == QtCore.Qt.CheckState.Checked]


class StructuresMixin:
    TITLE = "Structure set"

    # ================================================================== loading
    def _build_struct_row(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        self.rs_lbl = QtWidgets.QLabel(NO_RS)
        self.rs_lbl.setWordWrap(True)
        self.rs_lbl.setToolTip("Organ contours of an RT structure set (RTSTRUCT) drawn on the CT. They are placed on the "
                               "SPECT grid through the CT, and each organ becomes a VOI.")
        btn = QtWidgets.QToolButton()
        btn.setText("Structures...")
        btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(btn)
        menu.addAction("Load an RT structure set (RTSTRUCT file)...", self.choose_structures)
        self._rs_pick = menu.addAction("Choose the organs...", self.choose_organs)
        self._rs_drop = menu.addAction("Remove the structures", self.remove_structures)
        btn.setMenu(menu)
        row.addWidget(self.rs_lbl, 1)
        row.addWidget(btn)
        self._update_struct_label()
        return row

    def _update_struct_label(self):
        ss = self.ctx.structures
        for a in (self._rs_pick, self._rs_drop):
            a.setEnabled(ss is not None)
        if ss is None:
            self.rs_lbl.setText(NO_RS)
            return
        names = list(self.ctx.organ_names or ss.names())
        self.rs_lbl.setText(f"Structures: {len(names)} organ(s): " + ", ".join(names[:5]) + (", ..." if len(names) > 5 else ""))

    def choose_structures(self):
        if not self.ctx.ct_files:
            QtWidgets.QMessageBox.information(self, self.TITLE, "Select the CT folder first: the contours are placed on "
                                              "the SPECT grid through the CT they were drawn on.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "RT structure set (RTSTRUCT)", self._start_dir(),
                                                        "DICOM files (*.dcm *.DCM *.ima *.IMA);;All files (*)")
        if path:
            self._load_structures(Path(path), quiet=False)

    def choose_organs(self):
        ss = self.ctx.structures
        if ss is None:
            return
        dlg = RoiDialog(ss, self.ctx.organ_names or ss.names(), self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        if not dlg.names():
            self.remove_structures()
            return
        self.ctx.set_structures(ss, dlg.names())
        self._update_struct_label()
        self._structures_changed()

    def remove_structures(self):
        self.ctx.set_structures(None)
        self._update_struct_label()
        self._structures_changed()

    def _load_structures(self, path: Path, quiet: bool) -> bool:
        """Load a structure set; `quiet` (found next to the CT): no questions, organs only, wrong frame is skipped."""
        try:
            ss = rs.load_structure_set(path)
        except Exception as exc:  # noqa: BLE001
            if not quiet:
                QtWidgets.QMessageBox.warning(self, self.TITLE, f"Could not read the structure set: {exc}")
            return False
        usable = ss.names(organs_only=False)
        if not usable:
            if not quiet:
                QtWidgets.QMessageBox.information(self, self.TITLE, "That structure set holds no closed contours in "
                                                  "axial planes.")
            return False
        ct_for = getattr(self, "ct_for", "") or ""
        if ss.frame_of_reference and ct_for and ss.frame_of_reference != ct_for:
            if quiet:
                return False
            ans = QtWidgets.QMessageBox.question(
                self, self.TITLE, "The structure set was drawn in another frame of reference than the loaded CT, so "
                "where its contours lie in this CT is unknown. Use it as if they were aligned?")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        names = ss.names() or usable
        if not quiet:
            dlg = RoiDialog(ss, names, self)
            if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted or not dlg.names():
                return False
            names = dlg.names()
        self.ctx.set_structures(ss, names)
        self._update_struct_label()
        self._structures_changed()
        return True

    def _detect_structures(self):
        """Look for a structure set of the loaded CT next to the CT and the projections (as the CT itself is found)."""
        if self.ctx.structures is not None or not self.ctx.ct_files:
            return
        folders = sorted({Path(f).parent for f in self.ctx.ct_files} | {ps.path.parent for ps in self.sets})
        for f in rs.find_structure_sets(folders):
            if self._load_structures(f, quiet=True):
                return

    def _after_ct_changed(self):
        """Call when self.ctx was replaced: the structures went with the old context."""
        self._update_struct_label()
        self._detect_structures()
        if self.ctx.structures is None:
            self._structures_changed()

    def _structures_changed(self):
        """Hook: the organs in use changed."""

    # ================================================================== organ statistics of reconstructions
    def _init_organ_runs(self):
        self.organ_runs: list[dict] = []

    def _build_organs_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Show"))
        self.org_metric = QtWidgets.QComboBox()
        for label, key, _fmt in ORGAN_METRICS:
            self.org_metric.addItem(label, key)
        self.org_metric.setToolTip(
            "CoV: SD of the voxel values inside the organ in % of their mean. It holds the image noise, the uptake pattern "
            "of the organ and its edge.\nWithout the outer voxel layer the edge no longer contributes.\n"
            "The differences from the reference exist for thinned reconstructions only: the RMS voxel difference holds "
            "what the thinned image does not share with the reference, its added noise.")
        self.org_metric.currentIndexChanged.connect(lambda _i: self._fill_organs())
        top.addWidget(self.org_metric)
        self.org_rel = QtWidgets.QCheckBox("as % change from the first column")
        self.org_rel.toggled.connect(lambda _on: self._fill_organs())
        top.addWidget(self.org_rel)
        top.addStretch(1)
        for text, fn in (("Clear columns", self.clear_organ_runs), ("Save CSV...", self.save_organ_csv)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _c=False, fn=fn: fn())
            top.addWidget(b)
        v.addLayout(top)
        self.org_table = QtWidgets.QTableWidget(0, 0)
        self.org_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.org_table, 1)
        self.org_note = QtWidgets.QLabel(ORGAN_HINT)
        self.org_note.setWordWrap(True)
        v.addWidget(self.org_note)
        self.organs_tab = w
        return w

    def add_organ_run(self, bed: str, image: str, cfg, unit: str, rows: list[dict]):
        """One reconstruction's organ statistics (rtstruct.organ_stats rows) as a new column of the Organs table."""
        if not rows:
            return
        self.organ_runs.append({"run": len(self.organ_runs) + 1, "bed": bed, "image": image, "settings": describe_cfg(cfg),
                                "unit": unit, "rows": rows})
        self._fill_organs()

    def clear_organ_runs(self):
        self.organ_runs = []
        self._fill_organs()

    def _organ_bed(self) -> str | None:
        ps = self.cur() if hasattr(self, "cur") else None
        return ps.name if ps is not None else None

    def _fill_organs(self):
        if not hasattr(self, "org_table"):
            return
        bed = self._organ_bed()
        runs = [r for r in self.organ_runs if bed is None or r["bed"] == bed]
        key = self.org_metric.currentData()
        fmt = next(f for _l, k, f in ORGAN_METRICS if k == key)
        rel = self.org_rel.isChecked()
        organs: list[str] = []
        for r in runs:
            organs += [x["organ"] for x in r["rows"] if x["organ"] not in organs]
        t = self.org_table
        t.clear()
        t.setRowCount(len(organs))
        t.setColumnCount(2 + len(runs))
        t.setHorizontalHeaderLabels(["Organ", "Volume, mL"] + [f"{r['run']}: {r['image']}\n{r['settings']}" for r in runs])
        first: dict[str, float] = {}
        for i, name in enumerate(organs):
            t.setItem(i, 0, QtWidgets.QTableWidgetItem(name))
            for c, r in enumerate(runs):
                x = next((x for x in r["rows"] if x["organ"] == name), None)
                if x is None:
                    continue
                if t.item(i, 1) is None:
                    t.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{x['volume_ml']:.1f}"))
                val = x.get(key)
                if val is None or val != val:
                    text = "-"
                elif rel:
                    base = first.setdefault(name, val)
                    text = f"{100.0 * (val / base - 1.0):+.1f}" if base else "-"
                else:
                    text = fmt.format(val)
                it = QtWidgets.QTableWidgetItem(text)
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                t.setItem(i, 2 + c, it)
        t.resizeColumnsToContents()
        if not self.organ_runs:
            self.org_note.setText(ORGAN_HINT)
        else:
            units = sorted({r["unit"] for r in runs})
            self.org_note.setText(
                f"{len(runs)} reconstruction(s) of {bed or 'the loaded beds'}; values in {', '.join(units) or '-'} "
                "(totals: x voxels). The organs are the CT contours on the SPECT grid: a voxel belongs to an organ when at "
                "least half of it lies inside the contour. The CoV holds noise, uptake pattern and edge, so compare "
                "columns and not organs.")

    def save_organ_csv(self):
        if not self.organ_runs:
            QtWidgets.QMessageBox.information(self, self.TITLE, "There are no organ statistics yet.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the organ statistics", str(Path(self._start_dir()) / f"organ_statistics_{time.strftime('%Y%m%d_%H%M%S')}.csv"),
            "CSV (*.csv)")
        if path:
            write_organ_csv(path, self.organ_runs)


def write_organ_csv(path, runs: list[dict]):
    """Every organ of every run as one row (no patient information: bed name, settings and ROI names only)."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ORGAN_CSV), extrasaction="ignore")
        w.writeheader()
        for r in runs:
            for x in r["rows"]:
                w.writerow({"run": r["run"], "bed": r["bed"], "image": r["image"], "settings": r["settings"],
                            "unit": r["unit"], **{k: ("" if isinstance(v, float) and np.isnan(v) else v) for k, v in x.items()}})
