"""Batch protocol study dialog of the angle tool: pick a mix of seconds per stop and numbers of stops, run, get a report."""
from __future__ import annotations

import time
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

import protocol_study as st
import study_report


def _list(text: str, cast=float) -> list:
    out = []
    for tok in text.replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            v = cast(float(tok))
            if v not in out:
                out.append(v)
    return out


class StudyDialog(QtWidgets.QDialog):
    """Collects a StudyConfig and an output folder.  `acquired_s` and `n_stops` describe the loaded scan."""

    def __init__(self, parent, acquired_s: float, n_stops: int, n_beds: int, recon_note: str, unit_s: float | None,
                 out_dir: str = "", organs: tuple = ()):
        super().__init__(parent)
        self.setWindowTitle("Batch protocol study")
        self.t0, self.n, self.unit_s = acquired_s, n_stops, unit_s
        self.resize(760, 720)
        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            f"Every ticked combination is made from the loaded scan ({n_stops} stops at {acquired_s:.2f} s, {n_beds} bed(s)), "
            "reconstructed as a whole-body volume several times with independent draws, and compared with the full scan. "
            "Results are written as tables, figures and a report.<br><b>Reconstruction:</b> " + recon_note)
        intro.setWordWrap(True)
        v.addWidget(intro)
        form = QtWidgets.QFormLayout()
        halves = [round(acquired_s / k, 2) for k in (1, 2, 4, 8)]
        self._prev_axes: tuple | None = None
        self.dwell_edit = QtWidgets.QLineEdit(", ".join(f"{t:g}" for t in halves))
        self.dwell_edit.setToolTip("Seconds per stop to test, separated by commas. Values above the acquired dwell need "
                                   "the combined or the simulated data below.")
        form.addRow("Seconds per stop", self.dwell_edit)
        self.stops_edit = QtWidgets.QLineEdit(", ".join(str(k) for k in dict.fromkeys(max(n_stops // d, 2) for d in (1, 2, 3, 4))))
        self.stops_edit.setToolTip("Numbers of evenly spaced gantry stops to test, separated by commas.")
        form.addRow("Gantry stops", self.stops_edit)
        srow = QtWidgets.QHBoxLayout()
        self.src_chks = {}
        for key, text, tip in (
                ("measured", "Measured (thinning)", "The acquired counts of the chosen stops, thinned to the shorter dwell. "
                 "Up to the acquired dwell."),
                ("combined", "Combined stops", "The counts of neighbouring stops are added onto fewer stops, corrected for the "
                 "change between the angles: real counts only. Stops must divide the acquired number; the dwell can reach "
                 "the acquired dwell times the number of stops combined."),
                ("simulated", "Simulated", "Poisson draws from the smoothed projections, at any dwell, also above the "
                 "acquired one. Compared with the reconstruction of the smoothed projections.")):
            c = QtWidgets.QCheckBox(text)
            c.setToolTip(tip)
            c.setChecked(key == "measured")
            c.toggled.connect(lambda _b: self._rebuild())
            srow.addWidget(c)
            self.src_chks[key] = c
        self.overlap_chk = QtWidgets.QCheckBox("also where measured data exist (check)")
        self.overlap_chk.setToolTip("Runs the combined and simulated data also at dwells the measured data can give, so the "
                                    "report can compare the three. Unticked: only above the acquired dwell.")
        self.overlap_chk.setChecked(True)
        self.overlap_chk.toggled.connect(lambda _b: self._rebuild())
        srow.addWidget(self.overlap_chk)
        srow.addStretch(1)
        form.addRow("Data from", srow)
        self.outline_chk = QtWidgets.QCheckBox("Outline check: draw the VOIs on each short scan's augmented image")
        self.outline_chk.setToolTip(
            "Tests working from a short scan alone: the lesions are looked for on the augmented image of the short scan\n"
            "(its projections smoothed, then reconstructed) and the numbers are taken from the short scan inside the VOIs\n"
            "drawn there. Compared with VOIs drawn on the short scan's own image and with the VOIs of the reference.\n"
            "Applies to the measured protocols and doubles their work.")
        self.outline_chk.toggled.connect(lambda _b: self._estimate())
        form.addRow("", self.outline_chk)
        self.organs_chk = QtWidgets.QCheckBox(
            f"Organ VOIs from the structure set ({len(organs)}: {', '.join(organs[:4])}{', ...' if len(organs) > 4 else ''})"
            if organs else "Organ VOIs from a structure set (none loaded: Structures... in section 1)")
        self.organs_chk.setToolTip(
            "Adds every organ of the RT structure set as a VOI: bias and SD of its total for each protocol, and the voxel "
            "noise inside it.\nThe organs count with the hot-spot VOIs against the tolerance. Adding them to a finished "
            "study reconstructs the protocols again; the reference is kept.")
        self.organs_chk.setEnabled(bool(organs))
        self.organs_chk.setChecked(bool(organs))
        form.addRow("", self.organs_chk)
        v.addLayout(form)
        v.addWidget(QtWidgets.QLabel("Tick the combinations to run (rows: stops, columns: seconds per stop):"))
        self.grid = QtWidgets.QTableWidget()
        self.grid.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        v.addWidget(self.grid, 1)
        row = QtWidgets.QHBoxLayout()
        for lab, state in (("Tick all", True), ("Untick all", False)):
            b = QtWidgets.QPushButton(lab)
            b.clicked.connect(lambda _c, s=state: self._set_all(s))
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.custom_edit = QtWidgets.QPlainTextEdit()
        self.custom_edit.setMaximumHeight(60)
        self.custom_edit.setPlaceholderText("Optional own stop sets, one per line, run at every seconds-per-stop value, "
                                            "e.g.\nfront arc = 1-7, 11-20, 31-48")
        v.addWidget(self.custom_edit)

        form2 = QtWidgets.QFormLayout()
        self.draws = QtWidgets.QSpinBox()
        self.draws.setRange(1, 200)
        self.draws.setValue(5)
        self.draws.setToolTip("Independent draws of each shortened protocol. More draws give a better noise estimate: the "
                              "uncertainty of an SD from n draws is about 1/sqrt(2(n-1)).")
        form2.addRow("Draws per protocol", self.draws)
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2 ** 31 - 1)
        self.seed.setValue(12345)
        form2.addRow("Seed", self.seed)
        tol = QtWidgets.QHBoxLayout()
        self.tol_bias, self.tol_sd = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for w, val in ((self.tol_bias, 5.0), (self.tol_sd, 10.0)):
            w.setRange(0.1, 100.0)
            w.setDecimals(1)
            w.setSuffix(" %")
            w.setValue(val)
        tol.addWidget(QtWidgets.QLabel("bias within"))
        tol.addWidget(self.tol_bias)
        tol.addWidget(QtWidgets.QLabel("noise SD within"))
        tol.addWidget(self.tol_sd)
        tol.addStretch(1)
        form2.addRow("VOI tolerance", tol)
        self.save_vol = QtWidgets.QCheckBox("NumPy (volumes/)")
        self.save_vol.setToolTip("Writes the reference and the first draw of each protocol as .npy files (slices x rows x "
                                 "columns, counts per view per voxel) into the subfolder volumes of the results folder.")
        self.save_dcm = QtWidgets.QCheckBox("DICOM for a viewer (volumes_dicom/)")
        self.save_dcm.setToolTip("Writes the same volumes as DICOM. These files carry the header of the scan, including "
                                 "the patient's identity,\nunlike everything else in the results folder: leave that "
                                 "subfolder out of anything you share.")
        self.save_vol.setChecked(True)
        vrow = QtWidgets.QHBoxLayout()
        vrow.addWidget(self.save_vol)
        vrow.addWidget(self.save_dcm)
        vrow.addStretch(1)
        form2.addRow("Save reconstructed volumes", vrow)
        orow = QtWidgets.QHBoxLayout()
        self.out_edit = QtWidgets.QLineEdit(out_dir)
        self.out_edit.setPlaceholderText("Folder for the results (a study is continued if the folder already holds one)")
        ob = QtWidgets.QPushButton("Browse...")
        ob.clicked.connect(self._browse)
        orow.addWidget(self.out_edit, 1)
        orow.addWidget(ob)
        form2.addRow("Results folder", orow)
        v.addLayout(form2)
        self.est = QtWidgets.QLabel("")
        self.est.setWordWrap(True)
        v.addWidget(self.est)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Run study")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        for w in (self.dwell_edit, self.stops_edit):
            w.editingFinished.connect(self._rebuild)
        self.grid.itemChanged.connect(lambda _i: self._estimate())
        self.draws.valueChanged.connect(lambda _v: self._estimate())
        self.custom_edit.textChanged.connect(self._estimate)
        self._rebuild()

    # ------------------------------------------------------------------
    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the study results", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def _sources(self) -> tuple:
        return tuple(k for k, c in self.src_chks.items() if c.isChecked())

    def _axes(self):
        top = self.t0 * 1.005 if self._sources() in ((), ("measured",)) else self.t0 * 1000.0
        secs = sorted((t for t in _list(self.dwell_edit.text()) if 0 < t <= top), reverse=True)
        stops = sorted((k for k in _list(self.stops_edit.text(), int) if 2 <= k <= self.n), reverse=True)
        return secs, stops

    def _base(self, **kw) -> st.StudyConfig:
        return st.StudyConfig(realizations=self.draws.value(), seed=self.seed.value(), tol_bias_pct=self.tol_bias.value(),
                              tol_sd_pct=self.tol_sd.value(), save_volumes=self.save_vol.isChecked(),
                              save_dicom=hasattr(self, "save_dcm") and self.save_dcm.isChecked(),
                              sources=self._sources() or ("measured",), overlap_check=self.overlap_chk.isChecked(),
                              outline_check=hasattr(self, "outline_chk") and self.outline_chk.isChecked(),
                              organs=hasattr(self, "organs_chk") and self.organs_chk.isChecked(), **kw)

    def _made_by(self, t: float, k: int) -> list[str]:
        """Data sources that give a protocol for this cell."""
        try:
            return [p.source for p in st.protocols_for(self._base(dwell_s=(t,), stops=(), pairs=((t, k),)), self.t0, self.n)]
        except ValueError:
            return []

    def _rebuild(self):
        try:
            secs, stops = self._axes()
        except ValueError:
            self.est.setText("Seconds and stops must be numbers separated by commas.")
            return
        old, prev, could = self._ticked(), self._prev_axes, getattr(self, "_could", set())
        self._prev_axes = (secs, stops)
        self._could = set()
        self.grid.blockSignals(True)
        self.grid.clear()
        self.grid.setRowCount(len(stops))
        self.grid.setColumnCount(len(secs))
        self.grid.setHorizontalHeaderLabels([f"{t:g} s" for t in secs])
        self.grid.setVerticalHeaderLabels([f"{k} stops" for k in stops])
        for i, k in enumerate(stops):
            for j, t in enumerate(secs):
                is_ref = k == self.n and self._full(t) and t <= self.t0 * 1.005
                made = self._made_by(t, k)
                tag = "" if made in (["measured"], []) else "  [" + " + ".join(made) + "]"
                it = QtWidgets.QTableWidgetItem(("reference" if is_ref else f"{k * t / 60:.1f} min per bed") + tag
                                                if made or is_ref else "not possible")
                if not made:
                    it.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
                else:
                    self._could.add((t, k))
                    it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                    on = prev is None or (t, k) in old or (t, k) not in could                   # newly possible: on
                    it.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)
                it.setData(QtCore.Qt.ItemDataRole.UserRole, (t, k))
                self.grid.setItem(i, j, it)
        self.grid.resizeColumnsToContents()
        self.grid.blockSignals(False)
        self._estimate()

    def _full(self, t: float) -> bool:
        return t >= st.FULL_DWELL * self.t0

    def _set_all(self, on: bool):
        self.grid.blockSignals(True)
        for i in range(self.grid.rowCount()):
            for j in range(self.grid.columnCount()):
                it = self.grid.item(i, j)
                if it.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable:
                    it.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)
        self.grid.blockSignals(False)
        self._estimate()

    def _ticked(self) -> list[tuple]:
        out = []
        for i in range(self.grid.rowCount()):
            for j in range(self.grid.columnCount()):
                it = self.grid.item(i, j)
                if it is not None and it.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable \
                        and it.checkState() == QtCore.Qt.CheckState.Checked:
                    out.append(tuple(it.data(QtCore.Qt.ItemDataRole.UserRole)))
        return out

    def _custom(self) -> tuple:
        out = []
        for line in self.custom_edit.toPlainText().splitlines():
            line = line.strip()
            if line:
                name, _, text = line.rpartition("=")
                out.append((name.strip(), text.strip()))
        return tuple(out)

    def study(self) -> st.StudyConfig:
        secs, _stops = self._axes()
        ticked = tuple(self._ticked())
        if not ticked and self._custom():                      # only own stop sets: no grid combination at all
            return self._base(dwell_s=tuple(secs), stops=(), pairs=None, custom=self._custom())
        return self._base(dwell_s=tuple(secs), stops=(), pairs=ticked or None, custom=self._custom())

    def _protocols(self) -> list:
        if not self._ticked() and not self._custom():
            return []
        try:
            return st.protocols_for(self.study(), self.t0, self.n)
        except Exception:  # noqa: BLE001  (a half-typed own stop set, ...)
            return []

    def _estimate(self):
        if not hasattr(self, "est"):
            return
        prot = self._protocols()
        n = len(prot)
        units = st.work_units(prot, self.study(), self.n) if prot else 0.0
        txt = f"{n} protocol(s): the work of about {units:.1f} whole-body reconstructions of the full scan"
        if self.unit_s:
            s = units * self.unit_s
            txt += f", roughly {s / 60:.0f} min" if s < 5400 else f", roughly {s / 3600:.1f} h"
        self.est.setText(txt + ". A stopped study continues where it was when run again into the same folder.")

    def _accept(self):
        if not self._ticked() and not self._custom():
            QtWidgets.QMessageBox.information(self, "Batch protocol study", "Tick at least one combination.")
            return
        if not self.out_edit.text().strip():
            QtWidgets.QMessageBox.information(self, "Batch protocol study", "Choose a folder for the results.")
            return
        self.accept()


class StudyMixin:
    """Needs from the window: sets, cur(), ctx, _cfg(), _acq_s(), _check_ready(), start_job(), state, settings, job_lbl."""

    def open_study_dialog(self):
        ps = self.cur()
        if ps is None or not self.sets:
            QtWidgets.QMessageBox.information(self, "Batch protocol study", "Open projection data first.")
            return
        if not self._check_ready(ps):
            return
        cfg = self._cfg()
        corr = [c for c, on in (("CT attenuation", cfg.attenuation), (f"DEW scatter k = {cfg.scatter_k:g}", cfg.scatter),
                                ("resolution recovery", cfg.psf)) if on]
        note = (f"OSEM {cfg.iterations} x {cfg.subsets}, " + (", ".join(corr) or "no corrections")
                + f", {cfg.postfilter_fwhm:g} mm Gaussian (the settings on the left; every bed uses its full row range).")
        unit = None
        if self.state is not None and self.state.get("recon_s"):       # time of one bed's reference -> all beds, all rows
            r0, r1 = self.state["rows"]
            unit = self.state["recon_s"] * 80.0 / max(r1 - r0, 1) * len(self.sets)
        ss = self.ctx.structures
        if ss is not None and not self.ctx.ct_files:
            ss = None
        dlg = StudyDialog(self, self._acq_s(), ps.n_view, len(self.sets), note, unit,
                          str(self.settings.value("study_out", "")),
                          organs=tuple(self.ctx.organ_names or ss.names()) if ss is not None else ())
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        study, out = dlg.study(), Path(dlg.out_edit.text().strip())
        try:
            st.build_protocols(study, ps)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Batch protocol study", str(exc))
            return
        self.settings.setValue("study_out", str(out))
        sets, ctx = list(self.sets), self.ctx
        t0 = time.time()

        def job(progress, log, cancel):
            return st.run_study(ctx, sets, cfg, study, out, ref=ps, progress=progress, cancel=cancel, log=log)

        def done(res):
            best = study_report.best_protocol(res)
            msg = (f"{len(res['protocols'])} protocol(s) in {(time.time() - t0) / 60:.1f} min.\n\n"
                   + (f"Shortest protocol with every VOI within tolerance: {best['protocol']} "
                      f"({best['scan_time_pct_of_reference']:.0f} % of the full scan time)."
                      if best else "No protocol with measured noise kept every VOI within tolerance.")
                   + f"\n\nReport, tables and figures are in\n{out}")
            v = res.get("volumes") or {}
            if v.get("numpy") or v.get("dicom"):
                msg += ("\n\nReconstructed volumes (reference and the first draw of each protocol): "
                        + " and ".join(f"{v[k]} in the subfolder {v['folder_' + k]}" for k in ("numpy", "dicom") if v.get(k))
                        + ".")
            else:
                msg += ("\n\nNo reconstructed volumes were saved. To get them, run the study again into the same folder "
                        "with a format ticked under 'Save reconstructed volumes': only the first draw of each protocol "
                        "is reconstructed again.")
            self.job_lbl.setText(f"Protocol study written to {out}")
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Information, "Batch protocol study", msg, parent=self)
            opn = box.addButton("Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            box.addButton(QtWidgets.QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() is opn:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(out)))

        self.start_job(job, done, "Running the protocol study ...")
