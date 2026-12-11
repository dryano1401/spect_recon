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
                 out_dir: str = ""):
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
        self.dwell_edit.setToolTip("Seconds per stop to test, separated by commas. None may exceed the acquired dwell.")
        form.addRow("Seconds per stop", self.dwell_edit)
        self.stops_edit = QtWidgets.QLineEdit(", ".join(str(k) for k in dict.fromkeys(max(n_stops // d, 2) for d in (1, 2, 3, 4))))
        self.stops_edit.setToolTip("Numbers of evenly spaced gantry stops to test, separated by commas.")
        form.addRow("Gantry stops", self.stops_edit)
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
        self.save_vol = QtWidgets.QCheckBox("Also save the reference and each protocol's first draw as NumPy volumes")
        form2.addRow(self.save_vol)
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

    def _axes(self):
        secs = sorted((t for t in _list(self.dwell_edit.text()) if 0 < t <= self.t0 * 1.005), reverse=True)
        stops = sorted((k for k in _list(self.stops_edit.text(), int) if 2 <= k <= self.n), reverse=True)
        return secs, stops

    def _rebuild(self):
        try:
            secs, stops = self._axes()
        except ValueError:
            self.est.setText("Seconds and stops must be numbers separated by commas.")
            return
        old, prev = self._ticked(), self._prev_axes
        self._prev_axes = (secs, stops)
        self.grid.blockSignals(True)
        self.grid.clear()
        self.grid.setRowCount(len(stops))
        self.grid.setColumnCount(len(secs))
        self.grid.setHorizontalHeaderLabels([f"{t:g} s" for t in secs])
        self.grid.setVerticalHeaderLabels([f"{k} stops" for k in stops])
        for i, k in enumerate(stops):
            for j, t in enumerate(secs):
                is_ref = k == self.n and self._full(t)
                it = QtWidgets.QTableWidgetItem("reference" if is_ref else f"{k * t / 60:.1f} min per bed")
                if is_ref:
                    it.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
                else:
                    it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                    on = prev is None or (t, k) in old or t not in prev[0] or k not in prev[1]    # new rows/columns: on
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
        return st.StudyConfig(dwell_s=tuple(secs), stops=(), pairs=tuple(self._ticked()) or None, custom=self._custom(),
                              realizations=self.draws.value(), seed=self.seed.value(), tol_bias_pct=self.tol_bias.value(),
                              tol_sd_pct=self.tol_sd.value(), save_volumes=self.save_vol.isChecked())

    def _units(self) -> float:
        s = self.study()
        units = 1.0
        for t, k in (s.pairs or ()):
            units += (1 if self._full(t) else s.realizations) * k / self.n
        for _name, text in s.custom:
            try:
                import angle_info as ai
                k = len(ai.parse_stops(text, self.n))
            except Exception:  # noqa: BLE001
                k = self.n
            units += sum((1 if self._full(t) else s.realizations) * k / self.n for t in s.dwell_s)
        return units

    def _estimate(self):
        n = len(self._ticked()) + len(self._custom()) * len(self._axes()[0])
        units = self._units()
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
        dlg = StudyDialog(self, self._acq_s(), ps.n_view, len(self.sets), note, unit,
                          str(self.settings.value("study_out", "")))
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
            self.job_lbl.setText(f"Protocol study written to {out}")
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Information, "Batch protocol study", msg, parent=self)
            opn = box.addButton("Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            box.addButton(QtWidgets.QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() is opn:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(out)))

        self.start_job(job, done, "Running the protocol study ...")
