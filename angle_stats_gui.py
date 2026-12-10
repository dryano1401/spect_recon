"""Projection statistics tab of the angle tool: total counts per energy window, bed, head and projection."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets

import angle_info as ai
import deadtime as dtm
import projstats as pst
import wholebody as wb
from gui import PlotPanel

WIN_COLS = ["Bed", "Energy window", "Total counts", "Per head", "Per projection: mean", "min", "max", "Max pixel",
            "Counts / s", "Total at chosen dwell"]
SEL_COLS = ["Selection", "Stops", "Seconds per stop", "Photopeak counts, this bed", "% of full scan", "Photopeak counts, all beds",
            "Scan time, this bed"]
DT_COLS = ["Bed", "Head", "All-window rate: mean (counts / s)", "max (counts / s)", "Estimated loss: mean %", "max %",
           "Correction factor: mean", "max"]
IMP_COLS = ["Bed", "Rows", "Expected from the counts %", "Whole image total %", "Hot region total %",
            "Voxels in hot region: smallest %", "largest %", "Factor spread between projections %"]


def _n(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


def _table(cols):
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    return t


def _fill(table, rows, bold_rows=()):
    table.setRowCount(0)
    for vals in rows:
        i = table.rowCount()
        table.insertRow(i)
        for j, v in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(v)
            if j >= 2:
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            if i in bold_rows:
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            table.setItem(i, j, it)
    table.resizeColumnsToContents()


class StatsMixin:
    """Needs from the window: sets, cur(), sel_list, _acq_s(), _dwell_frac(), _cfg(), _start_dir(), job_lbl."""

    def _init_stats_state(self):
        self._stats_cache: dict = {}          # ProjectionSet.key -> window_stats
        self._dt_impact: dict | None = None   # {"tau": us, "rows": [deadtime.impact dicts], "note": settings text}

    def _build_stats_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.stats_plot = PlotPanel()
        split.addWidget(self.stats_plot)
        low = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(low)
        lv.setContentsMargins(0, 0, 0, 0)
        self.stats_lbl = QtWidgets.QTextBrowser()
        self.stats_lbl.setMaximumHeight(150)
        lv.addWidget(self.stats_lbl)
        self.stats_table = _table(WIN_COLS)
        self.stats_table.setToolTip("Counts as stored in the file, per energy window. A projection is one head at one "
                                    "gantry stop. The photopeak window of the bed shown on the left is in bold.")
        lv.addWidget(self.stats_table, 3)
        self.stats_sel_table = _table(SEL_COLS)
        self.stats_sel_table.setToolTip("Photopeak counts a scan of each listed selection would hold at the seconds per "
                                        "stop set on tab 3 (expected value: the acquired counts of those stops, scaled by "
                                        "the dwell).")
        lv.addWidget(self.stats_sel_table, 2)
        self.stats_dt_table = _table(DT_COLS)
        self.stats_dt_table.setToolTip("Estimated dead-time loss of each head, from the recorded count rate of all energy "
                                       "windows together and the dead-time constant below (paralyzable model). Mean and "
                                       "largest value over the projections. An estimate for information only: nothing is "
                                       "corrected in the reconstruction.")
        lv.addWidget(self.stats_dt_table, 2)
        self.stats_imp_table = _table(IMP_COLS)
        self.stats_imp_table.setToolTip("Change of the reconstructed image when the dead-time loss is corrected, per bed: "
                                        "each bed is reconstructed twice with the settings on the left, without and with "
                                        "the correction. Positive = the uncorrected image is that much too low.")
        self.stats_imp_table.setVisible(False)
        lv.addWidget(self.stats_imp_table, 2)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Dead-time constant"))
        self.stats_tau = QtWidgets.QDoubleSpinBox()
        self.stats_tau.setRange(0.0, 20.0)
        self.stats_tau.setDecimals(2)
        self.stats_tau.setSingleStep(0.05)
        self.stats_tau.setSuffix(" \u00b5s")
        self.stats_tau.setValue(float(self.settings.value("deadtime_us", 0.55)))
        self.stats_tau.setKeyboardTracking(False)
        self.stats_tau.setToolTip("Dead-time constant of the camera for this isotope, in microseconds, measured against "
                                  "the wide-spectrum count rate. 0 switches the estimate off. Remembered between sessions.")
        self.stats_tau.valueChanged.connect(self._on_stats_tau)
        row.addWidget(self.stats_tau)
        self.stats_imp_btn = QtWidgets.QPushButton("Measure effect on the reconstruction (all beds)")
        self.stats_imp_btn.setToolTip("Reconstructs every loaded bed twice with the settings on the left (2 "
                                      "reconstructions per bed), without and with the dead-time correction, and lists "
                                      "the difference. The normal reconstructions are not changed.")
        self.stats_imp_btn.clicked.connect(self.run_deadtime_impact)
        row.addWidget(self.stats_imp_btn)
        btn = QtWidgets.QPushButton("Save statistics (CSV)...")
        btn.clicked.connect(self.save_stats_dialog)
        row.addWidget(btn)
        row.addStretch(1)
        lv.addLayout(row)
        split.addWidget(low)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        v.addWidget(split)
        return w

    def _on_stats_tau(self, v):
        self.settings.setValue("deadtime_us", float(v))
        self._dt_impact = None                 # measured for another constant
        self._draw_stats()

    def run_deadtime_impact(self):
        ps = self.cur()
        if ps is None or not self.sets:
            QtWidgets.QMessageBox.information(self, "Dead time", "Open projection data first.")
            return
        tau = self.stats_tau.value()
        if tau <= 0:
            QtWidgets.QMessageBox.information(self, "Dead time", "Set a dead-time constant above 0 first.")
            return
        if not self._check_ready(ps):
            return
        cfg, sets, ctx, frac = self._cfg(), list(self.sets), self.ctx, self._eval_settings().voi_frac

        def job(progress, log, cancel):
            return dtm.impact(ctx, sets, cfg, tau, voi_frac=frac, progress=progress, cancel=cancel, log=log)

        def done(rows):
            corr = [c for c, on in (("CT attenuation", cfg.attenuation), (f"DEW scatter k = {cfg.scatter_k:g}", cfg.scatter),
                                    ("resolution recovery", cfg.psf)) if on]
            self._dt_impact = {"tau": tau, "rows": rows,
                               "note": f"OSEM {cfg.iterations} x {cfg.subsets}, " + (", ".join(corr) or "no corrections")}
            self._draw_stats()
            self.job_lbl.setText(f"Dead-time effect measured on {len(rows)} bed(s).")

        self.start_job(job, done, "Measuring the dead-time effect on the reconstruction ...")

    def _stats_deadtime_rows(self) -> list[dict]:
        tau = self.stats_tau.value()
        return [r for b in self.sets for r in pst.deadtime_stats(b, tau)] if tau > 0 else []

    # ------------------------------------------------------------------ data
    def _stats_for(self, ps) -> list[dict]:
        if ps.key not in self._stats_cache:
            cfg = self._cfg()
            self._stats_cache[ps.key] = pst.window_stats(ps, cfg.photopeak_window, cfg.scatter_window)
        return self._stats_cache[ps.key]

    def _stats_selection_rows(self) -> list[dict]:
        """Photopeak counts of every listed selection: this bed, and all loaded beds at the same gantry angles."""
        ps = self.cur()
        if ps is None:
            return []
        pp = self._cfg().photopeak_window
        t0, frac = self._acq_s(), self._dwell_frac()
        full = pst.selection_counts(ps, np.arange(ps.n_view), 1.0, pp)
        sels = list(self.sel_list)
        if not sels:                                    # no reference yet: the tab-3 list is empty
            sels = [ai.Selection("All stops", np.arange(ps.n_view), "all", "")]
            if frac < 1.0:
                sels.append(ai.Selection(f"All stops at {frac * t0:.2f} s", np.arange(ps.n_view), "even", ""))
        out = []
        for s in sels:
            f = 1.0 if s.kind == "all" else frac
            here = pst.selection_counts(ps, s.stops, f, pp)
            allb = 0.0
            for b in self.sets:
                try:
                    allb += pst.selection_counts(b, wb.match_stops(ps, b, s.stops), f, pp)
                except Exception:  # noqa: BLE001  (a bed acquired at other angles or with other heads)
                    allb = None
                    break
            out.append({"selection": s.name, "n_stops": len(s.stops), "stops": ai.format_stops(s.stops),
                        "seconds_per_stop": f * t0, "photopeak_counts_bed": here,
                        "pct_of_full_scan": 100.0 * here / full if full else 0.0,
                        "photopeak_counts_all_beds": allb, "scan_time_s_bed": len(s.stops) * f * t0})
        return out

    # ------------------------------------------------------------------ drawing
    def _draw_stats(self):
        if not hasattr(self, "stats_table"):
            return
        fig = self.stats_plot.fig
        fig.clear()
        ps = self.cur()
        if ps is None or not self.sets:
            self.stats_lbl.setHtml("Open projection data to see its count statistics.")
            _fill(self.stats_table, [])
            _fill(self.stats_sel_table, [])
            _fill(self.stats_dt_table, [])
            self.stats_plot.canvas.draw_idle()
            return
        cfg = self._cfg()
        pp = cfg.photopeak_window
        t0, frac = self._acq_s(), self._dwell_frac()
        self.stats_table.setHorizontalHeaderItem(len(WIN_COLS) - 1,
                                                 QtWidgets.QTableWidgetItem(f"Total at {frac * t0:.2f} s per stop"))
        rows, bold = [], set()
        for b in self.sets:
            for r in self._stats_for(b):
                if b is ps and r["role"] == "photopeak":
                    bold.add(len(rows))
                role = "" if r["role"] == "other" else f" ({r['role']})"
                rows.append([r["bed"], f"W{r['window']} {r['window_name']} {r['kev_lower']:.0f}-{r['kev_upper']:.0f} keV{role}",
                             _n(r["total"]), " / ".join(_n(x) for x in r["per_head"]), _n(r["proj_mean"]), _n(r["proj_min"]),
                             _n(r["proj_max"]), _n(r["max_pixel"]), _n(r["rate_cps"]), _n(r["total"] * frac)])
        _fill(self.stats_table, rows, bold)

        sel = self._stats_selection_rows()
        _fill(self.stats_sel_table, [[r["selection"], f"{r['n_stops']}  ({r['stops']})", f"{r['seconds_per_stop']:.2f} s",
                                      _n(r["photopeak_counts_bed"]), f"{r['pct_of_full_scan']:.1f}",
                                      _n(r["photopeak_counts_all_beds"]), f"{r['scan_time_s_bed'] / 60:.1f} min"]
                                     for r in sel])

        dt = self._stats_deadtime_rows()
        pc = lambda x: "above model limit" if x != x else f"{x:.2f}"          # noqa: E731  (NaN: rate too high)
        _fill(self.stats_dt_table, [[r["bed"], str(r["head"]), _n(r["rate_mean_cps"]), _n(r["rate_max_cps"]),
                                     pc(r["loss_mean_pct"]), pc(r["loss_max_pct"]),
                                     "-" if r["factor_mean"] != r["factor_mean"] else f"{r['factor_mean']:.4f}",
                                     "-" if r["factor_max"] != r["factor_max"] else f"{r['factor_max']:.4f}"] for r in dt])

        names = {b.name for b in self.sets}
        imp = [r for r in (self._dt_impact or {}).get("rows", []) if r["bed"] in names]
        sg = lambda x: "-" if x != x else f"{x:+.2f}"                           # noqa: E731
        _fill(self.stats_imp_table, [[r["bed"], r["rows"], sg(r["predicted_pct"]), sg(r["volume_pct"]), sg(r["hot_pct"]),
                                      sg(r["hot_voxel_min_pct"]), sg(r["hot_voxel_max_pct"]),
                                      f"{r['factor_spread_pct']:.2f}"] for r in imp])
        self.stats_imp_table.setVisible(bool(imp))

        cur = next(r for r in self._stats_for(ps) if r["role"] == "photopeak")
        beds_pp = [next(r for r in self._stats_for(b) if r["role"] == "photopeak") for b in self.sets]
        lines = [f"<b>{ps.name}, photopeak window</b> ({cur['kev_lower']:.0f}-{cur['kev_upper']:.0f} keV): "
                 f"<b>{_n(cur['total'])} counts</b> in {cur['projections']} projections ({cur['heads']} head(s) x "
                 f"{cur['stops']} stops" + (f" at {cur['dwell_s']:.2f} s" if cur["dwell_s"] else "") + f"), "
                 f"{_n(cur['proj_mean'])} per projection on average (range {_n(cur['proj_min'])} to {_n(cur['proj_max'])})."]
        if len(self.sets) > 1:
            lines.append(f"<b>All {len(self.sets)} beds, photopeak</b>: {_n(sum(r['total'] for r in beds_pp))} counts ("
                         + ", ".join(f"{r['bed']}: {_n(r['total'])}" for r in beds_pp) + ").")
        if frac < 1.0:
            lines.append(f"At <b>{frac * t0:.2f} s per stop</b> (set on tab 3) this bed would hold about "
                         f"{_n(cur['total'] * frac)} photopeak counts, {_n(cur['proj_mean'] * frac)} per projection.")
        here = [r for r in dt if r["bed"] == ps.name]
        if here:
            worst = max(here, key=lambda r: r["rate_max_cps"])
            lines.append(f"<b>Dead time</b> (constant {self.stats_tau.value():.2f} \u00b5s, paralyzable): all windows "
                         f"together record up to {_n(worst['rate_max_cps'])} counts / s per head in this bed; estimated "
                         f"loss up to {pc(max(r['loss_max_pct'] for r in here))} %. Not corrected in the reconstruction.")
        mine = [r for r in imp if r["bed"] == ps.name]
        if mine:
            r = mine[0]
            lines.append(f"<b>Effect on the reconstruction</b> ({self._dt_impact['note']}): correcting the loss changes "
                         f"this bed's whole image by {sg(r['volume_pct'])} % and its hot region (at least "
                         f"{r['hot_threshold_pct']:.0f} % of the maximum, {r['hot_voxels']} voxels) by {sg(r['hot_pct'])} %; "
                         f"the counts alone predict {sg(r['predicted_pct'])} %.")
        lines.append("A projection is one head at one gantry stop. Counts are as stored in the file, whole detector, with "
                     "no decay, dead-time or sensitivity correction.")
        self.stats_lbl.setHtml("<br>".join(lines))

        ax = fig.add_subplot(1, 1, 1)
        for b in self.sets:
            c = pst.projection_counts(b, pp)
            for h in range(c.shape[0]):
                ax.plot(np.arange(1, c.shape[1] + 1), c[h] / 1e3, "-" if b is ps else ":", lw=1.6 if b is ps else 1.0,
                        label=f"{b.name}, head {h + 1}")
        ax.set_xlabel("Gantry stop", fontsize=8)
        ax.set_ylabel("Photopeak counts per projection (thousands)", fontsize=8)
        ax.set_title("Counts in each projection (solid: the bed shown on the left)", fontsize=9)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=max(1, len(self.sets)))
        self.stats_plot.canvas.draw_idle()

    # ------------------------------------------------------------------ saving
    def save_stats_csv(self, folder: Path, stamp: str) -> list[str]:
        """Writes projection_stats_<stamp>.csv (windows) and projection_stats_selections_<stamp>.csv; returns the names."""
        if not self.sets:
            return []
        cfg = self._cfg()
        names = [f"projection_stats_{stamp}.csv"]
        with open(Path(folder) / names[0], "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=pst.CSV_FIELDS)
            w.writeheader()
            w.writerows(pst.csv_rows(self.sets, cfg.photopeak_window, cfg.scatter_window))
        sel = self._stats_selection_rows()
        if sel:
            names.append(f"projection_stats_selections_{stamp}.csv")
            with open(Path(folder) / names[1], "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(sel[0].keys()))
                w.writeheader()
                w.writerows([{k: ("" if v is None else v) for k, v in r.items()} for r in sel])
        dt = self._stats_deadtime_rows()
        if dt:
            names.append(f"projection_stats_deadtime_{stamp}.csv")
            with open(Path(folder) / names[-1], "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(dt[0].keys()))
                w.writeheader()
                w.writerows(dt)
        imp = (self._dt_impact or {}).get("rows", [])
        if imp:
            names.append(f"projection_stats_deadtime_effect_{stamp}.csv")
            with open(Path(folder) / names[-1], "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(imp[0].keys()))
                w.writeheader()
                w.writerows(imp)
        return names

    def save_stats_dialog(self):
        if not self.sets:
            QtWidgets.QMessageBox.information(self, "Projection statistics", "Open projection data first.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the statistics files", self._start_dir())
        if not d:
            return
        names = self.save_stats_csv(Path(d), time.strftime("%Y%m%d_%H%M%S"))
        self.job_lbl.setText("Saved " + ", ".join(names) + f" in {d}")
