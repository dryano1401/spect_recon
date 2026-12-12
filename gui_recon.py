"""Reconstruction + dose-study parts of the GUI (mixed into MainWindow)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets

import analysis
import ct as ctmod
import filters as flt
import pipeline as pl
import rtstruct
from recon import ReconConfig


NO_CT = "CT: none (looked next to the projections)"
RECON_HINT = "Reconstruct the reference, then the thinned preview, to compare them."


class ReconMixin:
    # ================================================================== state
    def _init_recon_state(self):
        self.ctx = pl.ReconContext(None)
        self.ct_for: str | None = None             # frame-of-reference UID of the loaded CT series
        self.ref_recon: dict[int, dict] = {}       # ps.key -> reference (100 %) reconstruction
        self.prev_recon: dict[int, dict] = {}      # ps.key -> reconstruction of the current thinned preview
        self.study_summary: list[dict] = []
        self.study_unit = ""
        self._recon_seconds: float | None = None   # wall time of the last single reconstruction
        self._init_organ_runs()

    def reset_recon(self):
        """New patient: drop the CT, the reconstructions and the study results.  Reconstruction settings are kept, except
        the row crop, which was chosen on the previous patient's image."""
        self.ctx.close()
        self.ctx = pl.ReconContext(None)
        self.ct_for = None
        self.ct_lbl.setText(NO_CT)
        self._update_struct_label()
        self.clear_organ_runs()
        self.ref_recon, self.prev_recon = {}, {}
        self._disp_cache.clear()
        self._recon_seconds = None
        self.rows_chk.setChecked(False)
        for a in self.recon_axes.ravel():
            a.clear()
            a.set_axis_off()
        self.recon_plot.canvas.draw_idle()
        self.recon_info.setText(RECON_HINT)
        self.recon_status.setText("")
        self.set_study([], "")

    # ================================================================== left-panel group
    def _build_recon_group(self):
        g = QtWidgets.QGroupBox("3. Reconstruction (OSEM)")
        v = QtWidgets.QVBoxLayout(g)
        self.ct_lbl = QtWidgets.QLabel(NO_CT)
        self.ct_lbl.setWordWrap(True)
        ct_btn = QtWidgets.QPushButton("Select CT folder...")
        ct_btn.clicked.connect(self.choose_ct)
        v.addWidget(self.ct_lbl)
        v.addWidget(ct_btn)
        v.addLayout(self._build_struct_row())

        row = QtWidgets.QHBoxLayout()
        self.ac_chk = QtWidgets.QCheckBox("CT attenuation")
        self.sc_chk = QtWidgets.QCheckBox("DEW scatter")
        self.psf_chk = QtWidgets.QCheckBox("Resolution recovery")
        for c, tip in ((self.ac_chk, "Attenuation map from the CT, converted to 208 keV."),
                       (self.sc_chk, "Dual-energy-window scatter estimate from the lower scatter window (W2)."),
                       (self.psf_chk, "Depth-dependent collimator-detector response in the projector.")):
            c.setChecked(True)
            c.setToolTip(tip)
            row.addWidget(c)
        v.addLayout(row)

        form = QtWidgets.QFormLayout()
        self.it_spin = QtWidgets.QSpinBox()
        self.it_spin.setRange(1, 100)
        self.it_spin.setValue(12)
        self.sub_spin = QtWidgets.QSpinBox()
        self.sub_spin.setRange(1, 48)
        self.sub_spin.setValue(8)
        itrow = QtWidgets.QHBoxLayout()
        itrow.addWidget(self.it_spin)
        itrow.addWidget(QtWidgets.QLabel("iterations x"))
        itrow.addWidget(self.sub_spin)
        itrow.addWidget(QtWidgets.QLabel("subsets"))
        form.addRow("OSEM", itrow)
        self.pf_combo = QtWidgets.QComboBox()
        for k in flt.KINDS[1:] + ("none",):
            self.pf_combo.addItem(flt.KIND_LABELS[k], k)
        self.pf_combo.setToolTip("Post-filter applied to every reconstruction (quantitative numbers use it).\n"
                                 "Gaussian and Butterworth are linear and keep the total. Non-local means is non-linear: "
                                 "its smoothing follows the noise level, so bias can change with count level.")
        self.filt_spin = QtWidgets.QDoubleSpinBox()
        self.filt_spin.setRange(0, 30)
        self.filt_spin.setValue(4.0)
        self.filt_spin.setSuffix(" mm")
        self.filt_spin.setToolTip("Gaussian post-filter FWHM (the vendor recon in this study used 4 mm).")
        self.bw_cut = QtWidgets.QDoubleSpinBox()
        self.bw_cut.setRange(0.05, 5.0)
        self.bw_cut.setDecimals(2)
        self.bw_cut.setSingleStep(0.05)
        self.bw_cut.setValue(0.5)
        self.bw_cut.setSuffix(" c/cm")
        self.bw_order = QtWidgets.QSpinBox()
        self.bw_order.setRange(1, 20)
        self.bw_order.setValue(5)
        self.bw_order.setPrefix("order ")
        self.nlm_h = QtWidgets.QDoubleSpinBox()
        self.nlm_h.setRange(0.1, 10.0)
        self.nlm_h.setSingleStep(0.1)
        self.nlm_h.setValue(1.0)
        self.nlm_h.setPrefix("h = ")
        self.nlm_h.setSuffix(" x noise SD")
        self.nlm_h.setToolTip("Non-local means strength: h as a multiple of the noise SD estimated from the volume.")
        pf_row = QtWidgets.QHBoxLayout()
        pf_row.addWidget(self.pf_combo)
        self._pf_params = {"gaussian": [self.filt_spin], "butterworth": [self.bw_cut, self.bw_order],
                           "nlm": [self.nlm_h], "none": []}
        for wd in (self.filt_spin, self.bw_cut, self.bw_order, self.nlm_h):
            pf_row.addWidget(wd)
            wd.valueChanged.connect(lambda _x: self._on_filter_params())
        self.pf_combo.currentIndexChanged.connect(lambda _i: self._on_filter_params())
        self.bw_nyq = QtWidgets.QLabel("")
        form.addRow("Post-filter", pf_row)
        form.addRow("", self.bw_nyq)
        self.scs_spin = QtWidgets.QDoubleSpinBox()
        self.scs_spin.setRange(0, 60)
        self.scs_spin.setValue(15.0)
        self.scs_spin.setSuffix(" mm")
        self.scs_spin.setToolTip("Smoothing of the scatter estimate. 0 mm biases low-count reconstructions upward "
                                 "(measured: +22% at 1 s/view); 10-20 mm removes it.")
        form.addRow("Scatter smoothing", self.scs_spin)
        self.sck_spin = QtWidgets.QDoubleSpinBox()
        self.sck_spin.setRange(0.0, 2.0)
        self.sck_spin.setDecimals(2)
        self.sck_spin.setSingleStep(0.05)
        self.sck_spin.setValue(0.5)
        self.sck_spin.setToolTip("Scatter in the photopeak window = k x (photopeak width / scatter-window width) x lower-window counts. 0.5 is the standard triple-energy-window formula with an empty upper window. 1.0 (the value used here before December 2026) subtracts twice that and wipes out low activity next to hot organs such as the bladder.")
        form.addRow("Scatter multiplier k", self.sck_spin)
        self.cal_spin = QtWidgets.QDoubleSpinBox()
        self.cal_spin.setRange(0, 100000)
        self.cal_spin.setDecimals(3)
        self.cal_spin.setToolTip("Photopeak sensitivity of the camera for this collimator in cps/MBq. 0 = no calibration, "
                                 "results stay in counts/s per voxel. The DICOM files do not contain it.")
        form.addRow("Sensitivity (cps/MBq)", self.cal_spin)
        self.rows_chk = QtWidgets.QCheckBox("Limit axial rows")
        self.rows_chk.setToolTip("Reconstruct only detector rows [first, last). Off = every row covered by the CT. "
                                 "A narrow range is much faster; keep a margin of ~10 rows around the VOI.")
        self.r0_spin = QtWidgets.QSpinBox()
        self.r1_spin = QtWidgets.QSpinBox()
        for s, val in ((self.r0_spin, 0), (self.r1_spin, 128)):
            s.setRange(0, 4096)
            s.setValue(val)
        self.crop_btn = QtWidgets.QPushButton("Crop to VOI")
        self.crop_btn.setToolTip("Set the rows from the last reference reconstruction's VOI (+10 row margin).")
        self.crop_btn.clicked.connect(self.crop_rows_to_voi)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(self.rows_chk)
        rr.addWidget(self.r0_spin)
        rr.addWidget(QtWidgets.QLabel("to"))
        rr.addWidget(self.r1_spin)
        rr.addWidget(self.crop_btn)
        form.addRow("Rows", rr)
        self.voi_edit = QtWidgets.QLineEdit("40")
        self.voi_edit.setToolTip("VOI threshold(s), % of the reference maximum, comma separated. One VOI per value.")
        form.addRow("VOI threshold (%)", self.voi_edit)
        v.addLayout(form)

        brow = QtWidgets.QHBoxLayout()
        self.recon_ref_btn = QtWidgets.QPushButton("Reconstruct reference (100%)")
        self.recon_ref_btn.clicked.connect(self.recon_reference)
        self.recon_prev_btn = QtWidgets.QPushButton("Reconstruct preview")
        self.recon_prev_btn.setToolTip("Reconstruct the currently thinned preview and compare it with the reference.")
        self.recon_prev_btn.clicked.connect(self.recon_preview)
        brow.addWidget(self.recon_ref_btn)
        brow.addWidget(self.recon_prev_btn)
        v.addLayout(brow)
        self.recon_status = QtWidgets.QLabel("")
        self.recon_status.setWordWrap(True)
        v.addWidget(self.recon_status)
        self._on_filter_params()
        return g

    # ================================================================== post-filters
    def _filter_spec(self, kind: str | None = None) -> flt.FilterSpec:
        kind = kind or self.pf_combo.currentData()
        return flt.FilterSpec(kind=kind, fwhm_mm=self.filt_spin.value(), cutoff_cpcm=self.bw_cut.value(),
                              order=self.bw_order.value(), nlm_strength=self.nlm_h.value())

    def _on_filter_params(self):
        kind = self.pf_combo.currentData()
        for k, wds in self._pf_params.items():
            for wd in wds:
                wd.setVisible(k == kind)
        ps = self.cur() if hasattr(self, "list") else None
        if kind == "butterworth":
            pix = float(ps.header.PixelSpacing[0]) if ps is not None else 4.7952
            nyq = 10.0 / (2.0 * pix)
            self.bw_nyq.setText(f"Nyquist {nyq:.2f} c/cm at {pix:.2f} mm pixels: cut-off = {self.bw_cut.value() / nyq:.2f} x Nyquist")
        else:
            self.bw_nyq.setText("")
        self.bw_nyq.setVisible(kind == "butterworth")
        if hasattr(self, "disp_combo"):
            self._disp_cache.clear()
            self.refresh_view()

    def _build_compare_filters_row(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QtWidgets.QLabel("Also compare filters:"))
        self.cmp_chks = {}
        for k in ("gaussian", "butterworth", "nlm", "none"):
            c = QtWidgets.QCheckBox(flt.KIND_LABELS[k])
            c.setToolTip("Apply this filter (section 3 parameters) to the same reconstructions as well; each filter is "
                         "summarised as its own VOI line in the Dose study tab. Costs only the filtering, not extra OSEM.")
            h.addWidget(c)
            self.cmp_chks[k] = c
        h.addStretch(1)
        return w

    # ================================================================== CT handling
    def _detect_ct(self):
        if self.ctx.ct_files or not self.sets:
            return
        folders = sorted({ps.path.parent for ps in self.sets})
        self._set_ct(ctmod.find_ct_series(folders), quiet=True)

    def choose_ct(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with the CT series", self._start_dir())
        if d:
            self._set_ct(ctmod.find_ct_series([d]), quiet=False)

    def _set_ct(self, groups: dict, quiet: bool):
        if not groups:
            if not quiet:
                QtWidgets.QMessageBox.information(self, "CT", "No CT series found in that folder.")
            return
        files = max(groups.values(), key=len)
        import pydicom
        h = pydicom.dcmread(files[0], stop_before_pixels=True)
        self.ctx.close()
        self.ctx = pl.ReconContext(sorted(files))
        self.ct_for = str(h.get("FrameOfReferenceUID", ""))
        self.ct_lbl.setText(f"CT: {h.get('SeriesDescription', '?').strip()} ({len(files)} slices)")
        self._after_ct_changed()

    # ================================================================== organs of the structure set
    def _organs_for(self, ps, rows, log=None) -> dict:
        """{organ: mask} for a reconstruction of `ps` over `rows` ({} without structures or when they cannot be placed)."""
        if self.ctx.structures is None:
            return {}
        try:
            return self.ctx.organ_masks(ps, rows, log)
        except Exception as exc:  # noqa: BLE001
            if log:
                log(f"Organ contours not used: {exc}")
            return {}

    def _set_organs(self, res: dict, organs: dict):
        res["organs"] = {k: m for k, m in organs.items() if m.shape == res["vol"].shape}
        res["organ_cores"] = {k: rtstruct.core(m) for k, m in res["organs"].items()}

    def _structures_changed(self):
        """Place the (new) organs on the reconstructions that exist; the Organs table keeps its earlier columns."""
        if not hasattr(self, "recon_plot"):
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for key, ref in self.ref_recon.items():
                ps = next((p for p in self.sets if p.key == key), None)
                if ps is not None:
                    self._set_organs(ref, self._organs_for(ps, ref["rows"]))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.refresh_view()

    def _organ_run(self, ps, res: dict, image: str, ref: dict | None = None):
        """Add the organ statistics of a reconstruction to the Organs table (organs as placed on the reference)."""
        src = ref if ref is not None and ref["vol"].shape == res["vol"].shape else res
        masks = src.get("organs") or {}
        if not masks:
            return
        vox_ml = (float(ps.header.PixelSpacing[0]) / 10.0) ** 3
        rows = rtstruct.organ_stats(res["vol"], masks, vox_ml, ref["vol"] if src is ref and ref is not res else None,
                                    src.get("organ_cores"))
        self.add_organ_run(ps.name, image, res["plan"].cfg, res["unit"], rows)

    def _check_recon_ready(self, ps, plan) -> bool:
        if plan.cfg.attenuation:
            if not self.ctx.ct_files:
                QtWidgets.QMessageBox.warning(self, "CT needed", "Attenuation correction is ticked but no CT is loaded. "
                                              "Select the CT folder, or untick CT attenuation.")
                return False
            if self.ct_for and str(ps.header.get("FrameOfReferenceUID", "")) != self.ct_for:
                ans = QtWidgets.QMessageBox.question(
                    self, "Frame of reference", "The CT and the SPECT projections have different Frame of Reference "
                    "UIDs, so their alignment is unknown. Reconstruction assumes they are aligned. Continue?")
                if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                    return False
        return True

    # ================================================================== settings -> plan
    def _recon_plan(self, for_ref: dict | None = None) -> pl.ReconPlan:
        rows = None
        if for_ref is not None:
            rows = for_ref["rows"]
        elif self.rows_chk.isChecked():
            rows = (self.r0_spin.value(), self.r1_spin.value())
        cfg = ReconConfig(iterations=self.it_spin.value(), subsets=self.sub_spin.value(),
                          attenuation=self.ac_chk.isChecked(), scatter=self.sc_chk.isChecked(),
                          psf=self.psf_chk.isChecked(), postfilter_fwhm=self.filt_spin.value(),
                          postfilter=self._filter_spec(), scatter_smooth_fwhm=self.scs_spin.value(), scatter_k=self.sck_spin.value(),
                          rows=rows)
        try:
            thr = tuple(float(t.rstrip("%")) / 100.0 for t in self.voi_edit.text().replace(";", ",").split(",") if t.strip())
        except ValueError:
            thr = ()
        if not thr or any(not (0 < t <= 1) for t in thr):
            raise ValueError("VOI thresholds must be percentages in (0, 100], e.g. 40 or 40, 10")
        compare = tuple(self._filter_spec(k) for k, c in getattr(self, "cmp_chks", {}).items() if c.isChecked())
        return pl.ReconPlan(cfg=cfg, voi_thresholds=thr, cps_per_mbq=self.cal_spin.value(),
                            save_volumes=getattr(self, "save_vol_chk", None) is not None and self.save_vol_chk.isChecked(),
                            compare_filters=compare)

    # ================================================================== single reconstructions
    def recon_reference(self):
        ps = self.cur()
        if ps is None:
            return
        try:
            plan = self._recon_plan()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Reconstruction", str(exc))
            return
        if not self._check_recon_ready(ps, plan):
            return

        def job(progress, log, cancel):
            t0 = time.time()
            rows = plan.cfg.rows or self.ctx.default_rows(ps, plan.cfg.attenuation, log)
            vol, raw = pl.reconstruct_filtered(self.ctx, ps, ps.counts, 1.0, plan, [plan.cfg.filter_spec(), flt.FilterSpec("none")],
                                               cancel=cancel, log=log,
                                               progress=lambda d, t: progress(d, t, f"OSEM update {d}/{t}"))
            return {"key": ps.key, "vol": vol, "raw": raw, "rows": rows, "unit": plan.unit, "plan": plan,
                    "seconds": time.time() - t0, "organ_masks": self._organs_for(ps, rows, log)}

        def done(res):
            self._recon_seconds = res["seconds"]
            res["vois"] = analysis.make_vois(res["vol"], res["plan"].voi_thresholds, res["plan"].largest_component)
            res["vox_ml"] = (float(ps.header.PixelSpacing[0]) / 10.0) ** 3
            self._set_organs(res, res.pop("organ_masks"))
            self.ref_recon[res["key"]] = res
            self.prev_recon.pop(res["key"], None)
            self._reset_recon_sliders(res)
            self._organ_run(ps, res, "Reference")
            self.recon_status.setText(f"Reference done in {res['seconds']:.0f} s; rows {res['rows'][0]}-{res['rows'][1]}; "
                                      f"{', '.join(f'{k}: {int(m.sum())} voxels' for k, m in res['vois'].items())}"
                                      + (f"; {len(res['organs'])} organ(s), see the Organs tab" if res["organs"] else ""))
            self.tabs.setCurrentWidget(self.recon_tab)
            self.refresh_view()
            self._update_estimate()

        self.start_job(job, done, "Reconstructing reference ...")

    def recon_preview(self):
        ps = self.cur()
        if ps is None:
            return
        if self.thinned is None:
            self.run_preview()
        ref = self.ref_recon.get(ps.key)
        try:
            plan = self._recon_plan(for_ref=ref)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Reconstruction", str(exc))
            return
        if not self._check_recon_ready(ps, plan):
            return
        if ref is None:
            self.recon_status.setText("No reference yet: reconstructing the preview alone (no comparison).")
        counts, p = self.thinned.copy(), self.retain()

        def job(progress, log, cancel):
            t0 = time.time()
            rows = plan.cfg.rows or self.ctx.default_rows(ps, plan.cfg.attenuation, log)
            vol, raw = pl.reconstruct_filtered(self.ctx, ps, counts, p, plan, [plan.cfg.filter_spec(), flt.FilterSpec("none")],
                                               cancel=cancel, log=log,
                                               progress=lambda d, t: progress(d, t, f"OSEM update {d}/{t}"))
            return {"key": ps.key, "vol": vol, "raw": raw, "rows": rows, "retain": p, "unit": plan.unit, "plan": plan,
                    "seconds": time.time() - t0, "organ_masks": self._organs_for(ps, rows, log) if ref is None else {}}

        def done(res):
            self._recon_seconds = res["seconds"]
            self._set_organs(res, res.pop("organ_masks"))
            self.prev_recon[res["key"]] = res
            if ref is None:
                self._reset_recon_sliders(res)
            self._organ_run(ps, res, f"Thinned {p * 100:g}%", ref)
            self.recon_status.setText(f"Preview reconstructed in {res['seconds']:.0f} s at {p * 100:g}% retention.")
            self.tabs.setCurrentWidget(self.recon_tab)
            self.refresh_view()
            self._update_estimate()

        self.start_job(job, done, "Reconstructing thinned preview ...")

    def crop_rows_to_voi(self):
        ps = self.cur()
        ref = self.ref_recon.get(ps.key) if ps else None
        if ref is None:
            QtWidgets.QMessageBox.information(self, "Crop to VOI", "Reconstruct the reference first.")
            return
        mask = np.any(list(ref["vois"].values()), axis=0)
        lo, hi = analysis.voi_bbox_rows(mask, 10)
        r0 = ref["rows"][0]
        self.rows_chk.setChecked(True)
        self.r0_spin.setValue(r0 + lo)
        self.r1_spin.setValue(r0 + hi)
        self.recon_status.setText(f"Rows set to {r0 + lo}-{r0 + hi}. Re-run the reference so it matches before comparing.")

    # ================================================================== Reconstruction tab
    def _build_recon_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.recon_plot = self._make_plot_panel()
        fig = self.recon_plot.fig
        self.recon_axes = fig.subplots(2, 3)
        v.addWidget(self.recon_plot, 1)
        row = QtWidgets.QHBoxLayout()
        self.rz, self.ry, self.rx = (QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal) for _ in range(3))
        for name, s in (("axial z", self.rz), ("coronal y", self.ry), ("sagittal x", self.rx)):
            row.addWidget(QtWidgets.QLabel(name))
            row.addWidget(s, 1)
            s.valueChanged.connect(lambda _v: self.refresh_view())
        row.addWidget(QtWidgets.QLabel("Display"))
        self.disp_combo = QtWidgets.QComboBox()
        self.disp_combo.addItem("As reconstructed", "recon")
        for k in ("none", "gaussian", "butterworth", "nlm"):
            self.disp_combo.addItem(("Unfiltered" if k == "none" else flt.KIND_LABELS[k]) + (" (display)" if k != "none" else ""), k)
        self.disp_combo.setToolTip("Display-only filter, applied to the unfiltered OSEM with the section 3 parameters. "
                                   "The VOI numbers below always use the reconstruction's own post-filter.")
        self.disp_combo.currentIndexChanged.connect(lambda _i: self.refresh_view())
        self._disp_cache: dict = {}
        row.addWidget(self.disp_combo)
        self.org_show = QtWidgets.QCheckBox("Organ outlines")
        self.org_show.setChecked(True)
        self.org_show.setToolTip("Outline the organs of the structure set (yellow); the threshold VOIs are cyan.")
        self.org_show.toggled.connect(lambda _on: self.refresh_view())
        row.addWidget(self.org_show)
        v.addLayout(row)
        self.recon_info = QtWidgets.QLabel(RECON_HINT)
        self.recon_info.setWordWrap(True)
        v.addWidget(self.recon_info)
        self.recon_tab = w
        return w

    def _reset_recon_sliders(self, res):
        vol = res["vol"]
        z, y, x = np.unravel_index(int(np.argmax(vol)), vol.shape)
        for s, n, val in ((self.rz, vol.shape[0], z), (self.ry, vol.shape[1], y), (self.rx, vol.shape[2], x)):
            s.blockSignals(True)
            s.setRange(0, n - 1)
            s.setValue(int(val))
            s.blockSignals(False)

    def _display_vol(self, item: dict, ps) -> np.ndarray:
        kind = self.disp_combo.currentData()
        if kind == "recon" or "raw" not in item:
            return item["vol"]
        spec = self._filter_spec(kind)
        key = (id(item["raw"]), spec)
        if key not in self._disp_cache:
            if len(self._disp_cache) > 8:
                self._disp_cache.clear()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                self._disp_cache[key] = flt.apply(item["raw"], spec, float(ps.header.PixelSpacing[0]))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        return self._disp_cache[key]

    def _draw_recon(self, ps):
        ref, prev = self.ref_recon.get(ps.key), self.prev_recon.get(ps.key)
        axes = self.recon_axes
        for a in axes.ravel():
            a.clear()
            a.set_xticks([])
            a.set_yticks([])
        if ref is None and prev is None:
            axes[0, 1].set_title("no reconstruction yet")
            self.recon_plot.canvas.draw_idle()
            return
        base = ref or prev
        if self.rz.maximum() != base["vol"].shape[0] - 1:
            self._reset_recon_sliders(base)
        z, y, x = self.rz.value(), self.ry.value(), self.rx.value()
        vmax = float(self._display_vol(base, ps).max()) * (1.0 if self.auto_chk.isChecked() else self.vmax_spin.value() / max(ps.auto_vmax(0), 1.0))
        cmap = self.cmap_combo.currentText()
        vois = ref["vois"] if ref else {}
        organs = (ref or prev).get("organs", {}) if self.org_show.isChecked() else {}
        disp = self.disp_combo.currentText()
        for r, (item, label) in enumerate(((ref, "Reference 100%"), (prev, f"Thinned {prev['retain'] * 100:g}%" if prev else "Thinned"))):
            if item is None:
                axes[r, 0].set_title(f"{label}: not computed")
                continue
            vol = self._display_vol(item, ps)
            if self.disp_combo.currentData() != "recon":
                label = f"{label} [{disp}]"
            for c, img in enumerate((vol[z], vol[:, y, :], vol[:, :, x])):
                axes[r, c].imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            axes[r, 0].set_title(f"{label}  axial z={z}")
            axes[r, 1].set_title(f"coronal y={y}")
            axes[r, 2].set_title(f"sagittal x={x}")
            for masks, colour in ((vois, "cyan"), (organs, "yellow")):
                for m in masks.values():
                    if vol.shape == m.shape:
                        for c, mm in enumerate((m[z], m[:, y, :], m[:, :, x])):
                            if mm.any():
                                axes[r, c].contour(mm.astype(float), levels=[0.5], colors=colour, linewidths=0.8)
        self.recon_plot.canvas.draw_idle()
        if ref is not None and prev is not None and ref["vol"].shape == prev["vol"].shape:
            lines = []
            for name, m in ref["vois"].items():
                ms = analysis.measure(prev["vol"], ref["vol"], m, ref["vox_ml"])
                r_tot = float(ref["vol"][m].sum())
                lines.append(f"{name}: total {ms['total']:.4g} vs reference {r_tot:.4g} ({100 * (ms['total'] / r_tot - 1):+.1f}%), "
                             f"voxel NRMSE {ms['nrmse_pct']:.1f}%, mean {ms['mean']:.4g}, max {ms['max']:.4g}")
            self.recon_info.setText(f"Units: {ref['unit']} (x voxels for totals).   " + "   |   ".join(lines))
        elif ref is not None:
            self.recon_info.setText(f"Reference in {ref['unit']}; VOIs outlined in cyan. Thin, then 'Reconstruct preview'.")

    # ================================================================== Dose study tab
    def _build_study_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.study_bed = QtWidgets.QComboBox()
        self.study_voi = QtWidgets.QComboBox()
        self.tol_bias = QtWidgets.QDoubleSpinBox()
        self.tol_bias.setRange(0.1, 100)
        self.tol_bias.setValue(5.0)
        self.tol_bias.setSuffix(" %")
        self.tol_sd = QtWidgets.QDoubleSpinBox()
        self.tol_sd.setRange(0.1, 100)
        self.tol_sd.setValue(5.0)
        self.tol_sd.setSuffix(" %")
        load = QtWidgets.QPushButton("Load summary CSV...")
        load.clicked.connect(self.load_summary_csv)
        for lab, wd in (("Bed", self.study_bed), ("VOI", self.study_voi), ("Max |bias|", self.tol_bias), ("Max noise (SD)", self.tol_sd)):
            top.addWidget(QtWidgets.QLabel(lab))
            top.addWidget(wd)
        top.addStretch(1)
        top.addWidget(load)
        v.addLayout(top)
        for wd in (self.study_bed, self.study_voi):
            wd.currentIndexChanged.connect(lambda _i: self._draw_study())
        for wd in (self.tol_bias, self.tol_sd):
            wd.valueChanged.connect(lambda _x: self._draw_study())
        self.study_plot = self._make_plot_panel()
        self.study_ax, self.study_ax2 = self.study_plot.fig.subplots(1, 2)
        v.addWidget(self.study_plot, 1)
        self.study_verdict = QtWidgets.QLabel("Run a batch with 'Reconstruct and compute VOI metrics' ticked, or load a summary CSV.")
        self.study_verdict.setWordWrap(True)
        v.addWidget(self.study_verdict)
        self.study_table = QtWidgets.QTableWidget(0, 9)
        self.study_table.setHorizontalHeaderLabels(["Retained %", "s / view", "n real.", "Bias %", "SD across real. %",
                                                    "True SD est. %", "Total error %", "Voxel NRMSE %", "VOI"])
        self.study_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.study_table.setMaximumHeight(190)
        v.addWidget(self.study_table)
        note = QtWidgets.QLabel("'True SD est.' = SD across realizations / sqrt(1 - p). Realizations are all thinned from one measured "
                                "dataset, so their spread alone under-reports the noise of independent scans. Use 10+ realizations "
                                "per level. The reference (100%) has its own noise, which cannot be removed.")
        note.setWordWrap(True)
        v.addWidget(note)
        self.study_tab = w
        return w

    def set_study(self, summary: list[dict], unit: str):
        self.study_summary, self.study_unit = summary, unit
        beds = sorted({r["bed"] for r in summary})
        vois = sorted({r["voi"] for r in summary})
        for cb, items in ((self.study_bed, beds), (self.study_voi, vois)):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            cb.blockSignals(False)
        self._draw_study()

    def load_summary_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "recon_summary CSV", self.out_edit.text(), "CSV (*.csv)")
        if not path:
            return
        with open(path, newline="") as fh:
            rows = []
            for r in csv.DictReader(fh):
                rows.append({k: (v if k in ("bed", "voi") else float(v)) for k, v in r.items()})
        self.set_study(rows, "")
        self.tabs.setCurrentWidget(self.study_tab)

    def _draw_study(self):
        for a in (self.study_ax, self.study_ax2):
            a.clear()
        self.study_table.setRowCount(0)
        bed, voi = self.study_bed.currentText(), self.study_voi.currentText()
        rows = [r for r in self.study_summary if r["bed"] == bed and r["voi"] == voi]
        rows.sort(key=lambda r: -r["time_per_view_s"])
        if not rows:
            self.study_plot.canvas.draw_idle()
            return
        t = [r["time_per_view_s"] for r in rows]
        ax = self.study_ax
        ax.plot(t, [r["bias_pct"] for r in rows], "o-", label="bias vs full count")
        ax.plot(t, [r["sd_true_est_pct"] for r in rows], "s-", label="noise (true SD est.)")
        ax.plot(t, [r["total_error_pct"] for r in rows], "^-", label="total error")
        ax.axhline(self.tol_bias.value(), color="tab:blue", ls=":", lw=1)
        ax.axhline(-self.tol_bias.value(), color="tab:blue", ls=":", lw=1)
        ax.axhline(self.tol_sd.value(), color="tab:orange", ls=":", lw=1)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(t)
        ax.set_xticklabels([f"{x:.3g}" for x in t])
        ax.minorticks_off()
        ax.set_xlabel("equivalent time per view (s)")
        ax.set_ylabel("% of reference VOI total")
        ax.set_title(f"{voi}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax2 = self.study_ax2
        ax2.plot(t, [r["nrmse_pct"] for r in rows], "d-", color="tab:green")
        ax2.set_xscale("log")
        ax2.invert_xaxis()
        ax2.set_xticks(t)
        ax2.set_xticklabels([f"{x:.3g}" for x in t])
        ax2.minorticks_off()
        ax2.set_xlabel("equivalent time per view (s)")
        ax2.set_ylabel("voxel-wise NRMSE inside VOI (%)")
        ax2.set_title("image noise vs full count")
        ax2.grid(alpha=0.3, which="both")
        self.study_plot.canvas.draw_idle()
        for r in rows:
            vals = [f"{r['retain_pct']:.3g}", f"{r['time_per_view_s']:.2f}", f"{int(r['n_real'])}", f"{r['bias_pct']:+.2f}",
                    f"{r['sd_realizations_pct']:.2f}", f"{r['sd_true_est_pct']:.2f}", f"{r['total_error_pct']:.2f}",
                    f"{r['nrmse_pct']:.1f}", voi]
            i = self.study_table.rowCount()
            self.study_table.insertRow(i)
            for c, s in enumerate(vals):
                self.study_table.setItem(i, c, QtWidgets.QTableWidgetItem(s))
        best = analysis.smallest_acceptable(self.study_summary, bed, voi, self.tol_bias.value(), self.tol_sd.value())
        few = min(r["n_real"] for r in rows)
        warn = f"  Only {int(few)} realization(s) at some level: SD estimates are rough, use 10+." if few < 10 else ""
        if best is None:
            self.study_verdict.setText(f"No tested level meets |bias| <= {self.tol_bias.value():g}% and noise <= {self.tol_sd.value():g}%."
                                       f"{warn}")
        else:
            self.study_verdict.setText(f"Shortest tested time meeting |bias| <= {self.tol_bias.value():g}% and noise <= "
                                       f"{self.tol_sd.value():g}% (and every longer time too): {best['time_per_view_s']:.2f} s/view "
                                       f"({best['retain_pct']:.3g}% of the data).{warn}")
