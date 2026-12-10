"""'Suggest stops' part of the projection-angle tool: search for the best stops with the fast local model.

Mixed into angle_gui.AngleWindow (needs the SelectionMixin as well: suggestions are added to its list so that they can
be reconstructed with the full OSEM to confirm them).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator
from PyQt6 import QtCore, QtWidgets

import angle_info as ai
import angle_suggest as sg
from angle_sel_gui import KCOL, _spin
from gui import PlotPanel

SUG_COLS = ["Stops", "Dwell", "Scan time", "Suggested stops", "How found", "Largest gap", "Bias %", "Noise %", "Total %",
            "Evenly spaced: total %", "Gain vs even", "Clearly better?", "Measured data %",
            "Reconstructed: noise-free %", "Reconstructed: measured %"]


class SuggestMixin:
    def _init_suggest_state(self):
        self.sug_model: sg.LocalModel | None = None
        self.sug_model_key = None
        self.sug_res: dict | None = None
        self.sug_extra: list[ai.Selection] = []       # picked up by SelectionMixin._selection_spec
        self._sug_pred: dict[tuple, dict] = {}        # predictions for reconstructed selections (predictor check)

    def reset_suggestions(self):
        self.sug_model, self.sug_model_key, self.sug_res, self.sug_extra, self._sug_pred = None, None, None, [], {}
        if hasattr(self, "sug_plot"):
            self._draw_suggest()

    # ================================================================== left panel
    def _build_suggest_group(self):
        g = QtWidgets.QGroupBox("Search for the best stops")
        form = QtWidgets.QFormLayout(g)
        self.sug_keep_edit = QtWidgets.QLineEdit("36, 24, 16, 12, 8, 6")
        self.sug_keep_edit.setToolTip("Numbers of stops to find a selection for, separated by commas.")
        form.addRow("Stops to keep", self.sug_keep_edit)
        self.sug_dwell = _spin(0.1, 600, 8.0, 0.5, 2, " s per stop",
                               "Planned dwell per stop. Only the predicted noise depends on it; it may be longer than the "
                               "acquired dwell.")
        form.addRow("Planned dwell", self.sug_dwell)
        self.sug_same = QtWidgets.QCheckBox("Same total scan time for every stop count")
        self.sug_same.setToolTip("On: the planned dwell applies when all stops are used, and a selection of N stops gets "
                                 "proportionally longer dwell, so every row has the same acquisition time.\nOff: every "
                                 "stop gets the planned dwell, so fewer stops means a shorter scan.")
        form.addRow(self.sug_same)
        self.sug_tol = _spin(0.1, 50, 1.0, 0.5, 1, " %", "Largest acceptable systematic error of the VOI total caused by "
                                                         "leaving stops out.")
        form.addRow("Accept |bias| up to", self.sug_tol)
        self.sug_tol_total = _spin(0.1, 100, 5.0, 0.5, 1, " %", "Largest acceptable total error (bias and noise together) "
                                                                "of the VOI total at the planned dwell.")
        form.addRow("Accept total error up to", self.sug_tol_total)
        for w_ in (self.sug_tol, self.sug_tol_total):
            w_.valueChanged.connect(lambda _x: self._draw_suggest())
        self.sug_random = _spin(0, 2000, 100, tip="Random selections per stop count, to show how much the choice of stops "
                                                  "matters and how the error grows with the widest gap.")
        form.addRow("Random selections", self.sug_random)
        mr = QtWidgets.QHBoxLayout()
        self.sug_margin = _spin(10, 150, 30.0, 5, 0, " mm", "The fast model resolves the activity in a box this far around "
                                                            "the target (in the transverse plane).")
        self.sug_patch = _spin(1, 4, 2, tip="Patch size of the fast model in voxels. Smaller is more exact and slower to "
                                            "build (one projection per patch).")
        mr.addWidget(QtWidgets.QLabel("margin"))
        mr.addWidget(self.sug_margin)
        mr.addWidget(QtWidgets.QLabel("patch"))
        mr.addWidget(self.sug_patch)
        mr.addWidget(QtWidgets.QLabel("voxels"))
        form.addRow("Fast model", mr)
        self.sug_maxpat = _spin(50, 5000, 800, 50, tip="Upper limit on the number of patches. The model needs one "
                                "projection per patch to build and (patches x detector pixels) numbers of memory, so a "
                                "large target would otherwise take hours and tens of GB. If the box around the target "
                                "needs more patches than this, the patches are made larger automatically.")
        form.addRow("Max patches", self.sug_maxpat)
        self.sug_btn = QtWidgets.QPushButton("Suggest stops")
        self.sug_btn.clicked.connect(self.run_suggest)
        form.addRow(self.sug_btn)
        self.sug_confirm_btn = QtWidgets.QPushButton("Reconstruct the suggestions to confirm")
        self.sug_confirm_btn.setToolTip("Reconstructs the suggested and the evenly spaced selections with the full OSEM "
                                        "(same as 'Reconstruct selections' on the Angle selection tab).")
        self.sug_confirm_btn.clicked.connect(self.confirm_suggestions)
        form.addRow(self.sug_confirm_btn)
        self.sug_status = QtWidgets.QLabel("Needs the reference (section 1). The first run builds a fast model of the "
                                           "reconstruction around the target, which takes a few minutes; later runs "
                                           "take seconds.")
        self.sug_status.setWordWrap(True)
        form.addRow(self.sug_status)
        return g

    def _build_suggest_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.sug_plot = PlotPanel()
        split.addWidget(self.sug_plot)
        low = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(low)
        lv.setContentsMargins(0, 0, 0, 0)
        self.sug_lbl = QtWidgets.QTextBrowser()
        self.sug_lbl.setMaximumHeight(150)
        lv.addWidget(self.sug_lbl)
        self.sug_table = QtWidgets.QTableWidget(0, len(SUG_COLS))
        self.sug_table.setHorizontalHeaderLabels(SUG_COLS)
        self.sug_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lv.addWidget(self.sug_table, 1)
        split.addWidget(low)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split)
        return w

    # ================================================================== actions
    def _suggest_keeps(self, n: int) -> list[int]:
        out = []
        for tok in self.sug_keep_edit.text().replace(";", ",").split(","):
            tok = tok.strip()
            if tok.isdigit() and 2 <= int(tok) < n and int(tok) not in out:
                out.append(int(tok))
        return out

    def run_suggest(self):
        ps = self.cur()
        if ps is None or self.state is None:
            QtWidgets.QMessageBox.information(self, "Suggest stops", "Reconstruct the reference first.")
            return
        state = self.state
        info, ref, target, cfg = state["info"], state["ref"], state["target"], state["cfg"]
        keeps = self._suggest_keeps(info.n_stops)
        if not keeps:
            QtWidgets.QMessageBox.information(self, "Suggest stops", f"Enter stop counts between 2 and {info.n_stops - 1}.")
            return
        t0 = self._acq_s()
        st = sg.SuggestSettings(keeps=tuple(keeps), dwell=self.sug_dwell.value() / t0,
                                same_total_time=self.sug_same.isChecked(), n_random=self.sug_random.value(),
                                seed=self.sel_seed.value(), workers=max(1, min(16, (os.cpu_count() or 2) // 2)))
        key = (id(state), self.sug_margin.value(), self.sug_patch.value(), self.sug_maxpat.value())
        model = self.sug_model if self.sug_model_key == key else None
        margin, patch, max_pat = self.sug_margin.value(), self.sug_patch.value(), self.sug_maxpat.value()
        ctx = self.ctx

        def job(progress, log, cancel):
            m = model
            if m is None:
                system = ctx.system(ps, cfg, log=log)
                log("Building the fast model (one projection per patch) ...")
                m = sg.build_local_model(
                    system, ps, ps.counts, ref, target, margin_mm=margin, patch_xy=patch, patch_z=patch,
                    max_patches=max_pat, cancel=cancel,
                    progress=lambda d, t, left: progress(d, t, f"fast model: projecting patches, about "
                                                               f"{left / 60:.0f} min left" if left >= 90 else
                                                               "fast model: projecting patches"))
            log("Searching ...")
            return {"model": m, "res": sg.suggest(m, info, st, progress=progress, cancel=cancel, log=log)}

        def done(out):
            if self.state is not state:
                return
            if self.sug_model is not out["model"]:
                self._sug_pred = {}
            self.sug_model, self.sug_model_key, self.sug_res = out["model"], key, out["res"]
            self.sug_extra = []
            for r in out["res"]["by_n"]:
                self.sug_extra.append(ai.Selection(f"{r['n']} evenly spaced", r["even"]["stops"], "even",
                                                   "as evenly spaced as the stop grid allows"))
                if not r["same_as_even"]:
                    self.sug_extra.append(ai.Selection(f"{r['n']} suggested", r["best"]["stops"], "suggested",
                                                       f"found by the search ({r['best']['name']})"))
            self.update_selections()
            self._draw_suggest()
            self.tabs.setCurrentWidget(self.tab_sug)
            self.job_lbl.setText(f"Suggestions for {len(keeps)} stop count(s); "
                                 f"{sum(r['evaluations'] for r in out['res']['by_n'])} selections evaluated.")

        self.start_job(job, done, "Suggesting stops ...")

    def confirm_suggestions(self):
        if not self.sug_res:
            QtWidgets.QMessageBox.information(self, "Suggest stops", "Run 'Suggest stops' first.")
            return
        self.run_selections()

    # ================================================================== drawing
    def _reconstructed(self) -> dict[tuple, dict]:
        """Selections that have been reconstructed with the noise-free check (for the predictor check)."""
        return {k: r for k, r in self._sel_nf.items() if "nf_voi_pct" in r}

    def _predictor_check(self) -> tuple[np.ndarray, np.ndarray]:
        """(predicted, reconstructed) noise-free VOI change for every reconstructed selection."""
        rec = self._reconstructed()
        if self.sug_model is None or not rec:
            return np.array([]), np.array([])
        missing = [k for k in rec if k not in self._sug_pred]
        if missing:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                res = sg._map(lambda k: self.sug_model.predict(np.array(k)), missing,
                              max(1, min(16, (os.cpu_count() or 2) // 2)))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self._sug_pred.update(zip(missing, res))
        keys = list(rec)
        return np.array([self._sug_pred[k]["bias_pct"] for k in keys]), np.array([rec[k]["nf_voi_pct"] for k in keys])

    def _draw_suggest(self):
        fig = self.sug_plot.fig
        fig.clear()
        self.sug_table.setRowCount(0)
        res, m = self.sug_res, self.sug_model
        if self.state is None or not res or m is None:
            self.sug_lbl.setHtml("Press <b>Suggest stops</b> (tab '4. Suggest stops' on the left). The tool builds a small, "
                                 "fast copy of the reconstruction around the target, uses it to try many selections of "
                                 "stops, and lists the best one for each stop count.")
            self.sug_plot.canvas.draw_idle()
            return
        info, t0 = self.state["info"], self._acq_s()
        n = info.n_stops
        circ = ai.stops_circular(info.angle_deg)
        step = ai.angle_step_deg(info.angle_deg)
        rows = res["by_n"]
        tol = self.sug_tol.value()
        pred, actual = self._predictor_check()

        sf_l, sf_r = fig.subfigures(1, 2, width_ratios=[1.1, 1])
        ax_i, ax_m = sf_l.subplots(2, 1, sharex=True, height_ratios=[1, 6])
        ax_e, ax_g, ax_c = sf_r.subplots(3, 1)
        x = np.arange(1, n + 1)
        ts = info.target_info_stop()
        ax_i.fill_between(x, ts / ts.mean(), step="mid", color="0.8")
        ax_i.step(x, ts / ts.mean(), where="mid", color="k", lw=0.8)
        ax_i.set_ylabel("info / mean", fontsize=7)
        ax_i.set_title("Suggested stops for each stop count (evenly spaced shown when it differs)", fontsize=9)
        ax_i.tick_params(labelbottom=False, labelsize=7)
        lines = []
        for r in rows:
            lines.append((f"{r['n']} suggested" + (" (= evenly spaced)" if r["same_as_even"] else ""), r["best"]["stops"],
                          KCOL["even"] if r["same_as_even"] else KCOL["suggested"]))
            if not r["same_as_even"]:
                lines.append((f"{r['n']} evenly spaced", r["even"]["stops"], KCOL["even"]))
        img = np.ones((len(lines), n, 3))
        for i, (_, stops, col) in enumerate(lines):
            img[i, stops] = to_rgb(col)
        ax_m.imshow(img, aspect="auto", interpolation="nearest", extent=(0.5, n + 0.5, len(lines), 0))
        for i in range(1, len(lines)):
            ax_m.axhline(i, color="w", lw=0.8)
        ax_m.set_yticks(np.arange(len(lines)) + 0.5)
        ax_m.set_yticklabels([ln[0] for ln in lines], fontsize=7)
        ax_m.set_xlabel(f"gantry stop (head 1 at {info.angle_deg[0, 0]:.0f} to {info.angle_deg[-1, 0]:.0f} deg)", fontsize=8)
        ax_m.tick_params(axis="x", labelsize=7)

        ns = [r["n"] for r in rows]
        for r in rows:
            rd = r["random"]
            if len(rd["error_pct"]):
                jit = (np.random.default_rng(r["n"]).random(len(rd["error_pct"])) - 0.5) * 0.6
                ax_e.plot(r["n"] + jit, rd["error_pct"], ".", color="0.75", ms=3, zorder=1)
        ax_e.plot([], [], ".", color="0.75", label="random selections")
        ax_e.plot(ns, [r["even"]["pred"]["error_pct"] for r in rows], "o-", color=KCOL["even"], label="evenly spaced: total")
        ax_e.plot(ns, [abs(r["even"]["pred"]["bias_pct"]) for r in rows], "o--", color=KCOL["even"], mfc="none", lw=1,
                  label="evenly spaced: |bias|")
        ax_e.plot(ns, [r["best"]["pred"]["error_pct"] for r in rows], "*-", color=KCOL["suggested"], ms=9,
                  label="suggested: total")
        ax_e.plot(ns, [abs(r["best"]["pred"]["bias_pct"]) for r in rows], "*--", color=KCOL["suggested"], mfc="none", lw=1,
                  label="suggested: |bias|")
        a = res["all"]
        ax_e.axhline(a["error_pct"], color="k", lw=0.8, ls=":", label=f"all {n} stops at {a['dwell'] * t0:.1f} s")
        top = 3.0 * max(max(r["even"]["pred"]["error_pct"] for r in rows), a["error_pct"])
        ax_e.set_ylim(0, top)
        ax_e.set_xlabel("stops used", fontsize=8)
        ax_e.set_ylabel("predicted error of VOI total (%)", fontsize=8)
        ax_e.set_title("Predicted error by stop count" + (" (same total scan time)" if res["settings"].same_total_time
                                                         else " (same dwell per stop)"), fontsize=9)
        ax_e.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_e.legend(fontsize=6, ncol=2)

        cmap = {k: c for k, c in zip(ns, ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown",
                                          "tab:pink", "tab:olive", "tab:cyan", "0.4") * 3)}
        any_rd = False
        for r in rows:
            rd = r["random"]
            if len(rd["gap"]):
                any_rd = True
                ax_g.plot((rd["gap"] + 1) * step, np.abs(rd["bias_pct"]), ".", ms=4, color=cmap[r["n"]],
                          label=f"{r['n']} stops")
            for sel, mk in ((r["even"], "o"), (r["best"], "*")):
                ax_g.plot((ai.largest_gap(sel["stops"], n, circ) + 1) * step, abs(sel["pred"]["bias_pct"]), mk,
                          color=cmap[r["n"]], mec="k", ms=10 if mk == "*" else 6, zorder=3)
        ax_g.axhline(tol, color="k", lw=0.8, ls=":")
        ax_g.set_yscale("symlog", linthresh=1.0)
        ax_g.set_xlabel("widest angle between neighbouring used stops (deg)", fontsize=8)
        ax_g.set_ylabel("predicted |bias| (%)", fontsize=8)
        ax_g.set_title("Bias against the widest gap (dots: random; circle: even; star: suggested)", fontsize=9)
        if any_rd:
            ax_g.legend(fontsize=6, ncol=3)

        if len(pred):
            lim = max(float(np.abs(np.r_[pred, actual]).max()) * 1.05, 1.0)
            ax_c.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8)
            ax_c.plot(pred, actual, "o", ms=4, color="tab:blue")
            rms = float(np.sqrt(np.mean((pred - actual) ** 2)))
            cc = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 2 and pred.std() > 0 and actual.std() > 0 else float("nan")
            ax_c.set_title(f"Predictor check on {len(pred)} reconstructed selections: r = {cc:.3f}, RMS difference "
                           f"{rms:.2f}%", fontsize=9)
        else:
            ax_c.text(0.5, 0.5, "No reconstructed selections yet.\nPress 'Reconstruct the suggestions to confirm'.",
                      ha="center", va="center", transform=ax_c.transAxes, fontsize=9)
            ax_c.set_title("Predictor check", fontsize=9)
        ax_c.set_xlabel("predicted by the fast model (%)", fontsize=8)
        ax_c.set_ylabel("full OSEM, noise-free (%)", fontsize=8)
        for ax in (ax_e, ax_g, ax_c):
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
        self.sug_plot.canvas.draw_idle()

        for r in rows:
            i = self.sug_table.rowCount()
            self.sug_table.insertRow(i)
            b, e = r["best"], r["even"]
            g = ai.largest_gap(b["stops"], n, circ)
            key = tuple(int(s) for s in b["stops"])
            rec = {**self.sel_cache.get(key, {}), **self._sel_nf.get(key, {})}
            vals = [str(r["n"]), f"{r['dwell'] * t0:.2f} s", f"{r['n'] * r['dwell'] * t0 / 60:.1f} min",
                    ai.format_stops(b["stops"]), "evenly spaced" if r["same_as_even"] else b["name"],
                    f"{g} skipped ({(g + 1) * step:.1f} deg)" if g else "none",
                    f"{b['pred']['bias_pct']:+.2f}", f"{b['pred']['sd_pct']:.2f}", f"{b['pred']['error_pct']:.2f}",
                    f"{e['pred']['error_pct']:.2f}", "-" if r["same_as_even"] else f"{r['gain_pct']:.1f}%",
                    "-" if r["same_as_even"] or r["better"] is None else ("yes" if r["better"] else "no"),
                    f"{b['pred']['measured_pct']:+.2f}",
                    f"{rec['nf_voi_pct']:+.2f}" if "nf_voi_pct" in rec else "-",
                    f"{rec['voi_pct']:+.2f}" if "voi_pct" in rec else "-"]
            for j, s in enumerate(vals):
                self.sug_table.setItem(i, j, QtWidgets.QTableWidgetItem(s))
        self.sug_table.resizeColumnsToContents()
        self.sug_table.setColumnWidth(3, min(self.sug_table.columnWidth(3), 280))
        self.sug_lbl.setHtml(self._suggest_summary(rows, pred, actual, tol, step, n, t0))
        self.sug_status.setText(f"Fast model: {m.n_local} patches of {m.patch[1]}x{m.patch[1]}x{m.patch[0]} voxels "
                                f"({m.nbytes / 1e9:.2f} GB), built in {m.build_s:.0f} s. Changing the search settings "
                                f"re-runs the search without rebuilding; changing the model settings rebuilds it."
                                + (f" Note: {m.note}." if m.note else ""))

    def _suggest_summary(self, rows, pred, actual, tol, step, n, t0) -> str:
        res = self.sug_res
        a = res["all"]
        lines = [f"<b>All {n} stops</b> at {a['dwell'] * t0:.1f} s per stop: predicted noise {a['sd_pct']:.2f}% of the VOI total."]
        tot = self.sug_tol_total.value()
        ok = [r for r in rows if abs(r["best"]["pred"]["bias_pct"]) <= tol and r["best"]["pred"]["error_pct"] <= tot]
        if ok:
            r = min(ok, key=lambda r: r["n"])
            b = r["best"]
            lines.append(
                f"<b>Fewest stops with predicted |bias| within {tol:g}% and total error within {tot:g}%: {r['n']}</b> "
                f"(stops {ai.format_stops(b['stops'])}; {r['dwell'] * t0:.1f} s per stop, "
                f"{r['n'] * r['dwell'] * t0 / 60:.1f} min): bias {b['pred']['bias_pct']:+.2f}%, "
                f"noise {b['pred']['sd_pct']:.2f}%, total {b['pred']['error_pct']:.2f}%.")
        else:
            lines.append(f"None of the stop counts tried keeps the predicted |bias| within {tol:g}% and the total error "
                         f"within {tot:g}%.")
        same = [r["n"] for r in rows if r["same_as_even"] or r["gain_pct"] < 5.0]
        diff = [r for r in rows if not r["same_as_even"] and r["gain_pct"] >= 5.0]
        if same:
            lines.append(f"<b>Evenly spaced is the best choice, or within 5% of it, for {', '.join(str(k) for k in same)} "
                         f"stops.</b>")
        for r in diff:
            verdict = {True: "confirmed on simulated noisy scans", False: "not confirmed on simulated noisy scans (within noise)",
                       None: ""}[r["better"]]
            lines.append(f"<b>{r['n']} stops</b>: stops {ai.format_stops(r['best']['stops'])} are predicted to do better than "
                         f"evenly spaced ({r['best']['pred']['error_pct']:.2f}% against {r['even']['pred']['error_pct']:.2f}%, "
                         f"bias {r['best']['pred']['bias_pct']:+.2f}% against {r['even']['pred']['bias_pct']:+.2f}%); {verdict}.")
        n_rnd = sum(len(r["random"]["error_pct"]) for r in rows)
        if n_rnd:
            worse = sum(int((r["random"]["error_pct"] > r["even"]["pred"]["error_pct"]).sum()) for r in rows)
            med = "; ".join(f"{r['n']}: {np.median(r['random']['error_pct']):.1f}% (even {r['even']['pred']['error_pct']:.1f}%)"
                            for r in rows if len(r["random"]["error_pct"]))
            lines.append(f"Evenly spaced beats {worse} of the {n_rnd} random selections with the same number of stops. "
                         f"Typical random selection, total error by stop count: {med}.")
        if len(pred):
            lines.append(f"Predictor check: the fast model against the full noise-free OSEM on {len(pred)} reconstructed "
                         f"selections differs by {float(np.sqrt(np.mean((pred - actual) ** 2))):.2f}% RMS.")
        else:
            lines.append("These are predictions from the fast model. Press <b>Reconstruct the suggestions to confirm</b> to "
                         "check them with the full reconstruction.")
        return "<br>".join(lines)

    # ================================================================== export
    def save_suggest_csv(self, folder: Path, stamp: str) -> str | None:
        if not self.sug_res:
            return None
        t0 = self._acq_s()
        n = self.state["info"].n_stops
        name = f"angle_suggestions_{stamp}.csv"
        with open(folder / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["n_stops", "which", "how_found", "stops", "largest_gap_stops", "dwell_s", "scan_time_s",
                        "pred_bias_pct", "pred_noise_pct", "pred_total_pct", "pred_measured_pct", "check_noise_pct",
                        "check_total_pct", "clearly_better_than_even"])
            for r in self.sug_res["by_n"]:
                for which, sel in (("suggested", r["best"]), ("evenly spaced", r["even"])):
                    p = sel["pred"]
                    w.writerow([r["n"], which, sel["name"], ai.format_stops(sel["stops"]), ai.largest_gap(sel["stops"], n),
                                r["dwell"] * t0, r["n"] * r["dwell"] * t0, p["bias_pct"], p["sd_pct"], p["error_pct"],
                                p["measured_pct"], p.get("check_sd_pct", ""), p.get("check_error_pct", ""),
                                r["better"] if which == "suggested" and not r["same_as_even"] else ""])
        return name
