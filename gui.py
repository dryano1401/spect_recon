"""PyQt6 GUI: load SPECT projections, Poisson-thin them, inspect, and export DICOM."""
from __future__ import annotations

import os

# The projector runs many small matrix products from a thread pool; one BLAS thread each avoids oversubscription
# (measured: 5.3 s -> 3.8 s per full pass). Must be set before numpy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import pipeline as pl  # noqa: E402
from gui_recon import ReconMixin  # noqa: E402
from gui_structs import StructuresMixin  # noqa: E402
from spect_io import NotProjectionData, ProjectionSet, scan_for_projections  # noqa: E402
from thinning import binomial_z, spawn_rng, thin_frames  # noqa: E402

APP_NAME = "SPECT Poisson Thinning"
PRESETS = (100, 75, 50, 25, 10, 5, 2, 1)
CMAPS = ("gray_r", "gray", "hot", "magma", "viridis", "inferno")


def parse_levels(text: str) -> list[float]:
    """'50, 25 10;5' -> [50.0, 25.0, 10.0, 5.0]; raises ValueError on bad input."""
    parts = [p for p in re.split(r"[,\s;]+", text.strip()) if p]
    if not parts:
        raise ValueError("enter at least one retain level (%)")
    levels = []
    for p in parts:
        v = float(p.rstrip("%"))
        if not (0 < v <= 100):
            raise ValueError(f"retain level {v:g}% must be in (0, 100]")
        if v not in levels:
            levels.append(v)
    return levels


class JobWorker(QtCore.QObject):
    """Runs fn(progress, log, cancel) off the GUI thread (thinning/export batches and reconstructions)."""

    progress = QtCore.pyqtSignal(int, int, str)
    log = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(object, str, bool)  # result, message, failed/cancelled

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @QtCore.pyqtSlot()
    def run(self):
        try:
            res = self.fn(lambda d, t, m="": self.progress.emit(int(d), int(t), str(m)), self.log.emit, lambda: self._cancel)
            self.finished.emit(res, "", False)
        except InterruptedError:
            self.finished.emit(None, "Cancelled", True)
        except Exception as exc:  # report, don't crash the GUI thread
            import traceback
            traceback.print_exc()
            self.finished.emit(None, f"ERROR: {exc}", True)


class PlotPanel(QtWidgets.QWidget):
    """Matplotlib canvas + the standard zoom/pan toolbar."""

    def __init__(self):
        super().__init__()
        self.fig = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)


def other_study(loaded, new) -> bool:
    """True if none of the new projection sets belongs to a study that is already loaded (the next patient)."""
    uid = lambda ps: str(ps.header.get("StudyInstanceUID", ""))                      # noqa: E731
    have, got = {uid(ps) for ps in loaded} - {""}, {uid(ps) for ps in new} - {""}
    return bool(have) and bool(got) and not (have & got)


def ask_other_study(parent, title: str) -> str:
    """What to do with files of another study: "new" (clear what is loaded first), "add" or "cancel"."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setText("These files are from a different study than the data that is loaded.")
    box.setInformativeText("Start a new patient (clears the loaded data, the CT and all results), or add them to what "
                           "is loaded?")
    new = box.addButton("New patient (clear loaded)", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
    add = box.addButton("Add to loaded", QtWidgets.QMessageBox.ButtonRole.ActionRole)
    box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(new)
    box.exec()
    return "new" if box.clickedButton() is new else "add" if box.clickedButton() is add else "cancel"


class MainWindow(ReconMixin, StructuresMixin, QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings("PoissonThinning", "SpectThin")
        self.sets: list[ProjectionSet] = []
        self.thinned: np.ndarray | None = None
        self._updating = False
        self._thread: QtCore.QThread | None = None
        self._worker: JobWorker | None = None
        self._job_done = None
        self._init_recon_state()

        self.preview_timer = QtCore.QTimer(self, singleShot=True, interval=150)
        self.preview_timer.timeout.connect(self.run_preview)
        self.cine_timer = QtCore.QTimer(self, interval=120)
        self.cine_timer.timeout.connect(self._cine_step)

        self._build_ui()
        self._build_menu()
        self.statusBar().showMessage("Load projection DICOM files (File > Open, or drop them on the window).")

    # ================================================================== UI construction
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        a = m.addAction("Add projection file(s)...")
        a.setShortcut("Ctrl+O")
        a.triggered.connect(self.add_files_dialog)
        a = m.addAction("Add folder...")
        a.triggered.connect(self.add_folder_dialog)
        m.addSeparator()
        a = m.addAction("Quit")
        a.setShortcut("Ctrl+Q")
        a.triggered.connect(self.close)

    def _build_ui(self):
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # ------------------------------------------------------------ left column
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        lv.addWidget(self._build_datasets_group())
        lv.addWidget(self._build_thinning_group())
        lv.addWidget(self._build_recon_group())
        lv.addWidget(self._build_batch_group())
        lv.addWidget(self._build_job_bar())
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(470)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        splitter.addWidget(scroll)

        # ------------------------------------------------------------ right column
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(6, 6, 6, 6)
        rv.addWidget(self._build_display_bar())
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_projection_tab(), "Projections")
        self.tabs.addTab(self._build_sinogram_tab(), "Sinogram")
        self.tabs.addTab(self._build_stats_tab(), "Statistics")
        self.tabs.addTab(self._build_info_tab(), "DICOM info")
        self.tabs.addTab(self._build_recon_tab(), "Reconstruction")
        self.tabs.addTab(self._build_organs_tab(), "Organs")
        self.tabs.addTab(self._build_study_tab(), "Dose study")
        self.tabs.currentChanged.connect(lambda _i: self.refresh_view())
        rv.addWidget(self.tabs, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)

    # ---- datasets
    def _build_datasets_group(self):
        g = QtWidgets.QGroupBox("1. Projection datasets")
        v = QtWidgets.QVBoxLayout(g)
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(110)
        self.list.setToolTip("Select to view/preview. Checked datasets are included in the batch export.")
        self.list.currentRowChanged.connect(self.on_dataset_changed)
        v.addWidget(self.list)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add files...", self.add_files_dialog), ("Add folder...", self.add_folder_dialog),
                         ("Remove", self.remove_current), ("New patient (clear all)", self.clear_all)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _checked=False, f=fn: f())
            row.addWidget(b)
        b.setToolTip("Clears the loaded datasets, the CT and every reconstruction and result, ready for the next patient. "
                     "Settings are kept.")
        v.addLayout(row)
        return g

    # ---- thinning controls
    def _build_thinning_group(self):
        g = QtWidgets.QGroupBox("2. Poisson thinning (preview)")
        v = QtWidgets.QVBoxLayout(g)
        form = QtWidgets.QFormLayout()

        self.pct_spin = QtWidgets.QDoubleSpinBox()
        self.pct_spin.setRange(0.01, 100.0)
        self.pct_spin.setDecimals(3)
        self.pct_spin.setValue(25.0)
        self.pct_spin.setSuffix(" %")
        self.pct_spin.setKeyboardTracking(False)
        self.pct_spin.setToolTip("Probability that each recorded count is kept (binomial thinning).")
        self.pct_spin.valueChanged.connect(lambda x: self._set_retain(x, "spin"))
        form.addRow("Counts retained", self.pct_spin)

        self.pct_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.pct_slider.setRange(0, 1000)  # log scale 0.01 % .. 100 %
        self.pct_slider.valueChanged.connect(lambda s: self._set_retain(10 ** (-2 + 4 * s / 1000.0), "slider"))
        form.addRow("", self.pct_slider)

        presets = QtWidgets.QHBoxLayout()
        for pct in PRESETS:
            b = QtWidgets.QToolButton()
            b.setText(f"{pct}")
            b.setToolTip(f"Retain {pct}% of counts")
            b.clicked.connect(lambda _c=False, x=pct: self._set_retain(float(x), "preset"))
            presets.addWidget(b)
        form.addRow("Presets (%)", presets)

        self.time_spin = QtWidgets.QDoubleSpinBox()
        self.time_spin.setRange(0.001, 10000)
        self.time_spin.setDecimals(3)
        self.time_spin.setSuffix(" s")
        self.time_spin.setKeyboardTracking(False)
        self.time_spin.setToolTip("Equivalent acquisition time per view (original time x retained fraction).")
        self.time_spin.valueChanged.connect(self._on_time_spin)
        self.time_lbl = QtWidgets.QLabel("")
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.time_spin)
        trow.addWidget(self.time_lbl, 1)
        form.addRow("Equivalent time / view", trow)

        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(12345)
        self.seed_spin.setKeyboardTracking(False)
        self.seed_spin.valueChanged.connect(lambda _v: self.schedule_preview())
        reroll = QtWidgets.QPushButton("Re-roll")
        reroll.setToolTip("Draw a new random seed (new noise realization).")
        reroll.clicked.connect(self.reroll_seed)
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.seed_spin, 1)
        srow.addWidget(reroll)
        form.addRow("Random seed", srow)
        v.addLayout(form)

        self.win_box = QtWidgets.QGroupBox("Energy windows to thin")
        self.win_layout = QtWidgets.QVBoxLayout(self.win_box)
        self.win_checks: list[QtWidgets.QCheckBox] = []
        v.addWidget(self.win_box)

        row = QtWidgets.QHBoxLayout()
        self.live_chk = QtWidgets.QCheckBox("Live preview")
        self.live_chk.setChecked(True)
        self.apply_btn = QtWidgets.QPushButton("Apply thinning")
        self.apply_btn.clicked.connect(self.run_preview)
        row.addWidget(self.live_chk)
        row.addStretch(1)
        row.addWidget(self.apply_btn)
        v.addLayout(row)

        self.expect_lbl = QtWidgets.QLabel("")
        self.expect_lbl.setWordWrap(True)
        v.addWidget(self.expect_lbl)
        self._set_retain(25.0, "init")
        return g

    # ---- batch export
    def _build_batch_group(self):
        g = QtWidgets.QGroupBox("4. Batch study (thin, export, reconstruct)")
        v = QtWidgets.QVBoxLayout(g)
        form = QtWidgets.QFormLayout()
        self.levels_edit = QtWidgets.QLineEdit("50, 25, 10")
        self.levels_edit.setToolTip("Retain levels in %, comma separated. Each level gets its own output folder(s).")
        self.levels_edit.textChanged.connect(self._update_estimate)
        self.unit_combo = QtWidgets.QComboBox()
        self.unit_combo.addItems(["% retained", "s / view"])
        self.unit_combo.setToolTip("Enter levels as a percentage of counts kept, or as equivalent time per view.")
        self._unit_prev = 0
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        lrow = QtWidgets.QHBoxLayout()
        lrow.addWidget(self.levels_edit, 1)
        lrow.addWidget(self.unit_combo)
        form.addRow("Levels", lrow)
        self.nreal_spin = QtWidgets.QSpinBox()
        self.nreal_spin.setRange(1, 1000)
        self.nreal_spin.setValue(1)
        self.nreal_spin.setToolTip("Independent noise realizations per level (seeds derived from the seed above).")
        self.nreal_spin.valueChanged.connect(self._update_estimate)
        form.addRow("Realizations / level", self.nreal_spin)
        self.scale_chk = QtWidgets.QCheckBox("Scale frame duration by retained fraction")
        self.scale_chk.setChecked(True)
        self.scale_chk.setToolTip("Rewrites ActualFrameDuration (0018,1242) as original x p, so count rate "
                                  "(and therefore quantitation) is unchanged. Untick to keep the original duration.")
        form.addRow("", self.scale_chk)
        self.out_edit = QtWidgets.QLineEdit(self.settings.value("out_dir", str(Path.home() / "thinned_spect")))
        browse = QtWidgets.QPushButton("...")
        browse.setFixedWidth(32)
        browse.clicked.connect(self.browse_out)
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(self.out_edit, 1)
        orow.addWidget(browse)
        form.addRow("Output folder", orow)
        v.addLayout(form)

        self.estimate_lbl = QtWidgets.QLabel("")
        self.estimate_lbl.setWordWrap(True)
        v.addWidget(self.estimate_lbl)
        self.write_chk = QtWidgets.QCheckBox("Write thinned DICOM projections")
        self.write_chk.setChecked(True)
        self.recon_chk = QtWidgets.QCheckBox("Reconstruct each + compute VOI metrics (section 3 settings)")
        self.recon_chk.setToolTip("Reconstructs the full-count reference once per bed, defines the VOIs on it, then reconstructs "
                                  "every thinned dataset and measures VOI total, noise and bias. Results: 'Dose study' tab + CSVs.")
        self.save_vol_chk = QtWidgets.QCheckBox("Save reconstructed volumes (.npy)")
        for c in (self.write_chk, self.recon_chk, self.save_vol_chk):
            c.toggled.connect(self._update_estimate)
            v.addWidget(c)
        v.addWidget(self._build_compare_filters_row())
        self.gen_btn = QtWidgets.QPushButton("Run batch")
        self.gen_btn.clicked.connect(self.start_batch)
        v.addWidget(self.gen_btn)
        self._update_estimate()
        return g

    def _build_job_bar(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_job)
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_btn)
        v.addLayout(row)
        self.batch_log = QtWidgets.QLabel("")
        self.batch_log.setWordWrap(True)
        self.batch_log.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.batch_log)
        return w

    def _make_plot_panel(self):
        return PlotPanel()

    # ---- shared display bar
    def _build_display_bar(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QtWidgets.QLabel("Energy window"))
        self.win_combo = QtWidgets.QComboBox()
        self.win_combo.setMinimumWidth(260)
        self.win_combo.currentIndexChanged.connect(lambda _i: self.refresh_view())
        h.addWidget(self.win_combo)
        h.addWidget(QtWidgets.QLabel("Colormap"))
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(CMAPS)
        self.cmap_combo.currentIndexChanged.connect(lambda _i: self.refresh_view())
        h.addWidget(self.cmap_combo)
        self.auto_chk = QtWidgets.QCheckBox("Auto max")
        self.auto_chk.setChecked(True)
        self.auto_chk.toggled.connect(lambda _b: self.refresh_view())
        h.addWidget(self.auto_chk)
        self.vmax_spin = QtWidgets.QDoubleSpinBox()
        self.vmax_spin.setRange(0.5, 100000)
        self.vmax_spin.setValue(10)
        self.vmax_spin.setKeyboardTracking(False)
        self.vmax_spin.valueChanged.connect(lambda _v: self.refresh_view())
        h.addWidget(self.vmax_spin)
        self.norm_chk = QtWidgets.QCheckBox("Display thinned Ã· p")
        self.norm_chk.setChecked(True)
        self.norm_chk.setToolTip("Rescale the thinned image by 1/p so original and thinned share one intensity scale.")
        self.norm_chk.toggled.connect(lambda _b: self.refresh_view())
        h.addWidget(self.norm_chk)
        h.addStretch(1)
        return w

    # ---- projection tab
    def _build_projection_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.proj_plot = PlotPanel()
        fig = self.proj_plot.fig
        gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.1])
        self.ax_o = fig.add_subplot(gs[0, 0])
        self.ax_t = fig.add_subplot(gs[0, 1])
        self.ax_c = fig.add_subplot(gs[1, :])
        blank = np.zeros((8, 8))
        self.im_o = self.ax_o.imshow(blank, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        self.im_t = self.ax_t.imshow(blank, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        for ax in (self.ax_o, self.ax_t):
            ax.set_xticks([])
            ax.set_yticks([])
        self.cbar = fig.colorbar(self.im_t, ax=[self.ax_o, self.ax_t], shrink=0.85, pad=0.01)
        self.cbar.set_label("counts / pixel")
        v.addWidget(self.proj_plot, 1)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Detector"))
        self.proj_det = QtWidgets.QComboBox()
        self.proj_det.currentIndexChanged.connect(lambda _i: self.refresh_view())
        row.addWidget(self.proj_det)
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self._toggle_cine)
        row.addWidget(self.play_btn)
        self.view_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.view_slider.valueChanged.connect(lambda _v: self.refresh_view())
        row.addWidget(self.view_slider, 1)
        self.view_lbl = QtWidgets.QLabel("View -")
        self.view_lbl.setMinimumWidth(170)
        row.addWidget(self.view_lbl)
        v.addLayout(row)
        return w

    # ---- sinogram tab
    def _build_sinogram_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.sino_plot = PlotPanel()
        fig = self.sino_plot.fig
        self.sax_o, self.sax_t = fig.subplots(1, 2, sharey=True)
        blank = np.zeros((8, 8))
        self.sim_o = self.sax_o.imshow(blank, cmap="gray_r", aspect="auto", interpolation="nearest")
        self.sim_t = self.sax_t.imshow(blank, cmap="gray_r", aspect="auto", interpolation="nearest")
        v.addWidget(self.sino_plot, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Detectors"))
        self.sino_det = QtWidgets.QComboBox()
        self.sino_det.currentIndexChanged.connect(lambda _i: self.refresh_view())
        row.addWidget(self.sino_det)
        row.addWidget(QtWidgets.QLabel("Slice (row)"))
        self.row_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.row_slider.valueChanged.connect(lambda _v: self.refresh_view())
        row.addWidget(self.row_slider, 1)
        self.row_lbl = QtWidgets.QLabel("row -")
        self.row_lbl.setMinimumWidth(80)
        row.addWidget(self.row_lbl)
        v.addLayout(row)
        return w

    # ---- statistics tab
    def _build_stats_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.stats_table = QtWidgets.QTableWidget(0, 8)
        self.stats_table.setHorizontalHeaderLabels(
            ["Energy window", "Thinned?", "Original counts", "Thinned counts", "Measured retained",
             "Expected retained", "z (vs binomial)", "Mean cts/pixel orig â†’ thin"])
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.stats_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.stats_table)
        self.stats_note = QtWidgets.QLabel(
            "z compares the measured total with Binomial(N, p). |z| below about 3 means the thinned total is "
            "statistically consistent with exact Poisson thinning at the requested fraction.")
        self.stats_note.setWordWrap(True)
        v.addWidget(self.stats_note)
        v.addStretch(1)
        return w

    # ---- info tab
    def _build_info_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.info_tree = QtWidgets.QTreeWidget()
        self.info_tree.setColumnCount(2)
        self.info_tree.setHeaderLabels(["Item", "Value"])
        self.info_tree.setColumnWidth(0, 300)
        self.info_tree.setAlternatingRowColors(True)
        v.addWidget(self.info_tree, 1)
        b = QtWidgets.QPushButton("Full DICOM header...")
        b.clicked.connect(self.show_full_header)
        v.addWidget(b, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        return w

    # ================================================================== dataset management
    def dragEnterEvent(self, e: QtGui.QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QtGui.QDropEvent):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def _start_dir(self) -> str:
        return str(self.settings.value("in_dir", str(Path.home())))

    def add_files_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open SPECT projection DICOM file(s)",
                                                          self._start_dir(), "DICOM (*.dcm *.DCM *);;All files (*)")
        if paths:
            self.settings.setValue("in_dir", str(Path(paths[0]).parent))
            self.add_paths(paths)

    def add_folder_dialog(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder containing projection DICOM files", self._start_dir())
        if d:
            self.settings.setValue("in_dir", d)
            self.add_paths([d])

    def add_paths(self, paths):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.statusBar().showMessage("Scanning DICOM headers...")
            QtWidgets.QApplication.processEvents()
            found, skipped = scan_for_projections(paths)
            have = {ps.path.resolve() for ps in self.sets}
            problems = list(skipped)
            added = 0
            new: list[ProjectionSet] = []
            for f in found:
                if f.resolve() in have:
                    continue
                self.statusBar().showMessage(f"Loading {f.name} ...")
                QtWidgets.QApplication.processEvents()
                try:
                    ps = ProjectionSet(f)
                except NotProjectionData as exc:
                    problems.append(str(exc))
                    continue
                except Exception as exc:  # decode errors etc.
                    problems.append(f"{f.name}: {exc}")
                    continue
                new.append(ps)
                have.add(f.resolve())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if other_study(self.sets, new):                       # the next patient: do not mix it with the loaded one
            ans = self._ask_other_study()
            if ans == "cancel" or (ans == "new" and not self.clear_all(confirm=False)):
                self.statusBar().showMessage("Nothing loaded.")
                return
        for ps in new:
            self.sets.append(ps)
            item = QtWidgets.QListWidgetItem(f"{ps.name}   [{ps.path.name}]  {ps.n_win}x{ps.n_det}x{ps.n_view} views, "
                                             f"{ps.rows}x{ps.cols}")
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            item.setToolTip(str(ps.path))
            self.list.addItem(item)
            added += 1
        if added and self.list.currentRow() < 0:
            self.list.setCurrentRow(0)
        elif added:
            self.list.setCurrentRow(self.list.count() - added)
        self.statusBar().showMessage(f"Loaded {added} projection set(s); {len(self.sets)} total.")
        if added:
            self._detect_ct()
        self._update_estimate()
        if problems and not added:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "No projection data loaded:\n\n" + "\n".join(problems[:15]))
        elif problems:
            self.statusBar().showMessage(f"Loaded {added}; skipped: " + "; ".join(problems[:3]))

    def remove_current(self):
        r = self.list.currentRow()
        if r < 0:
            return
        self.list.takeItem(r)
        del self.sets[r]
        self.thinned = None
        if not self.sets:
            self.on_dataset_changed(-1)
        self._update_estimate()

    def _ask_other_study(self) -> str:
        return ask_other_study(self, APP_NAME)

    def clear_all(self, confirm: bool = True) -> bool:
        """New patient: forget the loaded datasets, the CT and every reconstruction and result.  Settings are kept."""
        if self._thread is not None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "A job is running. Cancel it or wait for it to finish first.")
            return False
        if confirm and (self.ref_recon or self.prev_recon or self.study_summary):
            ans = QtWidgets.QMessageBox.question(
                self, APP_NAME, "Clear the loaded datasets, the CT and all results, to start the next patient?\n\n"
                "Results that were not saved are lost. Settings are kept.")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        self.list.clear()
        self.sets.clear()
        self.thinned = None
        self.reset_recon()
        self.on_dataset_changed(-1)
        self._update_estimate()
        self.statusBar().showMessage("Cleared. Add the next patient's projection files.")
        return True

    def cur(self) -> ProjectionSet | None:
        r = self.list.currentRow()
        return self.sets[r] if 0 <= r < len(self.sets) else None

    def on_dataset_changed(self, _row: int):
        ps = self.cur()
        self.cine_timer.stop()
        self.play_btn.setChecked(False)
        self._updating = True
        # energy window controls
        old_sel = [c.isChecked() for c in self.win_checks]
        for c in self.win_checks:
            c.setParent(None)
        self.win_checks = []
        self.win_combo.clear()
        self.proj_det.clear()
        self.sino_det.clear()
        if ps is not None:
            for w in ps.windows:
                c = QtWidgets.QCheckBox(w.short() + (f"   ({w.label})" if w.label else ""))
                c.setChecked(old_sel[w.index] if w.index < len(old_sel) else True)
                c.toggled.connect(lambda _b: self._on_window_selection())
                self.win_layout.addWidget(c)
                self.win_checks.append(c)
                self.win_combo.addItem(w.short())
            self.proj_det.addItems([f"Detector {d + 1}" for d in range(ps.n_det)])
            self.sino_det.addItems([f"Detector {d + 1}" for d in range(ps.n_det)] + (["Both (sorted by angle)"] if ps.n_det > 1 else []))
            self.sino_det.setCurrentIndex(self.sino_det.count() - 1)
            self.view_slider.setRange(0, ps.n_view - 1)
            self.view_slider.setValue(min(self.view_slider.value(), ps.n_view - 1))
            self.row_slider.setRange(0, ps.rows - 1)
            self.row_slider.setValue(ps.rows // 2)
            dur = (ps.frame_duration_ms or 0) / 1000.0
            self.time_spin.setEnabled(dur > 0)
            self.time_spin.setMaximum(dur if dur > 0 else 10000)
            self.time_lbl.setText(f"of {dur:.3f} s" if dur > 0 else "(no duration in file)")
        self._updating = False
        self._set_retain(self.pct_spin.value(), "dataset")
        self._fill_info()
        self.run_preview()

    # ================================================================== thinning controls
    def retain(self) -> float:
        return self.pct_spin.value() / 100.0

    def selected_windows(self) -> list[int]:
        return [i for i, c in enumerate(self.win_checks) if c.isChecked()]

    def _set_retain(self, pct: float, source: str):
        if self._updating:
            return
        pct = min(100.0, max(0.01, float(pct)))
        self._updating = True
        try:
            if source != "slider":
                self.pct_slider.setValue(int(round((math.log10(pct) + 2) / 4 * 1000)))
            if source != "spin":
                self.pct_spin.setValue(pct)
            ps = self.cur()
            dur = (ps.frame_duration_ms or 0) / 1000.0 if ps else 0.0
            if source != "time" and dur > 0:
                self.time_spin.setValue(min(dur, max(0.001, pct / 100.0 * dur)))
        finally:
            self._updating = False
        self._update_expect()
        if source != "init":
            self.schedule_preview()

    def _on_time_spin(self, t: float):
        ps = self.cur()
        if self._updating or ps is None or not ps.frame_duration_ms:
            return
        self._set_retain(100.0 * t / (ps.frame_duration_ms / 1000.0), "time")

    def _on_window_selection(self):
        if not self._updating:
            self._update_expect()
            self.schedule_preview()

    def reroll_seed(self):
        self.seed_spin.setValue(int(np.random.SeedSequence().generate_state(1)[0] & 0x7FFFFFFF))

    def _update_expect(self):
        ps = self.cur()
        if ps is None:
            self.expect_lbl.setText("")
            return
        tot = ps.window_totals(ps.frame_sums)
        sel = self.selected_windows()
        n0 = int(sum(tot[w] for w in sel))
        p = self.retain()
        text = (f"Selected windows: {n0:,} counts â†’ about {int(round(n0 * p)):,} expected "
                f"(Â±{math.sqrt(max(n0 * p * (1 - p), 0)):,.0f}).")
        if ps.frame_duration_ms:
            t0 = ps.frame_duration_ms / 1000.0
            text += (f"\nEquivalent scan: {t0 * p:.2f} s/view (original {t0:.2f} s) â†’ "
                     f"{t0 * p * ps.n_view:.0f} s per bed vs {t0 * ps.n_view:.0f} s "
                     f"(both detectors run together; bed motion excluded).")
            beds = self._checked_sets()
            if len(beds) > 1:
                text += (f"\n{len(beds)} beds ticked: {sum(b.frame_duration_ms or 0 for b in beds) / 1000.0 * p * ps.n_view:.0f} s "
                         f"vs {sum(b.frame_duration_ms or 0 for b in beds) / 1000.0 * ps.n_view:.0f} s total acquisition.")
        self.expect_lbl.setText(text)

    def schedule_preview(self):
        if self.live_chk.isChecked() and self.cur() is not None:
            self.preview_timer.start()

    def run_preview(self):
        ps = self.cur()
        if ps is None:
            self.thinned = None
            self.refresh_view()
            return
        p = self.retain()
        t0 = time.perf_counter()
        rng = spawn_rng(self.seed_spin.value(), p, 0, ps.key)
        self.thinned = thin_frames(ps.counts, p, rng, ps.frame_mask(self.selected_windows()))
        self._thin_sums = self.thinned.reshape(ps.n_frames, -1).sum(axis=1, dtype=np.int64)
        self.statusBar().showMessage(f"Thinned {ps.name} to {p * 100:g}% in {time.perf_counter() - t0:.2f} s "
                                     f"(seed {self.seed_spin.value()}).")
        self.refresh_view()

    # ================================================================== plotting
    def _display_scale(self, ps: ProjectionSet, window: int) -> float:
        p = self.retain()
        if self.norm_chk.isChecked() and p > 0 and window in self.selected_windows():
            return 1.0 / p
        return 1.0

    def _vmax(self, ps: ProjectionSet, window: int) -> float:
        return ps.auto_vmax(window) if self.auto_chk.isChecked() else float(self.vmax_spin.value())

    def refresh_view(self):
        if self._updating:
            return
        ps = self.cur()
        self.vmax_spin.setEnabled(not self.auto_chk.isChecked())
        if ps is None:
            self._clear_plots()
            return
        self._update_expect()
        tab = self.tabs.currentIndex()
        if tab == 0:
            self._draw_projection(ps)
        elif tab == 1:
            self._draw_sinogram(ps)
        elif tab == 2:
            self._fill_stats(ps)
        elif self.tabs.currentWidget() is self.recon_tab:
            self._draw_recon(ps)
        elif self.tabs.currentWidget() is self.organs_tab:
            self._fill_organs()

    def _clear_plots(self):
        for im in (self.im_o, self.im_t):
            im.set_data(np.zeros((8, 8)))
        self.ax_o.set_title("")
        self.ax_t.set_title("")
        self.ax_c.clear()
        self.proj_plot.canvas.draw_idle()
        self.stats_table.setRowCount(0)
        self.info_tree.clear()

    def _draw_projection(self, ps: ProjectionSet):
        w, d, v = self.win_combo.currentIndex(), self.proj_det.currentIndex(), self.view_slider.value()
        if min(w, d, v) < 0:
            return
        f = int(ps.index[w, d, v])
        p = self.retain()
        orig = ps.counts[f].astype(float)
        thin = (self.thinned[f] if self.thinned is not None else ps.counts[f]).astype(float)
        scale = self._display_scale(ps, w)
        vmax = self._vmax(ps, w)
        cmap = self.cmap_combo.currentText()
        for im, data in ((self.im_o, orig), (self.im_t, thin * scale)):
            im.set_data(data)
            im.set_cmap(cmap)
            im.set_clim(0, vmax)
        self.cbar.update_normal(self.im_t)
        self.cbar.set_label("counts / pixel" + (" (thinned Ã· p)" if scale != 1.0 else ""))
        self.ax_o.set_title(f"Original   {int(orig.sum()):,} counts in frame")
        label = f"Thinned to {p * 100:g}%   {int(thin.sum()):,} counts in frame" if w in self.selected_windows() \
            else "Window not thinned (copied unchanged)"
        self.ax_t.set_title(label)

        # counts per view
        ax = self.ax_c
        ax.clear()
        idx = ps.index[w, d, :]
        views = np.arange(1, ps.n_view + 1)
        ax.plot(views, ps.frame_sums[idx], label="original", color="tab:blue")
        if self.thinned is not None:
            ax.plot(views, self._thin_sums[idx] * scale, label="thinned" + (" Ã· p" if scale != 1 else ""),
                    color="tab:red")
        ax.axvline(v + 1, color="k", lw=0.8, ls="--")
        ax.set_xlim(1, ps.n_view)
        ax.set_xlabel("view")
        ax.set_ylabel("counts / view")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        self.proj_plot.canvas.draw_idle()
        ang = ps.angles[d, v]
        self.view_lbl.setText(f"View {v + 1}/{ps.n_view}   {ang:.1f}Â°   frame {f}")

    def _draw_sinogram(self, ps: ProjectionSet):
        w = self.win_combo.currentIndex()
        sel = self.sino_det.currentIndex()
        if w < 0 or sel < 0:
            return
        dets = list(range(ps.n_det)) if (ps.n_det > 1 and sel == ps.n_det) else [sel]
        frames = np.concatenate([ps.index[w, d, :] for d in dets])
        ang = np.concatenate([ps.angles[d] for d in dets])
        if len(dets) > 1:
            ang = ang % 360.0
        order = np.argsort(ang, kind="stable")
        frames, ang = frames[order], ang[order]
        row = self.row_slider.value()
        scale = self._display_scale(ps, w)
        vmax = self._vmax(ps, w)
        so = ps.counts[frames, row, :].astype(float)
        st = (self.thinned[frames, row, :] if self.thinned is not None else ps.counts[frames, row, :]).astype(float) * scale
        extent = [0, ps.cols, float(ang[-1]), float(ang[0])]
        cmap = self.cmap_combo.currentText()
        for im, data in ((self.sim_o, so), (self.sim_t, st)):
            im.set_data(data)
            im.set_extent(extent)
            im.set_cmap(cmap)
            im.set_clim(0, vmax)
        self.sax_o.set_xlim(0, ps.cols)
        self.sax_o.set_ylim(float(ang[-1]), float(ang[0]))
        self.sax_o.set_title("Original sinogram")
        p = self.retain()
        self.sax_t.set_title(f"Thinned to {p * 100:g}%" if w in self.selected_windows() else "Window not thinned")
        self.sax_o.set_ylabel("acquisition angle (deg)")
        for ax in (self.sax_o, self.sax_t):
            ax.set_xlabel("detector column")
        self.sino_plot.canvas.draw_idle()
        self.row_lbl.setText(f"row {row}")

    def _toggle_cine(self, on: bool):
        self.play_btn.setText("Pause" if on else "Play")
        if on and self.cur() is not None:
            self.cine_timer.start()
        else:
            self.cine_timer.stop()

    def _cine_step(self):
        ps = self.cur()
        if ps is None or self.tabs.currentIndex() != 0:
            return
        self.view_slider.setValue((self.view_slider.value() + 1) % ps.n_view)

    # ================================================================== statistics / info
    def _fill_stats(self, ps: ProjectionSet):
        t = self.stats_table
        t.setRowCount(0)
        if self.thinned is None:
            return
        p = self.retain()
        orig = ps.window_totals(ps.frame_sums)
        thin = ps.window_totals(self._thin_sums)
        sel = set(self.selected_windows())
        npix = ps.rows * ps.cols * ps.n_det * ps.n_view
        for w in ps.windows:
            i = w.index
            on = i in sel
            exp = p if on else 1.0
            meas = thin[i] / orig[i] if orig[i] else float("nan")
            z = binomial_z(float(thin[i]), float(orig[i]), p) if on else 0.0
            cells = [w.short(), "yes" if on else "no", f"{orig[i]:,}", f"{thin[i]:,}", f"{meas * 100:.3f} %",
                     f"{exp * 100:.3f} %", f"{z:+.2f}" if on else "-",
                     f"{orig[i] / npix:.4f} â†’ {thin[i] / npix:.4f}"]
            r = t.rowCount()
            t.insertRow(r)
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c >= 2:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, item)
        t.resizeColumnsToContents()

    def _fill_info(self):
        tree = self.info_tree
        tree.clear()
        ps = self.cur()
        if ps is None:
            return
        sections: dict[str, QtWidgets.QTreeWidgetItem] = {}
        for sec, item, val in ps.info_rows():
            if sec not in sections:
                top = QtWidgets.QTreeWidgetItem([sec])
                f = top.font(0)
                f.setBold(True)
                top.setFont(0, f)
                tree.addTopLevelItem(top)
                sections[sec] = top
            sections[sec].addChild(QtWidgets.QTreeWidgetItem([item, val]))
        tree.expandAll()
        tree.setColumnWidth(0, 320)

    def show_full_header(self):
        ps = self.cur()
        if ps is None:
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"DICOM header - {ps.path.name}")
        dlg.resize(1000, 700)
        lay = QtWidgets.QVBoxLayout(dlg)
        search = QtWidgets.QLineEdit()
        search.setPlaceholderText("Filter lines (e.g. 'Energy', '0054', 'Siemens')...")
        lay.addWidget(search)
        text = QtWidgets.QPlainTextEdit()
        text.setReadOnly(True)
        text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(text, 1)
        lines = ps.header_text().splitlines()
        text.setPlainText("\n".join(lines))
        search.textChanged.connect(lambda s: text.setPlainText(
            "\n".join(l for l in lines if s.lower() in l.lower()) if s else "\n".join(lines)))
        dlg.exec()

    # ================================================================== batch export
    def browse_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def _checked_sets(self) -> list[ProjectionSet]:
        return [ps for i, ps in enumerate(self.sets)
                if self.list.item(i).checkState() == QtCore.Qt.CheckState.Checked]

    def _ref_duration_s(self) -> float | None:
        for ps in self._checked_sets() or self.sets:
            if ps.frame_duration_ms:
                return ps.frame_duration_ms / 1000.0
        return None

    def _levels_pct(self) -> list[float]:
        """Levels from the text box, converted to % retained (box may hold seconds per view)."""
        if self.unit_combo.currentIndex() == 0:
            return parse_levels(self.levels_edit.text())
        dur = self._ref_duration_s()
        if not dur:
            raise ValueError("load a dataset with a frame duration to enter levels in seconds")
        pct = []
        for s in re.split(r"[,\s;]+", self.levels_edit.text().strip()):
            if not s:
                continue
            v = 100.0 * float(s.rstrip("s")) / dur
            if not (0 < v <= 100):
                raise ValueError(f"{s} s/view is outside (0, {dur:.2f}] s")
            if round(v, 6) not in pct:
                pct.append(round(v, 6))
        if not pct:
            raise ValueError("enter at least one level")
        return pct

    def _on_unit_changed(self, idx: int):
        """Convert the numbers in the box when the unit is switched."""
        dur = self._ref_duration_s()
        old = self._unit_prev
        self._unit_prev = idx
        if not dur or old == idx:
            return
        try:
            vals = [float(s.rstrip("%s")) for s in re.split(r"[,\s;]+", self.levels_edit.text().strip()) if s]
        except ValueError:
            return
        conv = [v * dur / 100.0 for v in vals] if idx == 1 else [100.0 * v / dur for v in vals]
        self.levels_edit.setText(", ".join(f"{c:.3g}" for c in conv))

    def _update_estimate(self, *_):
        try:
            levels = self._levels_pct()
            dur = self._ref_duration_s()
            eq = f"  ({', '.join(f'{lv * dur / 100.0:.2f}' for lv in levels)} s/view)" if dur else ""
        except ValueError as exc:
            self.estimate_lbl.setText(f"<span style='color:#b00'>{exc}</span>")
            return
        sets = self._checked_sets()
        reals = self.nreal_spin.value()
        n = len(levels) * reals * len(sets)
        text = f"{len(levels)} level(s){eq} \u00d7 {reals} realization(s) \u00d7 {len(sets)} dataset(s) = {n} thinned dataset(s)."
        if self.write_chk.isChecked():
            size = sum(ps.counts.size * 2 + 120_000 for ps in sets) * len(levels) * reals
            text += f" DICOM: about {size / 1e6:,.0f} MB."
        if self.recon_chk.isChecked():
            n_rec = n + len(sets)
            per = self._recon_seconds
            text += f" Reconstructions: {n_rec}" + (f", about {n_rec * per / 60:,.0f} min at the last measured {per:.0f} s each."
                                                       if per else " (run a reference reconstruction first to get a time estimate).")
        self.estimate_lbl.setText(text)

    # ---- background jobs
    def _set_busy(self, busy: bool):
        for b in (self.gen_btn, self.recon_ref_btn, self.recon_prev_btn):
            b.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)

    def start_job(self, fn, on_done, status: str):
        if self._thread is not None:
            return
        self._worker = JobWorker(fn)
        self._thread = QtCore.QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_job_progress)
        self._worker.log.connect(lambda m: self.batch_log.setText(m))
        self._worker.finished.connect(self._on_job_finished)
        self._job_done = on_done
        self.progress.setRange(0, 0)  # busy indicator until the first progress report
        self.batch_log.setText(status)
        self.statusBar().showMessage(status)
        self._set_busy(True)
        self._thread.start()

    def cancel_job(self):
        if self._worker is not None:
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.batch_log.setText("Cancelling after the current step ...")

    def _on_job_progress(self, done: int, total: int, msg: str):
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.batch_log.setText(f"{done}/{total}  {msg}")

    def _on_job_finished(self, result, message: str, failed: bool):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._worker = None
        self._set_busy(False)
        cb, self._job_done = self._job_done, None
        if failed:
            self.batch_log.setText(message)
            self.recon_status.setText(message)
            self.statusBar().showMessage(message)
            return
        cb(result)

    # ---- batch study
    def start_batch(self):
        try:
            levels = self._levels_pct()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, APP_NAME, str(exc))
            return
        sets = self._checked_sets()
        if not sets:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Load and tick at least one dataset first.")
            return
        windows = self.selected_windows()
        if not windows:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Tick at least one energy window to thin.")
            return
        write, do_recon = self.write_chk.isChecked(), self.recon_chk.isChecked()
        if not (write or do_recon):
            QtWidgets.QMessageBox.information(self, APP_NAME, "Tick 'Write thinned DICOM' and/or 'Reconstruct each'.")
            return
        out = self.out_edit.text().strip()
        if not out:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Choose an output folder.")
            return
        plan = None
        if do_recon:
            try:
                plan = self._recon_plan()
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, APP_NAME, str(exc))
                return
            if not all(self._check_recon_ready(ps, plan) for ps in sets[:1]):
                return
        out_path = Path(out)
        if out_path.exists() and any(out_path.glob("thin_*pct*_r[0-9]*")):
            ans = QtWidgets.QMessageBox.question(
                self, APP_NAME, "The output folder already contains thinned results; files with the same "
                                "level/realization will be overwritten. Continue?")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.settings.setValue("out_dir", out)
        nreal, seed, scale = self.nreal_spin.value(), self.seed_spin.value(), self.scale_chk.isChecked()

        def job(progress, log, cancel):
            return pl.run_study(sets, levels, nreal, seed, windows, out_path, scale_duration=scale, write_dicom=write,
                                plan=plan, ctx=self.ctx, progress=progress, cancel=cancel, log=log)

        def done(res):
            self.batch_log.setText(res["message"])
            self.statusBar().showMessage(res["message"].splitlines()[0])
            if res["summary"]:
                self.set_study(res["summary"], res["unit"])
                self.tabs.setCurrentWidget(self.study_tab)

        self.start_job(job, done, "Running batch ...")

    def closeEvent(self, e: QtGui.QCloseEvent):
        if self._thread is not None:
            self._worker.cancel()
            self._thread.quit()
            self._thread.wait(8000)
        self.ctx.close()
        super().closeEvent(e)


def main(argv=None) -> int:
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    paths = [a for a in (argv or sys.argv)[1:] if Path(a).exists()]
    if paths:
        QtCore.QTimer.singleShot(100, lambda: win.add_paths(paths))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
