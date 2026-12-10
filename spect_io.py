"""Load Siemens/DICOM NM SPECT projection sets and write thinned copies."""
from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.pixels import pixel_array as _dicom_pixel_array
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SIEMENS_WINDOW_LABELS = (0x0035, 0x1001)  # private: 'Photopeak', 'Scatter', ...


class NotProjectionData(Exception):
    """The file is not a usable multi-frame NM tomographic projection set."""


def is_projection_header(ds: pydicom.Dataset) -> bool:
    image_type = [str(x).upper() for x in ds.get("ImageType", [])]
    if ds.get("Modality") != "NM" or "TOMO" not in image_type:
        return False
    if any("RECON" in x for x in image_type):
        return False
    try:
        return int(ds.get("NumberOfFrames", 1)) > 1
    except (TypeError, ValueError):
        return False


@dataclass
class EnergyWindow:
    index: int  # 0-based position in EnergyWindowInformationSequence
    name: str
    lower: float
    upper: float
    label: str = ""  # Siemens private label (Photopeak / Scatter) if present

    def short(self) -> str:
        nm = self.name or "window"
        return f"W{self.index + 1}  {nm}  {self.lower:.0f}-{self.upper:.0f} keV"


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, (list, tuple, pydicom.multival.MultiValue)):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return str(v)


class ProjectionSet:
    """One multi-frame NM projection file: counts + acquisition geometry."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.header = pydicom.dcmread(self.path, stop_before_pixels=True)
        if not is_projection_header(self.header):
            raise NotProjectionData(f"{self.path.name}: not a multi-frame NM TOMO projection file")
        h = self.header

        arr = np.ascontiguousarray(_dicom_pixel_array(self.path))
        if arr.ndim != 3:
            raise NotProjectionData(f"{self.path.name}: expected (frames, rows, cols), got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            raise NotProjectionData(f"{self.path.name}: non-integer pixel data ({arr.dtype})")
        self.counts: np.ndarray = arr
        self.n_frames, self.rows, self.cols = arr.shape
        self.warnings: list[str] = []
        slope = h.get("RescaleSlope")
        if slope is not None and float(slope) != 1.0:
            self.warnings.append(f"RescaleSlope={slope}: thinning acts on stored pixel values, not rescaled ones")

        self._parse_geometry()
        self.windows = self._parse_windows()
        self.key = zlib.crc32(str(h.get("SOPInstanceUID", self.path.name)).encode())
        self.frame_duration_ms = self._frame_duration_ms()
        self._frame_sums: np.ndarray | None = None
        self._vmax: dict[int, float] = {}

    # ------------------------------------------------------------------ geometry
    def _vec(self, name: str, default: int) -> np.ndarray:
        v = self.header.get(name)
        if v is not None and len(v) == self.n_frames:
            return np.asarray([int(x) for x in v], dtype=int)
        return np.full(self.n_frames, default, dtype=int)

    def _parse_geometry(self) -> None:
        win = self._vec("EnergyWindowVector", 1)
        det = self._vec("DetectorVector", 1)
        self.win_vec0 = win - win.min()  # 0-based energy window of each frame
        det0 = det - det.min()
        self.n_win = int(self.win_vec0.max()) + 1
        self.n_det = int(det0.max()) + 1

        # view number = order of appearance within each (window, detector) group
        view = np.zeros(self.n_frames, dtype=int)
        counter: dict[tuple[int, int], int] = {}
        for f in range(self.n_frames):
            k = (int(self.win_vec0[f]), int(det0[f]))
            view[f] = counter.get(k, 0)
            counter[k] = view[f] + 1
        sizes = set(counter.values())
        if len(sizes) != 1 or len(counter) != self.n_win * self.n_det:
            raise NotProjectionData(f"{self.path.name}: irregular window/detector/view frame layout")
        self.n_view = sizes.pop()
        self.index = np.full((self.n_win, self.n_det, self.n_view), -1, dtype=int)
        self.index[self.win_vec0, det0, view] = np.arange(self.n_frames)
        if (self.index < 0).any():
            raise NotProjectionData(f"{self.path.name}: incomplete frame index")
        self.det_vec0 = det0
        self.view_vec0 = view

        # acquisition angle of every (detector, view)
        self.angles = np.tile(np.arange(self.n_view, dtype=float), (self.n_det, 1))
        try:
            rot = self.header.RotationInformationSequence[0]
            step = float(rot.AngularStep)
            sign = 1.0 if str(rot.get("RotationDirection", "CC")).upper() == "CC" else -1.0
            per_rot = int(rot.get("NumberOfFramesInRotation", self.n_view)) or self.n_view
            starts = [float(d.StartAngle) for d in self.header.DetectorInformationSequence]
            if len(starts) >= self.n_det:
                v = np.arange(self.n_view, dtype=float)
                self.angles = np.array([starts[d] + sign * step * (v % per_rot) for d in range(self.n_det)])
        except Exception:
            pass

    def _parse_windows(self) -> list[EnergyWindow]:
        out: list[EnergyWindow] = []
        labels = []
        if SIEMENS_WINDOW_LABELS in self.header:
            labels = [str(x) for x in self.header[SIEMENS_WINDOW_LABELS].value]
        seq = self.header.get("EnergyWindowInformationSequence", [])
        for i in range(self.n_win):
            name, lo, hi = "", 0.0, 0.0
            if i < len(seq):
                e = seq[i]
                name = str(e.get("EnergyWindowName", ""))
                try:
                    r = e.EnergyWindowRangeSequence[0]
                    lo, hi = float(r.EnergyWindowLowerLimit), float(r.EnergyWindowUpperLimit)
                except Exception:
                    pass
            out.append(EnergyWindow(i, name, lo, hi, labels[i] if i < len(labels) else ""))
        return out

    def _frame_duration_ms(self) -> float | None:
        try:
            return float(self.header.RotationInformationSequence[0].ActualFrameDuration)
        except Exception:
            v = self.header.get("ActualFrameDuration")
            return float(v) if v is not None else None

    # ------------------------------------------------------------------ helpers
    @property
    def name(self) -> str:
        desc = str(self.header.get("SeriesDescription", "")).strip()
        return desc or self.path.stem

    def frame_mask(self, windows) -> np.ndarray:
        """Boolean per-frame mask selecting the given 0-based energy windows."""
        return np.isin(self.win_vec0, list(windows))

    @property
    def frame_sums(self) -> np.ndarray:
        if self._frame_sums is None:
            self._frame_sums = self.counts.reshape(self.n_frames, -1).sum(axis=1, dtype=np.int64)
        return self._frame_sums

    def window_totals(self, frame_sums: np.ndarray) -> np.ndarray:
        return np.array([int(frame_sums[self.win_vec0 == w].sum()) for w in range(self.n_win)], dtype=np.int64)

    def auto_vmax(self, window: int) -> float:
        """Stable display maximum: 99.95th percentile of the original counts in a window."""
        if window not in self._vmax:
            sel = self.counts[self.win_vec0 == window]
            self._vmax[window] = float(max(1.0, np.ceil(np.percentile(sel, 99.95))))
        return self._vmax[window]

    # ------------------------------------------------------------------ info for the GUI
    def info_rows(self) -> list[tuple[str, str, str]]:
        """(section, item, value) rows describing the acquisition."""
        h = self.header
        rows: list[tuple[str, str, str]] = []

        def add(sec, item, val):
            rows.append((sec, item, _fmt(val)))

        add("Series", "Series description", h.get("SeriesDescription"))
        add("Series", "Study / series date", f"{h.get('StudyDate', '-')} / {h.get('SeriesDate', '-')}")
        add("Series", "Acquisition time", h.get("AcquisitionTime"))
        add("Series", "Station / model", f"{h.get('StationName', '-')} / {h.get('ManufacturerModelName', '-')}")
        add("Series", "Manufacturer", h.get("Manufacturer"))
        add("Series", "Software", h.get("SoftwareVersions"))
        add("Series", "Image type", list(h.get("ImageType", [])))
        add("Series", "Patient position", h.get("PatientPosition"))

        add("Matrix / geometry", "Matrix (rows x cols)", f"{self.rows} x {self.cols}")
        add("Matrix / geometry", "Pixel spacing (mm)", h.get("PixelSpacing"))
        add("Matrix / geometry", "Frames total", self.n_frames)
        add("Matrix / geometry", "Energy windows x detectors x views", f"{self.n_win} x {self.n_det} x {self.n_view}")
        add("Matrix / geometry", "Pixel type", f"{self.counts.dtype} ({h.get('BitsStored')} bit stored)")
        add("Matrix / geometry", "Corrected image flags", sorted(set(map(str, h.get("CorrectedImage", [])))))
        add("Matrix / geometry", "Zoom factor", getattr(h.get("DetectorInformationSequence", [None])[0], "ZoomFactor", None))

        try:
            rot = h.RotationInformationSequence[0]
            add("Rotation", "Rotation direction", rot.get("RotationDirection"))
            add("Rotation", "Scan arc per detector (deg)", rot.get("ScanArc"))
            add("Rotation", "Angular step (deg)", rot.get("AngularStep"))
            add("Rotation", "Views per detector", rot.get("NumberOfFramesInRotation"))
            dur = rot.get("ActualFrameDuration")
            add("Rotation", "Frame duration (ms)", dur)
            if dur is not None:
                add("Rotation", "Time per view (s)", float(dur) / 1000.0)
                add("Rotation", "Time per detector rotation (s)", float(dur) / 1000.0 * self.n_view)
            add("Rotation", "Table height / traverse (mm)", f"{rot.get('TableHeight', '-')} / {rot.get('TableTraverse', '-')}")
        except Exception:
            pass
        try:
            for i, d in enumerate(h.DetectorInformationSequence):
                rp = np.asarray(d.get("RadialPosition", []), dtype=float)
                add("Detectors", f"Detector {i + 1} start angle (deg)", d.get("StartAngle"))
                add("Detectors", f"Detector {i + 1} collimator", f"{d.get('CollimatorType', '-')}  ({d.get('CollimatorGridName', '-')})")
                if rp.size:
                    add("Detectors", f"Detector {i + 1} radius of rotation (mm)", f"{rp.min():.1f} - {rp.max():.1f}")
                add("Detectors", f"Detector {i + 1} FOV (mm)", d.get("FieldOfViewDimensions"))
        except Exception:
            pass

        for w in self.windows:
            val = f"{w.name}  |  {w.lower:.1f} - {w.upper:.1f} keV"
            if w.label:
                val += f"  |  Siemens label: {w.label}"
            add("Energy windows", f"Window {w.index + 1}", val)

        try:
            rp = h.RadiopharmaceuticalInformationSequence[0]
            code = rp.get("RadionuclideCodeSequence")
            add("Radionuclide", "Nuclide", code[0].get("CodeMeaning") if code else None)
            add("Radionuclide", "Radionuclide total dose (Bq)", rp.get("RadionuclideTotalDose"))
            add("Radionuclide", "Half-life (s)", rp.get("RadionuclideHalfLife"))
            add("Radionuclide", "Radiopharmaceutical start time", rp.get("RadiopharmaceuticalStartTime"))
        except Exception:
            pass

        for tag, label in (((0x0033, 0x1030), "Quant protocol"), ((0x0033, 0x1031), "Private (0033,1031)"),
                           ((0x0033, 0x1032), "Phantom / source type")):
            if tag in h:
                add("Siemens private", label, h[tag].value)
        add("Calibration", "Date(s) of last calibration", h.get("DateOfLastCalibration"))
        for w in self.warnings:
            add("Warnings", "Note", w)
        return rows

    def header_text(self) -> str:
        return str(self.header)


# ---------------------------------------------------------------------- writing
def derive_uid(*parts) -> str:
    return generate_uid(entropy_srcs=[str(p) for p in parts])


def build_output_dataset(
    ps: ProjectionSet,
    counts: np.ndarray,
    *,
    retain: float,
    realization: int,
    seed: int,
    windows_thinned,
    scale_duration: bool,
) -> pydicom.Dataset:
    """Copy of the source header carrying the thinned counts (uncompressed, new UIDs)."""
    ds = copy.deepcopy(ps.header)
    pct = f"{retain * 100:g}%"
    salt = (ps.key, f"{retain:.6f}", realization, seed)

    ds.SOPInstanceUID = derive_uid(ds.SOPInstanceUID, "sop", *salt)
    ds.SeriesInstanceUID = derive_uid(ds.SeriesInstanceUID, "series", *salt[1:])
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SeriesDescription = f"{ps.header.get('SeriesDescription', '')} [thin {pct} r{realization + 1:02d}]"[:64]

    note = [f"Poisson-thinned (binomial) from {ps.path.name}: retain={retain:.6g}, realization={realization + 1}, seed={seed}",
            "windows thinned: " + ",".join(str(w + 1) for w in sorted(windows_thinned))]
    if scale_duration and ps.frame_duration_ms is not None:
        new_ms = int(round(ps.frame_duration_ms * retain))
        ds.RotationInformationSequence[0].ActualFrameDuration = new_ms
        note.append(f"ActualFrameDuration scaled {ps.frame_duration_ms:.0f} -> {new_ms} ms")
    else:
        note.append("ActualFrameDuration NOT scaled")
    ds.ImageComments = "; ".join(note)[:10000]

    counts = np.ascontiguousarray(counts.astype("<u2"))
    mx = int(counts.max()) if counts.size else 0
    ds.SmallestImagePixelValue = int(counts.min()) if counts.size else 0
    ds.LargestImagePixelValue = mx
    ds.WindowCenter = max(mx, 1) / 2.0
    ds.WindowWidth = float(max(mx, 1))
    ds.add_new(0x7FE00010, "OW", counts.tobytes())
    return ds


def write_dataset(ds: pydicom.Dataset, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


# ---------------------------------------------------------------------- reconstructed volumes
_PROJECTION_ONLY = ("EnergyWindowVector", "DetectorVector", "RotationVector", "AngularViewVector", "PhaseVector",
                    "TimeSlotVector", "TimeSliceVector", "RRIntervalVector", "NumberOfPhases", "PhaseInformationSequence",
                    "CountsAccumulated", "LargestImagePixelValue", "SmallestImagePixelValue", "RealWorldValueMappingSequence")


def rotation_axis_xy(ps: ProjectionSet) -> tuple[float, float]:
    """Patient x/y of the rotation axis when no CT is available: x = 0 and y = -(table height).

    This matches the CT centre on the Symbia Intevo data this was written for (-117.1 against -117.0 mm), but it is an
    approximation; with a CT loaded use the centre of the CT matrix instead (what the attenuation map uses).
    """
    try:
        return 0.0, -float(ps.header.RotationInformationSequence[0].TableHeight)
    except Exception:
        return 0.0, 0.0


def is_recon_header(ds: pydicom.Dataset) -> bool:
    """A multi-frame NM reconstructed volume (e.g. the scanner's own reconstruction)."""
    image_type = [str(x).upper() for x in ds.get("ImageType", [])]
    try:
        return (ds.get("Modality") == "NM" and any("RECON" in x for x in image_type)
                and int(ds.get("NumberOfFrames", 1)) > 1 and "DetectorInformationSequence" in ds)
    except (TypeError, ValueError):
        return False


@dataclass
class ReconAlignment:
    """Where the scanner's own reconstruction sits in the patient frame, used to place exported volumes the same way.

    The scanner writes its SPECT/CT alignment (a small tilt and offset) into the position and orientation of its
    reconstruction; the projection files do not carry it.  Voxel-for-voxel that reconstruction matches the grid used
    here (both are centred on the rotation axis, slice = detector row), so a volume of ours is given the position the
    scanner's volume has at the same voxel indices.
    """
    origin: np.ndarray        # patient position of voxel (frame 0, row 0, column 0), mm
    col_dir: np.ndarray       # unit vector of increasing column index
    row_dir: np.ndarray       # unit vector of increasing row index
    spacing: tuple[float, float, float]   # (frame, row, column) mm
    shape: tuple[int, int, int]           # (frames, rows, columns)
    frame_of_reference: str = ""
    description: str = ""
    path: Path | None = None

    @classmethod
    def from_header(cls, ds: pydicom.Dataset, path: str | Path | None = None) -> "ReconAlignment":
        if not is_recon_header(ds):
            raise ValueError("not a multi-frame NM reconstruction")
        det = ds.DetectorInformationSequence[0]
        try:
            iop = np.asarray([float(v) for v in det.ImageOrientationPatient])
            origin = np.asarray([float(v) for v in det.ImagePositionPatient])
            row_mm, col_mm = float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])
            frame_mm = float(ds.get("SpacingBetweenSlices", None) or ds.SliceThickness)
        except Exception as exc:
            raise ValueError(f"the reconstruction header has no usable position ({exc})") from None
        col_dir, row_dir = iop[:3] / np.linalg.norm(iop[:3]), iop[3:] / np.linalg.norm(iop[3:])
        if float(np.cross(col_dir, row_dir)[2]) < 0.9 or frame_mm <= 0:
            raise ValueError("the reconstruction is not stored as axial frames running towards +z")
        return cls(origin, col_dir, row_dir, (frame_mm, row_mm, col_mm),
                   (int(ds.NumberOfFrames), int(ds.Rows), int(ds.Columns)), str(ds.get("FrameOfReferenceUID", "")),
                   str(ds.get("SeriesDescription", "")).strip(), Path(path) if path is not None else None)

    @classmethod
    def from_file(cls, path: str | Path) -> "ReconAlignment":
        return cls.from_header(pydicom.dcmread(path, stop_before_pixels=True), path)

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.col_dir, self.row_dir)

    @property
    def tilt_deg(self) -> float:
        """Angle between the slice stack and the patient z axis."""
        return float(np.degrees(np.arccos(min(abs(float(self.normal[2])), 1.0))))

    def place(self, ny: int, nx: int, voxel_mm: float, z_first: float) -> tuple[list[float], list[float]]:
        """(ImagePositionPatient, ImageOrientationPatient) for a volume of ours whose frames ascend from z_first.

        z_first is the z of its first frame on the rotation axis; rows/columns are centred on that axis, as the
        scanner's are (its tilt pivots about the axis: on the test data the scanner's slice centres then fall within
        0.5 mm of the detector rows).  Frames step by voxel_mm along this reconstruction's slice direction.
        """
        ic, jc = (self.shape[1] - 1) / 2.0, (self.shape[2] - 1) / 2.0     # the rotation axis, in its row/column indices
        axis0 = self.origin + ic * self.spacing[1] * self.row_dir + jc * self.spacing[2] * self.col_dir
        k0 = (z_first - float(axis0[2])) / (self.spacing[0] * float(self.normal[2]))   # frames match on the axis
        i0 = ic - (ny - 1) / 2.0 * voxel_mm / self.spacing[1]
        j0 = jc - (nx - 1) / 2.0 * voxel_mm / self.spacing[2]
        pos = (self.origin + k0 * self.spacing[0] * self.normal + i0 * self.spacing[1] * self.row_dir
               + j0 * self.spacing[2] * self.col_dir)
        return [float(v) for v in pos], [float(v) for v in self.col_dir] + [float(v) for v in self.row_dir]

    def label(self) -> str:
        return (self.description or (self.path.name if self.path else "reconstruction")) + f" ({self.tilt_deg:.2f} deg tilt)"


def find_recon_alignments(folder: str | Path, frame_of_reference: str = "", limit: int = 2000) -> list[ReconAlignment]:
    """Scanner reconstructions in `folder` (header-only scan) that share the given frame of reference."""
    out: list[ReconAlignment] = []
    try:
        files = sorted(q for q in Path(folder).iterdir() if q.is_file())[:limit]
    except OSError:
        return out
    for f in files:
        try:
            if f.stat().st_size > 2_000_000_000:
                continue
            h = pydicom.dcmread(f, stop_before_pixels=True)
            a = ReconAlignment.from_header(h, f)
        except Exception:
            continue
        if "DERIVED" in [str(x).upper() for x in h.get("ImageType", [])] and "RescaleSlope" in h and "ImageComments" in h                 and "Stored value x" in str(h.ImageComments):
            continue                                   # one of our own exports, not the scanner's
        if frame_of_reference and a.frame_of_reference != frame_of_reference:
            continue
        out.append(a)
    return out


def recon_slope(volumes) -> float:
    """One pixel scale for a group of volumes, so their stored values stay comparable even if a viewer ignores it."""
    mx = max((float(np.max(v)) for v in volumes if np.size(v)), default=0.0)
    return mx / 65535.0 if mx > 0 else 1.0


def build_recon_dataset(
    ps: ProjectionSet,
    vol: np.ndarray,
    *,
    rows: tuple[int, int],
    center_xy: tuple[float, float],
    description: str,
    comment: str = "",
    slope: float | None = None,
    units: str = "counts per view per voxel",
    z_shift: float = 0.0,
    series_number: int | None = None,
    corrected: tuple[str, ...] = (),
    kernel: tuple[str, ...] = (),
    window: int = 0,
    align: ReconAlignment | None = None,
    uid_salt=(),
) -> pydicom.Dataset:
    """A reconstructed volume as a multi-frame NM 'RECON TOMO' object in the frame of reference of the projections.

    vol          (nz, ny, nx) on the reconstruction grid of `ps`: slice i is detector row rows[0] + i (rows run towards
                 -z), y and x ascend with patient y and x, voxel = projection pixel, centred on the rotation axis.
    center_xy    patient x/y of the rotation axis (centre of the CT matrix, see rotation_axis_xy).
    slope        stored value * slope = `vol`; default uses the full 16-bit range of this volume.
    window       0-based energy window that was reconstructed (its description is kept in the header).
    align        position the volume as the scanner's own reconstruction is (ReconAlignment) instead of on
                 `center_xy` without tilt.

    Frames are written in ascending z with a positive slice spacing and axial orientation, as the vendor
    reconstruction does, so viewers place both the same way.  The scale is given three ways (RescaleSlope, a
    real-world value mapping and the image comment) because NM readers differ in which one they honour.
    """
    vol = np.asarray(vol, dtype=np.float64)
    nz, ny, nx = vol.shape
    r0, r1 = int(rows[0]), int(rows[1])
    if r1 - r0 != nz:
        raise ValueError(f"volume has {nz} slices but rows {r0}-{r1} span {r1 - r0}")
    if float(vol.min(initial=0.0)) < 0:
        raise ValueError("negative voxel values cannot be stored as an unsigned NM image")
    h = ps.header
    dx = float(h.PixelSpacing[0])
    z_row0 = float(h.DetectorInformationSequence[0].ImagePositionPatient[2]) + z_shift
    slope = float(slope) if slope else recon_slope([vol])
    stored = np.clip(np.rint(vol[::-1] / slope), 0, 65535).astype("<u2")       # ascending z

    ds = copy.deepcopy(h)
    ds.remove_private_tags()
    for kw in _PROJECTION_ONLY:
        if kw in ds:
            delattr(ds, kw)
    salt = (description, r0, r1, *uid_salt)
    ds.SOPInstanceUID = derive_uid(h.SOPInstanceUID, "recon-sop", *salt)
    ds.SeriesInstanceUID = derive_uid(h.SeriesInstanceUID, "recon-series", *salt)
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.ImageType = ["DERIVED", "PRIMARY", "RECON TOMO", "EMISSION"]
    ds.SeriesDescription = description[:64]
    if series_number is not None:
        ds.SeriesNumber = int(series_number)
    ds.InstanceNumber = 1
    note = f"{description}. Stored value x {slope:.9g} = {units}."
    ds.ImageComments = (note + (" " + comment if comment else ""))[:10000]
    if corrected:
        ds.CorrectedImage = list(corrected)
    if kernel:
        ds.ConvolutionKernel = [k[:16] for k in kernel]

    ds.NumberOfFrames = nz
    ds.FrameIncrementPointer = pydicom.tag.Tag(0x0054, 0x0080)
    ds.SliceVector = list(range(1, nz + 1))
    ds.NumberOfSlices = nz
    ds.Rows, ds.Columns = ny, nx
    ds.PixelSpacing = [dx, dx]
    ds.SliceThickness = dx
    ds.SpacingBetweenSlices = dx
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0

    seq = h.get("EnergyWindowInformationSequence", [])
    if 0 <= window < len(seq):
        ds.EnergyWindowInformationSequence = [copy.deepcopy(seq[window])]
    ds.NumberOfEnergyWindows = 1
    det = copy.deepcopy(h.DetectorInformationSequence[0])
    if align is not None:
        det.ImagePositionPatient, det.ImageOrientationPatient = align.place(ny, nx, dx, z_row0 - dx * (r1 - 1))
    else:
        det.ImagePositionPatient = [center_xy[0] - (nx - 1) / 2.0 * dx, center_xy[1] - (ny - 1) / 2.0 * dx,
                                    z_row0 - dx * (r1 - 1)]
        det.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.DetectorInformationSequence = [det]
    ds.NumberOfDetectors = 1
    if "RotationInformationSequence" in h:
        ds.RotationInformationSequence = [copy.deepcopy(h.RotationInformationSequence[0])]
        ds.NumberOfRotations = 1

    ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = 0, slope, "US"
    rw = pydicom.Dataset()
    rw.add_new(0x00409216, "US", 0)          # first / last stored value mapped (explicit VR: 'US or SS' otherwise)
    rw.add_new(0x00409211, "US", 65535)
    rw.RealWorldValueIntercept, rw.RealWorldValueSlope = 0.0, slope
    rw.LUTExplanation, rw.LUTLabel = units[:64], "RECON"
    code = pydicom.Dataset()
    code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = "{counts}", "UCUM", "counts"
    rw.MeasurementUnitsCodeSequence = [code]
    ds.RealWorldValueMappingSequence = [rw]

    mx = int(stored.max()) if stored.size else 0
    ds.add_new(0x00280106, "US", int(stored.min()) if stored.size else 0)
    ds.add_new(0x00280107, "US", mx)
    ds.WindowCenter, ds.WindowWidth = max(mx, 1) / 2.0, float(max(mx, 1))
    ds.add_new(0x7FE00010, "OW", np.ascontiguousarray(stored).tobytes())
    return ds


def read_recon_volume(path: str | Path) -> dict:
    """Read back a volume written by build_recon_dataset (or a vendor RECON TOMO file with axial frames).

    Returns {"vol": (frames, rows, cols) scaled values in file order, "origin": patient position of the first voxel,
    "row_dir", "col_dir", "normal": unit vectors, "spacing": (slice, row, col) mm, "header"}.  Frame k lies at
    origin + k * spacing[0] * normal.
    """
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    arr = np.asarray(_dicom_pixel_array(Path(path)), dtype=np.float32)
    arr = arr * float(ds.get("RescaleSlope", 1.0) or 1.0) + float(ds.get("RescaleIntercept", 0.0) or 0.0)
    det = ds.DetectorInformationSequence[0]
    iop = np.asarray([float(v) for v in det.ImageOrientationPatient])
    col_dir, row_dir = iop[:3], iop[3:]            # direction of increasing column index, then of increasing row index
    dz = float(ds.get("SpacingBetweenSlices", ds.get("SliceThickness", 1.0)))
    return {"vol": arr, "origin": np.asarray([float(v) for v in det.ImagePositionPatient]), "col_dir": col_dir,
            "row_dir": row_dir, "normal": np.cross(col_dir, row_dir),
            "spacing": (dz, float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])), "header": ds}


def scan_for_projections(paths) -> tuple[list[Path], list[str]]:
    """Expand files/folders to the list of projection files (header-only scan)."""
    found: list[Path] = []
    skipped: list[str] = []
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.is_file()))
        else:
            files.append(p)
    single = len(files) == 1
    for f in files:
        try:
            h = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            if single:
                skipped.append(f"{f.name}: not a readable DICOM file")
            continue
        if is_projection_header(h):
            found.append(f)
        elif single or len(files) <= 12:
            skipped.append(f"{f.name}: {h.get('Modality', '?')} {list(h.get('ImageType', []))} is not an NM projection set")
    return found, skipped
