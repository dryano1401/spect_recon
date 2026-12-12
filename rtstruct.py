"""RT structure sets (organ contours drawn on the CT) on the SPECT reconstruction grid, and organ statistics.

Only the ROI names, types and contours are read from a structure set; nothing that identifies the patient is kept.

Contours are closed polygons in axial planes, in patient coordinates (mm) of the CT's frame of reference.  They are
turned into a mask on any grid of voxel centres x (columns), y (rows), z (slices):

  in the plane   even-odd fill of all polygons of the ROI in that plane (a contour inside another is a hole), sampled
                 `sub` times finer than the grid and averaged, which gives the covered share of each pixel;
  along z        each contour plane stands for a slab as thick as the spacing of the ROI's planes; a grid slice gets
                 the share of its thickness that the slab covers.

A voxel belongs to the organ when at least half of it is covered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage as ndi

CLOSED = ("CLOSED_PLANAR", "CLOSEDPLANAR_XOR")
NOT_ORGANS = ("EXTERNAL", "SUPPORT", "FIXATION", "MARKER", "ISOCENTER", "REGISTRATION", "BOLUS", "CONTRAST_AGENT")


@dataclass
class Roi:
    number: int
    name: str
    kind: str = ""                                   # RT ROI interpreted type: ORGAN, EXTERNAL, ... ("" if not given)
    planes: dict = field(default_factory=dict)       # z (mm) -> list of polygons, each (n, 2) of patient x, y
    skipped: int = 0                                 # contours left out: not closed, not axial, fewer than 3 points

    @property
    def n_contours(self) -> int:
        return sum(len(p) for p in self.planes.values())

    @property
    def z_range(self) -> tuple[float, float]:
        zs = list(self.planes)
        return (min(zs), max(zs)) if zs else (float("nan"), float("nan"))

    def spacing(self, default: float) -> float:
        """Distance between the contour planes (the slice spacing of the image they were drawn on)."""
        zs = sorted(self.planes)
        return float(np.median(np.diff(zs))) if len(zs) > 1 else float(default)

    @property
    def is_organ(self) -> bool:
        return bool(self.planes) and self.kind.upper() not in NOT_ORGANS


@dataclass
class StructureSet:
    path: Path
    label: str
    frame_of_reference: str
    series_uid: str                                  # the CT series the contours were drawn on ("" if not given)
    rois: list[Roi]

    def names(self, organs_only: bool = True) -> list[str]:
        return [r.name for r in self.rois if r.planes and (r.is_organ or not organs_only)]

    def roi(self, name: str) -> Roi:
        return next(r for r in self.rois if r.name == name)

    def digest(self, names=None) -> str:
        """Identifies the contours in use (for cache names): changes when the set or the choice of ROIs changes."""
        import hashlib
        h = hashlib.sha1()
        for r in self.rois:
            if names is None or r.name in names:
                h.update(r.name.encode())
                for z in sorted(r.planes):
                    h.update(np.float64(z).tobytes())
                    for p in r.planes[z]:
                        h.update(np.ascontiguousarray(p, np.float64).tobytes())
        return h.hexdigest()[:10]


# ---------------------------------------------------------------------- reading
def find_structure_sets(paths) -> list[Path]:
    """RT structure set files under the given files/folders (header-only scan)."""
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p])
    out = []
    for f in files:
        try:
            h = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["Modality"])
        except Exception:  # noqa: BLE001
            continue
        if h.get("Modality") == "RTSTRUCT":
            out.append(f)
    return out


def load_structure_set(path) -> StructureSet:
    ds = pydicom.dcmread(path)
    if ds.get("Modality") != "RTSTRUCT":
        raise ValueError(f"{Path(path).name} is not an RT structure set")
    names, used = {}, set()
    for r in ds.get("StructureSetROISequence", []):
        name = str(r.get("ROIName", "") or "").strip() or f"ROI {int(r.ROINumber)}"
        base, k = name, 1
        while name in used:                          # two ROIs with one name
            k += 1
            name = f"{base} ({k})"
        used.add(name)
        names[int(r.ROINumber)] = name
    kinds = {int(o.ReferencedROINumber): str(o.get("RTROIInterpretedType", "") or "")
             for o in ds.get("RTROIObservationsSequence", [])}
    frame = series = ""
    for fr in ds.get("ReferencedFrameOfReferenceSequence", []):
        frame = frame or str(fr.get("FrameOfReferenceUID", "") or "")
        for st in fr.get("RTReferencedStudySequence", []):
            for se in st.get("RTReferencedSeriesSequence", []):
                series = series or str(se.get("SeriesInstanceUID", "") or "")
    if not frame:
        for r in ds.get("StructureSetROISequence", []):
            frame = frame or str(r.get("ReferencedFrameOfReferenceUID", "") or "")
    rois = {n: Roi(n, name, kinds.get(n, "")) for n, name in names.items()}
    for rc in ds.get("ROIContourSequence", []):
        n = int(rc.ReferencedROINumber)
        roi = rois.setdefault(n, Roi(n, f"ROI {n}", kinds.get(n, "")))
        for c in rc.get("ContourSequence", []):
            pts = np.array(c.get("ContourData", []), dtype=np.float64).reshape(-1, 3)
            if str(c.get("ContourGeometricType", "")).upper() not in CLOSED or len(pts) < 3 or np.ptp(pts[:, 2]) > 0.05:
                roi.skipped += 1
                continue
            roi.planes.setdefault(round(float(pts[:, 2].mean()), 2), []).append(pts[:, :2].copy())
    return StructureSet(Path(path), str(ds.get("StructureSetLabel", "") or "").strip(), frame, series,
                        [rois[n] for n in sorted(rois)])


# ---------------------------------------------------------------------- contours -> grid
def plane_fill(polys, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Even-odd fill: True where the point (xs[j], ys[i]) lies inside an odd number of the polygons.

    xs and ys are evenly spaced and ascending.  A point exactly on an edge counts as inside on the low side.
    """
    nx, ny = xs.size, ys.size
    x0, dx = float(xs[0]), float(xs[1] - xs[0])
    y0, dy = float(ys[0]), float(ys[1] - ys[0])
    tog = np.zeros((ny, nx + 1), np.int32)
    for p in polys:
        x1, y1 = p[:, 0], p[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        # the rows i with min(y1, y2) <= ys[i] < max(y1, y2) cross this edge once
        i0 = np.clip(np.ceil((np.minimum(y1, y2) - y0) / dy), 0, ny).astype(np.int64)
        i1 = np.clip(np.ceil((np.maximum(y1, y2) - y0) / dy), 0, ny).astype(np.int64)
        n = i1 - i0
        if not n.any():
            continue
        e = np.repeat(np.arange(n.size), n)                                  # edge of every crossing
        rows = i0[e] + np.arange(e.size) - np.repeat(np.cumsum(n) - n, n)   # its row
        xc = x1[e] + (y0 + rows * dy - y1[e]) * (x2[e] - x1[e]) / (y2[e] - y1[e])
        j = np.clip(np.ceil((xc - x0) / dx), 0, nx).astype(np.int64)        # first column at or right of the crossing
        np.add.at(tog, (rows, j), 1)
    return (np.cumsum(tog[:, :nx], axis=1) & 1).astype(bool)


def fraction_on_grid(roi: Roi, x: np.ndarray, y: np.ndarray, z: np.ndarray, sub: int = 4,
                     slab_mm: float | None = None) -> np.ndarray:
    """Share of each voxel that lies inside the ROI: float32 (len(z), len(y), len(x)), 0 to 1.

    x, y   voxel centres along the columns and rows (mm, evenly spaced, ascending)
    z      slice centres (mm, evenly spaced, either direction)
    slab_mm   thickness a single contour plane stands for when the ROI has only one (default: the slice spacing of z)
    """
    x, y, z = (np.asarray(a, np.float64) for a in (x, y, z))
    nx, ny, nz = x.size, y.size, z.size
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    dz = abs(float(z[1] - z[0])) if nz > 1 else float(slab_mm or dx)
    xs = x[0] + dx * ((np.arange(nx * sub) + 0.5) / sub - 0.5)
    ys = y[0] + dy * ((np.arange(ny * sub) + 0.5) / sub - 0.5)
    t = roi.spacing(slab_mm or dz)
    out = np.zeros((nz, ny, nx), np.float32)
    for zp, polys in roi.planes.items():
        w = np.clip(np.minimum(zp + t / 2, z + dz / 2) - np.maximum(zp - t / 2, z - dz / 2), 0.0, None) / dz
        ks = np.flatnonzero(w > 1e-6)
        if not ks.size:
            continue
        a = plane_fill(polys, xs, ys).reshape(ny, sub, nx, sub).mean(axis=(1, 3), dtype=np.float32)
        if not a.any():
            continue
        for k in ks:
            out[k] += np.float32(w[k]) * a
    return np.clip(out, 0.0, 1.0, out=out)


def masks_on_grid(ss: StructureSet, x, y, z, names=None, sub: int = 4, slab_mm: float | None = None,
                  level: float = 0.5) -> dict[str, np.ndarray]:
    """{ROI name: mask (len(z), len(y), len(x))} of the chosen ROIs (default: the organs) that reach the grid.

    A voxel is in the mask when at least `level` of it lies inside the contours.  ROIs with no voxel on the grid are
    left out.
    """
    want = ss.names() if names is None else list(names)
    out = {}
    for r in ss.rois:
        if r.name not in want or not r.planes:
            continue
        m = fraction_on_grid(r, x, y, z, sub, slab_mm) >= level
        if m.any():
            out[r.name] = m
    return out


def bed_axes(center_xy, voxel_mm: float, n_cols: int, z_row0: float, rows: tuple[int, int],
             shift_mm=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel centres (x, y, z) of a reconstruction, in the CT's patient coordinates: the grid ct.mu_on_spect_grid
    samples the attenuation map on.  `rows` may run past the detector (a whole-body volume in the row numbering of its
    head-most bed)."""
    c = (np.arange(n_cols) - (n_cols - 1) / 2.0) * voxel_mm
    return (center_xy[0] + shift_mm[0] + c, center_xy[1] + shift_mm[1] + c,
            z_row0 + shift_mm[2] - voxel_mm * np.arange(rows[0], rows[1]))


# ---------------------------------------------------------------------- organ statistics
def core(mask: np.ndarray, voxels: int = 1, min_voxels: int = 20) -> np.ndarray | None:
    """The organ without its outer `voxels` layer(s), where the image changes because of the organ's edge and not
    because of noise; None when fewer than `min_voxels` voxels would be left."""
    m = ndi.binary_erosion(mask, iterations=voxels) if voxels > 0 else mask
    return m if int(m.sum()) >= min_voxels else None


def organ_stats(vol: np.ndarray, masks: dict[str, np.ndarray], voxel_ml: float, ref: np.ndarray | None = None,
                cores: dict | None = None) -> list[dict]:
    """One row per organ: size, mean, SD and coefficient of variation of its voxels, total and maximum.

    cov_pct        SD / mean of the voxels of the organ: noise, uptake differences inside the organ and its edge
    core_cov_pct   the same without the outer voxel layer (`core`), where the edge no longer contributes
    With `ref` (a reconstruction on the same grid): the difference of the mean from it, and the RMS voxel difference
    from it in percent of its mean, which leaves out everything the two images have in common.
    """
    rows = []
    for name, m in masks.items():
        if m.shape != vol.shape or not m.any():
            continue
        v = vol[m].astype(np.float64)
        mean, sd = float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan")
        row = {"organ": name, "voxels": int(v.size), "volume_ml": float(v.size * voxel_ml), "mean": mean, "sd": sd,
               "cov_pct": 100.0 * sd / mean if mean > 0 else float("nan"), "total": float(v.sum()), "max": float(v.max()),
               "core_voxels": 0, "core_mean": float("nan"), "core_cov_pct": float("nan")}
        c = cores.get(name) if cores is not None else core(m)
        if c is not None:
            cv = vol[c].astype(np.float64)
            cm = float(cv.mean())
            row.update(core_voxels=int(cv.size), core_mean=cm,
                       core_cov_pct=100.0 * float(cv.std(ddof=1)) / cm if cm > 0 else float("nan"))
        if ref is not None and ref.shape == vol.shape:
            r = ref[m].astype(np.float64)
            rm = float(r.mean())
            row.update(ref_mean=rm, mean_diff_pct=100.0 * (mean / rm - 1.0) if rm > 0 else float("nan"),
                       voxel_diff_rms_pct=100.0 * math.sqrt(float(((v - r) ** 2).mean())) / rm if rm > 0 else float("nan"))
        rows.append(row)
    return rows
