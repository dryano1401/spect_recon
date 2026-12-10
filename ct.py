"""CT loading and CT -> attenuation (mu) map on the SPECT reconstruction grid."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage as ndi


@dataclass
class CtToMu:
    """Bilinear HU -> linear attenuation coefficient at the SPECT photopeak.

    Defaults are for Lu-177 208 keV and are NIST-XCOM-based approximations (water 0.1353 /cm, cortical bone
    1.85 g/cc).  They are editable; replace them with your scanner/site CT-to-mu calibration if you have one.
    """
    mu_water: float = 0.01353   # mm^-1
    mu_bone: float = 0.0246     # mm^-1 at hu_bone
    hu_bone: float = 1700.0     # HU of the 'bone' end point (high-kVp CT)

    def __call__(self, hu: np.ndarray) -> np.ndarray:
        hu = hu.astype(np.float32, copy=False)
        neg = self.mu_water * (1.0 + hu / 1000.0)
        pos = self.mu_water + hu * (self.mu_bone - self.mu_water) / self.hu_bone
        return np.maximum(np.where(hu <= 0, neg, pos), 0.0).astype(np.float32)


@dataclass
class CtVolume:
    hu: np.ndarray            # (nz, ny, nx), z ascending
    x0: float                 # patient x of column 0 (mm)
    y0: float                 # patient y of row 0
    z0: float                 # patient z of slice 0
    dx: float
    dy: float
    dz: float                 # > 0
    frame_of_reference: str
    description: str
    kvp: float | None = None

    @property
    def center_xy(self) -> tuple[float, float]:
        return (self.x0 + (self.hu.shape[2] - 1) * self.dx / 2.0, self.y0 + (self.hu.shape[1] - 1) * self.dy / 2.0)

    @property
    def z_range(self) -> tuple[float, float]:
        return (self.z0 - self.dz / 2.0, self.z0 + (self.hu.shape[0] - 0.5) * self.dz)


def find_ct_series(paths) -> dict[str, list[Path]]:
    """Group CT files under the given files/folders by SeriesInstanceUID (header-only scan)."""
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p])
    groups: dict[str, list[Path]] = {}
    for f in files:
        try:
            h = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["Modality", "SeriesInstanceUID"])
        except Exception:
            continue
        if h.get("Modality") == "CT":
            groups.setdefault(str(h.SeriesInstanceUID), []).append(f)
    return groups


def load_ct(files: list[Path]) -> CtVolume:
    """Load an axial CT series (axial IOP assumed) into a z-ascending HU volume."""
    slices = []
    for f in files:
        ds = pydicom.dcmread(f)
        iop = [float(v) for v in ds.ImageOrientationPatient]
        if not np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-3):
            raise ValueError(f"{Path(f).name}: only axial CT with standard orientation is supported")
        hu = ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        slices.append((float(ds.ImagePositionPatient[2]), hu, ds))
    slices.sort(key=lambda t: t[0])
    zs = np.array([s[0] for s in slices])
    if len(zs) < 2:
        raise ValueError("CT series needs at least 2 slices")
    dzs = np.diff(zs)
    if not np.allclose(dzs, dzs[0], atol=0.05):
        raise ValueError("CT slices are not evenly spaced")
    first = slices[0][2]
    return CtVolume(
        hu=np.stack([s[1] for s in slices]), x0=float(first.ImagePositionPatient[0]), y0=float(first.ImagePositionPatient[1]),
        z0=float(zs[0]), dx=float(first.PixelSpacing[1]), dy=float(first.PixelSpacing[0]), dz=float(dzs[0]),
        frame_of_reference=str(first.FrameOfReferenceUID), description=str(first.get("SeriesDescription", "")),
        kvp=float(first.KVP) if "KVP" in first else None)


def mu_on_spect_grid(
    ct: CtVolume,
    nz: int, ny: int, nx: int,
    voxel_mm: float,
    z_row0: float,
    center_xy: tuple[float, float] | None = None,
    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    conv: CtToMu | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample the CT onto the SPECT grid of one bed.

    Grid: x(ix) = xc + (ix-(nx-1)/2)*voxel, y likewise, z(row r) = z_row0 - voxel*r (detector rows run to -z).
    `center_xy` is the rotation axis in patient x/y (default: centre of the CT matrix, which is where hybrid scanners
    place it).  Returns (mu in mm^-1, row_covered) where rows outside the CT z-range get mu = 0.
    """
    conv = conv or CtToMu()
    xc, yc = center_xy if center_xy is not None else ct.center_xy
    xc, yc = xc + shift_mm[0], yc + shift_mm[1]
    mu = conv(ct.hu)
    # average to the (coarser) SPECT voxel size before sampling to avoid aliasing
    fx, fy = voxel_mm / ct.dx, voxel_mm / ct.dy
    if fx > 1.2 or fy > 1.2:
        mu = ndi.uniform_filter(mu, size=(max(1.0, voxel_mm / ct.dz), fy, fx), mode="nearest")
    x = xc + (np.arange(nx) - (nx - 1) / 2.0) * voxel_mm
    y = yc + (np.arange(ny) - (ny - 1) / 2.0) * voxel_mm
    z = z_row0 + shift_mm[2] - voxel_mm * np.arange(nz)
    iz = (z - ct.z0) / ct.dz
    iy = (y - ct.y0) / ct.dy
    ix = (x - ct.x0) / ct.dx
    coords = np.stack(np.meshgrid(iz, iy, ix, indexing="ij"))
    out = ndi.map_coordinates(mu, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
    zlo, zhi = ct.z_range
    covered = (z >= zlo) & (z <= zhi)
    out[~covered] = 0.0
    return out, covered
