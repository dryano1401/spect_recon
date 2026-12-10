"""OSEM reconstruction for parallel-hole SPECT with attenuation, DEW scatter and collimator-detector response.

Model (per detector view v):  P_v[z, c] = sum_d  G_sigma(dist_vd) * ( A_v[z,d,c] * R_v[z,d,c] )  + S_v
  R_v   volume rotated into the detector frame (z = detector row, d = depth along the viewing direction, c = column)
  A_v   exp(-integral of mu from the voxel to the detector face)
  G     2-D Gaussian whose FWHM grows with distance from the collimator face (collimator + intrinsic response)
  S_v   additive scatter estimate (dual-energy-window)
The volume lives on a grid centred on the rotation axis; voxel size equals the projection pixel size.
Depth-dependent blurring is done as batched small matrix products (G_b @ slab_b @ G_b), which release the GIL.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

import filters as flt
from spect_io import ProjectionSet

FWHM2SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


@dataclass
class PsfParams:
    """Collimator-detector response: FWHM(dist) = sqrt( (d_hole*(L_eff + dist + gap)/L_eff)^2 + intrinsic^2 )."""
    hole_diameter: float = 3.393   # mm  (Siemens private (0061,1056))
    hole_length: float = 40.64     # mm  (Siemens private (0061,1055))
    septal_mu: float = 1.07        # lead mu at 208 keV, mm^-1 (effective length L - 2/mu)
    intrinsic_fwhm: float = 3.8    # mm  (Siemens private (0061,105F))
    gap: float = 0.0               # mm  extra collimator-to-crystal distance

    @classmethod
    def from_header(cls, ps: ProjectionSet) -> "PsfParams":
        p = cls()
        h = ps.header

        def tag(group, elem, lo, hi):
            try:
                v = float(h[(group, elem)].value[0])
                return v if lo <= v <= hi else None
            except Exception:
                return None

        p.hole_length = tag(0x0061, 0x1055, 10, 100) or p.hole_length
        p.hole_diameter = tag(0x0061, 0x1056, 0.5, 10) or p.hole_diameter
        p.intrinsic_fwhm = tag(0x0061, 0x105F, 1, 10) or p.intrinsic_fwhm
        return p

    def fwhm(self, dist_mm: np.ndarray) -> np.ndarray:
        leff = max(self.hole_length - 2.0 / self.septal_mu, 1.0)
        geo = self.hole_diameter * (leff + np.maximum(dist_mm, 0.0) + self.gap) / leff
        return np.sqrt(geo ** 2 + self.intrinsic_fwhm ** 2)


@dataclass
class ReconConfig:
    iterations: int = 12
    subsets: int = 8
    attenuation: bool = True
    scatter: bool = True
    psf: bool = True
    photopeak_window: int = 0        # 0-based energy window index
    scatter_window: int = 1          # lower scatter window for DEW
    # S = k * (width_pp / width_sc) * counts_sc.  k = 0.5 is the triple-energy-window estimate with an empty upper
    # window (the area of the triangle under the lower window's level).  k = 1.0, the default until December 2026,
    # subtracts twice that: on a patient pelvis it was 71 % of the photopeak counts and removed everything round the bladder.
    scatter_k: float = 0.5
    scatter_smooth_fwhm: float = 15.0  # mm, smooths the scatter estimate (an unsmoothed DEW estimate biases low-count recon)
    postfilter_fwhm: float = 4.0     # mm, 3-D Gaussian on the result (used when postfilter is None)
    postfilter: flt.FilterSpec | None = None  # any other post-filter (overrides postfilter_fwhm)
    threads: int = 0                 # 0 = all cores
    rotation_sign: float = 1.0       # +1 follows the DICOM direction; -1 reverses (geometry debugging)
    flip_columns: bool = False       # mirror detector columns (geometry debugging)
    rows: tuple[int, int] | None = None  # reconstruct only detector rows [r0, r1) (axial sub-range)

    def filter_spec(self) -> flt.FilterSpec:
        return self.postfilter if self.postfilter is not None else flt.FilterSpec("gaussian", fwhm_mm=self.postfilter_fwhm)


@dataclass
class ViewTable:
    alpha: np.ndarray      # (n,) angle of the detector column axis u from +x towards +y (rad)
    radius: np.ndarray     # (n,) detector face to rotation axis (mm)
    det: np.ndarray        # (n,) detector index
    view: np.ndarray       # (n,) view index within the detector
    z_row0: float          # patient z of detector row 0 (mm)
    pixel: float           # mm

    def frames(self, ps: ProjectionSet, window: int) -> np.ndarray:
        return ps.index[window, self.det, self.view]


def view_table(ps: ProjectionSet, rotation_sign: float = 1.0) -> ViewTable:
    h = ps.header
    rot = h.RotationInformationSequence[0]
    step = math.radians(float(rot.AngularStep))
    ccw = 1.0 if str(rot.get("RotationDirection", "CC")).upper() == "CC" else -1.0
    di = h.DetectorInformationSequence
    alpha, radius, det, view = [], [], [], []
    for d in range(ps.n_det):
        iop = [float(v) for v in di[d].ImageOrientationPatient]
        a0 = math.atan2(iop[1], iop[0])
        rp = np.asarray(di[d].get("RadialPosition", rot.get("RadialPosition")), dtype=float)
        if rp.size == 1:
            rp = np.full(ps.n_view, float(rp[0]))
        for v in range(ps.n_view):
            alpha.append(a0 - rotation_sign * ccw * step * v)
            radius.append(rp[v])
            det.append(d)
            view.append(v)
    return ViewTable(np.array(alpha), np.array(radius), np.array(det), np.array(view),
                     z_row0=float(di[0].ImagePositionPatient[2]), pixel=float(h.PixelSpacing[0]))


_GAUSS_CACHE: dict[tuple[int, int], np.ndarray] = {}


def gauss_matrix(sigma_q: int, n: int) -> np.ndarray:
    """(n, n) symmetric matrix equal to ndi.gaussian_filter(mode='constant', truncate=3.5) with sigma = sigma_q * 0.1 px."""
    key = (sigma_q, n)
    if key not in _GAUSS_CACHE:
        sigma = max(sigma_q * 0.1, 1e-3)
        radius = int(3.5 * sigma + 0.5)
        k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        k /= k.sum()
        idx = np.arange(n)
        d = idx[:, None] - idx[None, :]
        m = np.zeros((n, n), dtype=np.float32)
        ok = np.abs(d) <= radius
        m[ok] = k[d[ok] + radius]
        _GAUSS_CACHE[key] = m
    return _GAUSS_CACHE[key]


class ReconSystem:
    """Projector/back-projector for one bed.  Reusable across noise realizations (caches attenuation + sensitivity)."""

    def __init__(self, ps: ProjectionSet, cfg: ReconConfig, mu: np.ndarray | None = None, psf: PsfParams | None = None):
        self.ps, self.cfg = ps, cfg
        self.vt = view_table(ps, cfg.rotation_sign)
        self.r0, self.r1 = cfg.rows if cfg.rows else (0, ps.rows)
        if not (0 <= self.r0 < self.r1 <= ps.rows):
            raise ValueError(f"invalid row range {cfg.rows} for {ps.rows} rows")
        self.nz, self.nc = self.r1 - self.r0, ps.cols
        self.ny = self.nx = self.nc
        self.nd = self.ny
        self.dx = self.vt.pixel
        self.n_views = len(self.vt.alpha)
        self.psf = (psf or PsfParams.from_header(ps)) if cfg.psf else None
        self.pool = ThreadPoolExecutor(cfg.threads or (os.cpu_count() or 4))
        self.mu = mu[self.r0:self.r1] if (cfg.attenuation and mu is not None) else None
        self._trig = [(math.cos(a), math.sin(a)) for a in self.vt.alpha]
        ctr = (self.nc - 1) / 2.0
        depth = (np.arange(self.nd) - ctr) * self.dx
        self.depth_dist = self.vt.radius[:, None] + depth[None, :]   # (n_views, nd) distance to collimator face (mm)
        self.depth_ok = self.depth_dist > 0.0
        self._bins = [self._make_bins(v) for v in range(self.n_views)]
        self._att: list[np.ndarray] | None = None
        if self.mu is not None:
            self._att = list(self.pool.map(self._compute_att, range(self.n_views)))
        self._sens: dict[int, list[np.ndarray]] = {}
        self.subset_views = self._make_subsets(cfg.subsets)

    # ------------------------------------------------------------------ geometry helpers
    def _make_subsets(self, n_sub: int) -> list[np.ndarray]:
        order = np.argsort(np.mod(self.vt.alpha, 2 * math.pi), kind="stable")
        return [order[k::n_sub] for k in range(n_sub)]

    def _rot_params(self, v: int, inverse: bool):
        c, s = self._trig[v]
        ctr = (self.nc - 1) / 2.0
        m = np.array([[c, -s], [s, c]]) if inverse else np.array([[c, s], [-s, c]])
        return m, ctr - m @ np.array([ctr, ctr])

    def _rotate(self, vol: np.ndarray, v: int, inverse: bool) -> np.ndarray:
        m, off = self._rot_params(v, inverse)
        out = np.empty(vol.shape, dtype=np.float32)
        for z in range(vol.shape[0]):
            ndi.affine_transform(vol[z], m, off, order=1, mode="constant", cval=0.0, output=out[z])
        return out

    def _compute_att(self, v: int) -> np.ndarray:
        mu_r = self._rotate(self.mu, v, inverse=False)
        mu_r[:, ~self.depth_ok[v], :] = 0.0
        cum = np.cumsum(mu_r, axis=1, dtype=np.float32) - 0.5 * mu_r
        return np.exp(-self.dx * cum, dtype=np.float32)

    def _make_bins(self, v: int):
        """Depth planes (contiguous from id0 on) grouped by Gaussian sigma: (id0, starts, counts, Gz, Gc)."""
        ok = np.flatnonzero(self.depth_ok[v])
        if ok.size == 0:
            return None
        id0 = int(ok[0])
        if self.psf is None:
            return (id0, np.array([0]), np.array([ok.size]), None, None)
        sig = self.psf.fwhm(self.depth_dist[v, ok]) * FWHM2SIGMA / self.dx
        q = np.round(sig / 0.1).astype(int)
        starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        counts = np.diff(np.r_[starts, ok.size])
        gz = np.stack([gauss_matrix(int(q[s]), self.nz) for s in starts])
        gc = np.stack([gauss_matrix(int(q[s]), self.nc) for s in starts])
        return (id0, starts, counts, gz, gc)

    # ------------------------------------------------------------------ single-view operators
    def _fwd_view(self, f: np.ndarray, v: int) -> np.ndarray:
        bins = self._bins[v]
        if bins is None:
            return np.zeros((self.nz, self.nc), dtype=np.float32)
        id0, starts, counts, gz, gc = bins
        r = self._rotate(f, v, inverse=False)
        if self._att is not None:
            r *= self._att[v]
        slabs = np.add.reduceat(r[:, id0:, :], starts, axis=1)          # (nz, nb, nc)
        if gz is None:
            return slabs.sum(axis=1)
        s = slabs.transpose(1, 0, 2)                                   # (nb, nz, nc)
        return np.matmul(np.matmul(gz, s), gc).sum(axis=0)

    def _back_view(self, q: np.ndarray, v: int) -> np.ndarray:
        rb = np.zeros((self.nz, self.nd, self.nc), dtype=np.float32)
        bins = self._bins[v]
        if bins is not None:
            id0, starts, counts, gz, gc = bins
            if gz is None:
                blurred = np.broadcast_to(q, (len(starts),) + q.shape)
            else:
                blurred = np.matmul(np.matmul(gz, q[None]), gc)            # (nb, nz, nc)
            rb[:, id0:, :] = np.repeat(blurred.transpose(1, 0, 2), counts, axis=1)
            if self._att is not None:
                rb *= self._att[v]
        return self._rotate(rb, v, inverse=True)

    # ------------------------------------------------------------------ batched operators
    def forward(self, f: np.ndarray, views: np.ndarray | None = None) -> np.ndarray:
        views = np.arange(self.n_views) if views is None else views
        return np.stack(list(self.pool.map(lambda v: self._fwd_view(f, int(v)), views)))

    def back(self, proj: np.ndarray, views: np.ndarray) -> np.ndarray:
        n_chunk = max(1, min(len(views), self.pool._max_workers))
        chunks = [c for c in np.array_split(np.arange(len(views)), n_chunk) if len(c)]

        def work(idx):
            acc = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)
            for i in idx:
                acc += self._back_view(proj[i], int(views[i]))
            return acc

        return np.sum(list(self.pool.map(work, chunks)), axis=0)

    def sensitivity(self, n_sub: int) -> list[np.ndarray]:
        if n_sub not in self._sens:
            subs = self.subset_views if n_sub == len(self.subset_views) else self._make_subsets(n_sub)
            ones = np.ones((1, self.nz, self.nc), dtype=np.float32)
            self._sens[n_sub] = [self.back(np.repeat(ones, len(s), axis=0), s) for s in subs]
        return self._sens[n_sub]

    # ------------------------------------------------------------------ data preparation
    def projections(self, counts: np.ndarray, window: int | None = None) -> np.ndarray:
        w = self.cfg.photopeak_window if window is None else window
        p = counts[self.vt.frames(self.ps, w)][:, self.r0:self.r1, :].astype(np.float32)
        return p[:, :, ::-1].copy() if self.cfg.flip_columns else p

    def scatter_estimate(self, counts: np.ndarray) -> np.ndarray | None:
        cfg, ps = self.cfg, self.ps
        if not cfg.scatter or cfg.scatter_window >= ps.n_win or cfg.scatter_window == cfg.photopeak_window:
            return None
        wp, ws = ps.windows[cfg.photopeak_window], ps.windows[cfg.scatter_window]
        width_ratio = (wp.upper - wp.lower) / max(ws.upper - ws.lower, 1e-6)
        s = self.projections(counts, cfg.scatter_window) * (cfg.scatter_k * width_ratio)
        if cfg.scatter_smooth_fwhm > 0:
            sig = cfg.scatter_smooth_fwhm * FWHM2SIGMA / self.dx
            s = np.stack([ndi.gaussian_filter(x, sig, mode="nearest") for x in s])
        return s

    # ------------------------------------------------------------------ OSEM
    def reconstruct(self, counts: np.ndarray, progress=None, cancel=None) -> np.ndarray:
        """OSEM of the photopeak window of `counts` (n_frames, rows, cols).

        Returns (nz, ny, nx) in counts/view/voxel (nz = number of reconstructed rows).
        """
        cfg = self.cfg
        P = self.projections(counts)
        S = self.scatter_estimate(counts)
        sens = self.sensitivity(cfg.subsets)
        support = sens[0] > 1e-3 * sens[0].max()
        # starting estimate: uniform, scaled so the first subset's projections match the data in total
        f = np.ones((self.nz, self.ny, self.nx), dtype=np.float32)
        s0 = self.subset_views[0]
        est0 = self.forward(f, s0)
        scale = max(P[s0].sum() - (S[s0].sum() if S is not None else 0.0), 1.0) / max(est0.sum(), 1e-9)
        f *= scale * support
        total, done = cfg.iterations * cfg.subsets, 0
        for _ in range(cfg.iterations):
            for k, sv in enumerate(self.subset_views):
                if cancel is not None and cancel():
                    raise InterruptedError
                est = self.forward(f, sv)
                den = est if S is None else est + S[sv]
                bp = self.back(P[sv] / np.maximum(den, 1e-4), sv)
                f *= bp / np.maximum(sens[k], 1e-6 * sens[k].max())
                f *= support
                done += 1
                if progress is not None:
                    progress(done, total)
        return flt.apply(f, cfg.filter_spec(), self.dx)

    def close(self):
        self.pool.shutdown(wait=False)


def to_bq_per_ml(f: np.ndarray, seconds_per_view: float, cps_per_mbq: float, voxel_mm: float) -> np.ndarray:
    """counts/view/voxel -> Bq/mL, given the photopeak planar sensitivity in cps/MBq and the (scaled) frame time."""
    return f / (seconds_per_view * cps_per_mbq * 1e-6 * (voxel_mm / 10.0) ** 3)
