"""Post-reconstruction filters: Gaussian, 3-D Butterworth and non-local means.

Gaussian and Butterworth are linear and conserve the volume total (the Butterworth gain at zero frequency is 1).
Non-local means is non-linear: its smoothing depends on the local noise level, so VOI bias can change with the count
level.  Compare count levels with the same filter, and prefer a linear filter (or none) for the quantitative numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

FWHM2SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
KINDS = ("none", "gaussian", "butterworth", "nlm")
KIND_LABELS = {"none": "None", "gaussian": "Gaussian", "butterworth": "Butterworth", "nlm": "Non-local means"}


@dataclass(frozen=True)
class FilterSpec:
    kind: str = "gaussian"          # none | gaussian | butterworth | nlm
    fwhm_mm: float = 4.0            # gaussian
    cutoff_cpcm: float = 0.5        # butterworth cut-off, cycles/cm (amplitude 1/sqrt(2) there)
    order: int = 5                  # butterworth order (higher = sharper roll-off)
    nlm_strength: float = 1.0       # nlm: h = strength x estimated noise SD
    nlm_patch: int = 3              # nlm patch width (voxels, odd)
    nlm_search: int = 5             # nlm search-window width (voxels, odd)

    def label(self) -> str:
        if self.kind == "gaussian":
            return f"Gauss {self.fwhm_mm:g} mm" if self.fwhm_mm > 0 else "none"
        if self.kind == "butterworth":
            return f"Butterworth {self.cutoff_cpcm:g} c/cm o{self.order}"
        if self.kind == "nlm":
            return f"NLM h={self.nlm_strength:g}"
        return "none"

    @property
    def linear(self) -> bool:
        return self.kind != "nlm"


def apply(vol: np.ndarray, spec: FilterSpec | None, voxel_mm: float) -> np.ndarray:
    if spec is None or spec.kind == "none":
        return vol
    if spec.kind == "gaussian":
        return gaussian(vol, spec.fwhm_mm, voxel_mm)
    if spec.kind == "butterworth":
        return butterworth(vol, spec.cutoff_cpcm, spec.order, voxel_mm)
    if spec.kind == "nlm":
        return nonlocal_means(vol, spec.nlm_strength, spec.nlm_patch, spec.nlm_search)
    raise ValueError(f"unknown filter {spec.kind!r}")


def gaussian(vol: np.ndarray, fwhm_mm: float, voxel_mm: float) -> np.ndarray:
    if fwhm_mm <= 0:
        return vol
    return ndi.gaussian_filter(vol, fwhm_mm * FWHM2SIGMA / voxel_mm, mode="constant").astype(vol.dtype, copy=False)


def butterworth_response(shape, cutoff_cpcm: float, order: int, voxel_mm: float) -> np.ndarray:
    """|H(f)| = 1 / sqrt(1 + (f / fc)^(2n)) on the rfftn grid (radial frequency, isotropic voxels)."""
    fc = cutoff_cpcm / 10.0                                   # cycles/mm
    fr = [np.fft.fftfreq(n, d=voxel_mm) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1], d=voxel_mm)]
    grids = np.meshgrid(*fr, indexing="ij", sparse=True)
    f2 = sum(g ** 2 for g in grids)
    return 1.0 / np.sqrt(1.0 + (f2 / fc ** 2) ** order)


def butterworth(vol: np.ndarray, cutoff_cpcm: float, order: int, voxel_mm: float) -> np.ndarray:
    """3-D Butterworth low-pass.  Zero-padded by half the volume on every side so activity does not wrap around."""
    if cutoff_cpcm <= 0:
        return vol
    pad = [(n // 2, n // 2) for n in vol.shape]
    x = np.pad(vol.astype(np.float32), pad)
    h = butterworth_response(x.shape, cutoff_cpcm, order, voxel_mm)
    y = np.fft.irfftn(np.fft.rfftn(x) * h, s=x.shape, axes=tuple(range(x.ndim)))
    sl = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, vol.shape))
    return y[sl].astype(vol.dtype, copy=False)


def noise_sd(vol: np.ndarray) -> float:
    """Robust noise SD: MAD of the difference between the volume and a 3x3x3 mean, over voxels with signal."""
    v = vol.astype(np.float32)
    resid = v - ndi.uniform_filter(v, 3, mode="nearest")
    smooth = ndi.uniform_filter(v, 5, mode="nearest")        # select by smoothed signal, not by the noisy value
    m = smooth > 0.05 * float(smooth.max())
    if m.sum() > 100:                                         # leave out edges, whose residual is structure, not noise
        grad = ndi.gaussian_gradient_magnitude(v, 1.5)
        m &= grad <= np.percentile(grad[m], 40)
    r = resid[m] if m.sum() > 50 else resid.ravel()
    # residual of a 27-voxel mean has variance (26/27) sigma^2
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) / math.sqrt(26.0 / 27.0)


def nonlocal_means(vol: np.ndarray, strength: float = 1.0, patch: int = 3, search: int = 5,
                   sigma: float | None = None) -> np.ndarray:
    """Pixel-wise 3-D non-local means (Buades) with patch distances computed by box filtering per search offset.

    h = strength * sigma; weights exp(-max(d2 - 2 sigma^2, 0) / h^2), d2 = mean squared patch difference.
    """
    v = vol.astype(np.float32)
    sigma = noise_sd(v) if sigma is None else sigma
    if sigma <= 0 or strength <= 0:
        return vol
    h2 = (strength * sigma) ** 2
    r = search // 2
    pad = r
    vp = np.pad(v, pad, mode="reflect")
    acc = np.zeros_like(v)
    wsum = np.zeros_like(v)
    wmax = np.zeros_like(v)
    nz, ny, nx = v.shape
    for dz in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dz == dy == dx == 0:
                    continue
                sh = vp[pad + dz:pad + dz + nz, pad + dy:pad + dy + ny, pad + dx:pad + dx + nx]
                d2 = ndi.uniform_filter((v - sh) ** 2, patch, mode="nearest")
                w = np.exp(-np.maximum(d2 - 2.0 * sigma ** 2, 0.0) / h2)
                acc += w * sh
                wsum += w
                np.maximum(wmax, w, out=wmax)
    wmax[wmax == 0] = 1.0                       # centre voxel gets the largest neighbour weight (standard choice)
    acc += wmax * v
    wsum += wmax
    return (acc / wsum).astype(vol.dtype, copy=False)
