"""More counts per stop than the acquired scan holds, made from the acquired projections alone.

Thinning can only remove counts.  Two ways to go the other way, neither of which uses the reconstruction or its system
model, so whatever the model gets wrong (scatter, collimator, attenuation) stays in the data as it is in a real scan:

simulate   The measured projections are smoothed, within the detector and a little across neighbouring gantry angles,
           and taken as the expected counts.  A scan at any multiple of the acquired dwell is a Poisson draw from that
           mean times the multiple.  Every energy window is drawn, so the scatter estimate carries the right noise.
           The smoothing follows the counts: little where there are many (hot structures keep their resolution), much
           where there are few (the background is not left as isolated single counts).
           All draws share the one mean, so their spread is exactly the Poisson noise of a scan of that mean, and
           they are compared with the reconstruction of the mean itself.  Cost: the mean is the measured object
           blurred by the smoothing and still carrying some of the measured noise, not the true object.

combine    The counts of neighbouring stops are added onto fewer stops: 48 stops become 24 with twice the counts each.
           Every acquired view gives its counts to the nearest kept view; a view half-way between two kept views is
           split between them by a fair binomial draw.  Each count is used once, so the combined views are independent
           Poisson data, and they keep their real angle and detector radius.  The kept view then holds counts of
           views on both sides of it: the first-order change with angle cancels by symmetry.  What is left (the
           curvature) is estimated from the smoothed projections and handed to the reconstruction as a known term
           (`combine_correction`), the way the scatter estimate is.

Views are indexed det * n_view + view throughout, the order of recon.view_table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from recon import view_table
from spect_io import ProjectionSet

FWHM2SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
TWO_PI = 2.0 * math.pi


# ====================================================================== the ring of views
@dataclass(frozen=True)
class Ring:
    angle: np.ndarray        # (n_views,) detector angle of every view, 0 .. 2 pi
    order: np.ndarray        # view indices sorted by angle
    step: float              # median angle between neighbouring views (rad)
    closed: bool             # the views cover the whole circle evenly, so the first and last are neighbours too

    @property
    def n(self) -> int:
        return len(self.angle)


def view_ring(ps: ProjectionSet) -> Ring:
    vt = view_table(ps)
    ang = np.mod(vt.alpha, TWO_PI)
    order = np.argsort(ang, kind="stable")
    gaps = np.diff(np.concatenate([ang[order], [ang[order][0] + TWO_PI]]))
    step = float(np.median(gaps))
    return Ring(ang, order, step, bool(np.all(np.abs(gaps - step) < 0.05 * step)))


def _views(ps: ProjectionSet, counts: np.ndarray, window: int) -> np.ndarray:
    """(n_views, rows, cols) of one energy window, in view-index order."""
    return counts[ps.index[window].reshape(-1)]


# ====================================================================== simulate
def _kernel_neff(sigma: float) -> float:
    """Number of independent samples a 1-D Gaussian of this sigma (in samples) averages: 1 / sum(w^2)."""
    if sigma <= 0:
        return 1.0
    r = max(int(math.ceil(4 * sigma)), 1)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    return float(1.0 / (w ** 2).sum())


def n_eff(ps: ProjectionSet, fwhm_mm: float, stops_sigma: float) -> float:
    """Number of projection pixels whose counts a Gaussian of this size averages into one pixel."""
    sx = fwhm_mm * FWHM2SIGMA / float(ps.header.PixelSpacing[0])
    return _kernel_neff(sx) ** 2 * _kernel_neff(stops_sigma)


def smoothing_ladder(fwhm_mm: float, min_fwhm_mm: float | None) -> list[float]:
    """The smoothing widths tried at each pixel, finest first (0 = the measured counts themselves)."""
    if min_fwhm_mm is None or min_fwhm_mm >= fwhm_mm:
        return [float(fwhm_mm)]
    out = [float(min_fwhm_mm)]
    nxt = max(float(min_fwhm_mm) * 1.5, 6.0)
    while nxt < fwhm_mm / 1.25:
        out.append(nxt)
        nxt *= 1.5
    return out + [float(fwhm_mm)]


def smoothed_mean(ps: ProjectionSet, fwhm_mm: float = 20.0, stops_sigma: float = 0.5, min_fwhm_mm: float | None = 0.0,
                  knee_counts: float = 25.0, counts: np.ndarray | None = None, stops=None) -> np.ndarray:
    """Expected counts of every frame at the acquired dwell, estimated by smoothing the measured projections.

    Each pixel takes the finest smoothing whose kernel gathers at least `knee_counts` counts there, so hot structures
    are left nearly as measured and the low-count background gets the widest kernel.

    fwhm_mm      widest Gaussian FWHM within the detector plane (used where counts are few)
    min_fwhm_mm  finest one (0: the measured counts themselves where a single pixel holds enough).  Widths in between
                 go up in steps of 1.5 (smoothing_ladder); between two neighbouring widths the result is interpolated
                 by where `knee_counts` falls between the counts they gather.  None: fwhm_mm everywhere.
    stops_sigma  Gaussian sigma across neighbouring views, in gantry steps, applied with every width above 0 (round
                 the whole circle when the views close it; the two heads of a 2 x 180 degree scan continue each other)
    counts       the counts to smooth when they are not the acquired ones (a thinned scan, same frame layout)
    stops        use only these gantry stops, as a scan that stopped nowhere else: the other stops are neither read
                 nor filled (0 in the result).  The smoothing across views then runs over the kept views only, with
                 `stops_sigma` still meant in acquired gantry steps, so it fades as the kept stops get further apart.
    The total counts of each energy window are kept.
    """
    ring = view_ring(ps)
    data = ps.counts if counts is None else counts
    px = float(ps.header.PixelSpacing[0])
    sa = max(float(stops_sigma), 0.0)
    order, closed = ring.order, ring.closed
    if stops is not None:
        st = np.unique(np.asarray(stops, int))
        if st.size == 0 or st.min() < 0 or st.max() >= ps.n_view:
            raise ValueError("smoothed_mean: stops outside the scan")
        order = order[np.isin(order % ps.n_view, st)]            # kept views, still in the order of their angle
        gaps = np.diff(np.concatenate([ring.angle[order], [ring.angle[order][0] + TWO_PI]]))
        step = float(np.median(gaps))
        closed = bool(ring.closed and np.all(np.abs(gaps - step) < 0.05 * step))
        sa *= ring.step / max(step, 1e-12)
    ladder = smoothing_ladder(fwhm_mm, min_fwhm_mm)
    mode = ("wrap" if closed else "nearest", "nearest", "nearest")
    out = np.zeros(data.shape, np.float32)

    def smooth(x, f):
        return x if f <= 0 else ndi.gaussian_filter(x, (sa, f * FWHM2SIGMA / px, f * FWHM2SIGMA / px), mode=mode)

    for w in range(ps.n_win):
        x = _views(ps, data, w)[order].astype(np.float32)
        s = smooth(x, ladder[0])
        gathered = s * (n_eff(ps, ladder[0], sa) if ladder[0] > 0 else 1.0)
        need = gathered < knee_counts                             # pixels that still want a wider kernel
        for f in ladder[1:]:
            if not need.any():
                break
            nxt = smooth(x, f)
            g2 = nxt * n_eff(ps, f, sa)
            t = np.clip((knee_counts - gathered) / np.maximum(g2 - gathered, 1e-6), 0.0, 1.0)
            s = np.where(need, s + t * (nxt - s), s)
            reached = g2 >= knee_counts
            s = np.where(need & ~reached, nxt, s)                 # not enough yet: take this width and go on
            need = need & ~reached
            gathered = np.where(need, g2, gathered)
        tot = float(s.sum(dtype=np.float64))
        if tot > 0:
            s = s * (float(x.sum(dtype=np.float64)) / tot)
        out[ps.index[w].reshape(-1)[order]] = s
    return out


def poisson_scan(mean: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    """One scan at `scale` times the acquired dwell: independent Poisson counts with mean scale * mean."""
    return rng.poisson(np.maximum(mean, 0.0).astype(np.float64) * float(scale)).astype(np.int32)


# ====================================================================== combine neighbouring stops
def combine_shares(ps: ProjectionSet, stops) -> tuple[np.ndarray, np.ndarray]:
    """(kept view indices, share): share[i, j] is the part of acquired view j that goes to kept view i.

    A view goes to the kept view nearest in angle; views equally near to several kept views are shared equally.
    Columns add to 1, so no count is used twice and none is dropped.
    """
    stops = np.unique(np.asarray(stops, int))
    if stops.size == 0 or stops.min() < 0 or stops.max() >= ps.n_view:
        raise ValueError("combine: stops outside the scan")
    ring = view_ring(ps)
    view_of = np.tile(np.arange(ps.n_view), ps.n_det)
    kept = np.flatnonzero(np.isin(view_of, stops))
    d = np.abs(ring.angle[kept][:, None] - ring.angle[None, :])
    d = np.minimum(d, TWO_PI - d)                                   # (kept, all) angle between the views
    near = d <= d.min(axis=0, keepdims=True) + 0.02 * ring.step
    return kept, (near / near.sum(axis=0, keepdims=True)).astype(np.float64)


def combine_scan(ps: ProjectionSet, stops, share_used: float = 1.0, rng: np.random.Generator | None = None) -> dict:
    """The scan with every view's counts moved onto the kept stops.

    share_used  fraction of all acquired counts to use (1 = all; below 1 every count is kept with that probability,
                which is the combined scan at a shorter dwell)
    Returns {"counts": (n_frames, rows, cols) int32, zero in the frames of unused stops,
             "weight": (n_views,) dwell of every kept view in units of the acquired dwell (0 elsewhere),
             "kept": kept view indices, "share": see combine_shares}.
    """
    q = float(share_used)
    if not 0.0 < q <= 1.0 + 1e-9:
        raise ValueError("combine: the share of the counts must be above 0 and at most 1")
    q = min(q, 1.0)
    rng = rng or np.random.default_rng()
    kept, share = combine_shares(ps, stops)
    out = np.zeros(ps.counts.shape, np.int32)
    for w in range(ps.n_win):
        frames = ps.index[w].reshape(-1)
        acc = np.zeros((len(kept),) + ps.counts.shape[1:], np.int64)
        for j in range(share.shape[1]):
            to = np.flatnonzero(share[:, j] > 0)
            left = ps.counts[frames[j]].astype(np.int64)
            p_left = 1.0
            for i in to:                                           # multinomial split, one binomial at a time
                p = q * share[i, j]
                k = left if p >= p_left - 1e-12 else rng.binomial(left, p / p_left)
                acc[i] += k
                left = left - k
                p_left -= p
        out[frames[kept]] = acc
    weight = np.zeros(share.shape[1], np.float32)
    weight[kept] = q * share.sum(axis=1)
    return {"counts": out, "weight": weight, "kept": kept, "share": share, "share_used": q}


def combine_correction(ps: ProjectionSet, mean: np.ndarray, comb: dict) -> np.ndarray:
    """Expected counts a combined view holds beyond those of its own angle, from the smoothed projections.

    For kept view i:  c_i = share_used * sum_j share[i, j] * (mean_j - mean_i).  The combined data are then modelled as
    weight_i * (projection at the angle of view i) + c_i.  (n_frames, rows, cols) float32, zero in unused frames.
    """
    kept, share, q = comb["kept"], comb["share"], comb["share_used"]
    out = np.zeros(mean.shape, np.float32)
    for w in range(ps.n_win):
        frames = ps.index[w].reshape(-1)
        m = mean[frames].astype(np.float64)
        mixed = np.tensordot(share, m, axes=(1, 0))                # (kept, rows, cols)
        out[frames[kept]] = q * (mixed - share.sum(axis=1)[:, None, None] * m[kept])
    return out
