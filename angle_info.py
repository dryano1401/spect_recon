"""Which projection angles carry the information about a VOI?  Per-stop Fisher information, dwell-time designs, and an
evaluation of the designs by Poisson thinning with exactly independent realizations.

Gantry stops
------------
A dual-head camera acquires the views of both heads at the same time, so acquisition time can only be redistributed
between gantry *stops* (view index v, every head), not between single views.  Everything below works per stop.

Information model
-----------------
The activity is written as a few regions scaled by unknown factors theta_k (target VOI, a shell around it, and the
rest of the body split into angular sectors around the target), each with the shape of the reference image:
    ybar_v(theta) = p_s * ( sum_k theta_k A_v t_k + S_v )          (p_s = dwell of stop s as a fraction of the acquired one)
For Poisson data the Fisher information is F(p) = sum_s p_s F_s with F_s[j,k] = sum_{v in s, pixels} (A_v t_j)(A_v t_k)/ybar_v.
The Cramer-Rao bound on the target factor, 100*sqrt([F^-1]_00) %, is the best achievable relative SD of the VOI
activity for that dwell design.  It includes attenuation, depth-dependent resolution and scatter through the projector,
and the nuisance regions make it account for spill-in from neighbouring activity.  OSEM does not reach the bound, so it
is used to rank stops and to derive designs; the thinning evaluation measures what the reconstruction actually does.

Designs (all with the same total time: mean p over stops = budget)
--------------------------------------------------------------------
uniform                equal dwell
proportional           dwell proportional to (target Fisher information of the stop)^gamma, clipped to [p_min, p_max]
crb_optimal            minimises the bound (convex, Frank-Wolfe on {p_min <= p <= p_max, mean p = budget})
sparse_even/greedy     only n stops acquired (evenly spaced, or chosen by backward elimination on the bound)

Angle selections (no thinning)
------------------------------
The other question is which stops are needed at all.  A Selection is a set of stops used at their full acquired dwell;
evaluate_selections reconstructs each one and compares it with the reconstruction from every stop, for the measured
data and for noise-free projections of the reference (the effect of the angular sampling alone).  Selections come from
rules (even spacing, highest information, backward elimination on the bound with or without a limit on gaps, one arc,
random, repeating keep/skip, one block left out) or are entered by hand.

Independent realizations
------------------------
Realizations thinned from one dataset share counts, so their spread under-reports the noise, and with per-stop dwell
fractions there is no simple correction.  Instead each pair of realizations is drawn from *disjoint* binomial shares of
the counts (DisjointSampler): splitting a Poisson count multinomially gives independent Poisson counts, so the two
members are statistically independent scans and Var = E[(x1 - x2)^2] / 2 is unbiased.  This needs p_s <= 0.5 per stop.
"""
from __future__ import annotations

import csv
import math
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import filters as flt
from recon import ReconSystem
from spect_io import ProjectionSet, build_recon_dataset, recon_slope, write_dataset

# ====================================================================== stops


def stop_of_view(system: ReconSystem) -> np.ndarray:
    """Gantry stop of every projector view (heads at the same stop are acquired simultaneously)."""
    return system.vt.view.astype(int).copy()


def n_stops(system: ReconSystem) -> int:
    return int(system.vt.view.max()) + 1


def view_weights(system: ReconSystem, p_stop: np.ndarray) -> np.ndarray:
    return np.asarray(p_stop, dtype=np.float32)[stop_of_view(system)]


def frame_fractions(ps: ProjectionSet, p_stop: np.ndarray) -> np.ndarray:
    """Per-frame thinning fraction (every energy window and head of a stop gets the stop's fraction)."""
    return np.asarray(p_stop, dtype=float)[ps.view_vec0]


# ====================================================================== regions


def target_from_threshold(vol: np.ndarray, frac: float, largest: bool = True) -> np.ndarray:
    m = vol >= frac * float(vol.max())
    if largest and m.any():
        lab, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
    return m


def _split_sectors(mask: np.ndarray, centre_yx, n: int) -> list[np.ndarray]:
    """Split a mask into n transverse angular sectors around centre (y, x)."""
    if n <= 1:
        return [mask] if mask.any() else []
    idx = np.nonzero(mask)
    ang = np.mod(np.arctan2(idx[1] - centre_yx[0], idx[2] - centre_yx[1]), 2 * math.pi)
    sec = np.minimum((ang / (2 * math.pi) * n).astype(int), n - 1)
    out = []
    for k in range(n):
        m = np.zeros_like(mask)
        sel = sec == k
        m[idx[0][sel], idx[1][sel], idx[2][sel]] = True
        if m.any():
            out.append(m)
    return out


def _split_octants(mask: np.ndarray) -> list[np.ndarray]:
    """Split a mask into (up to) 8 parts by the sign of z, y, x relative to its centroid."""
    zc, yc, xc = ndi.center_of_mass(mask)
    zz, yy, xx = np.nonzero(mask)
    code = (zz >= zc).astype(int) * 4 + (yy >= yc).astype(int) * 2 + (xx >= xc).astype(int)
    out = []
    for k in range(8):
        sel = code == k
        if sel.sum() >= 2:
            m = np.zeros_like(mask)
            m[zz[sel], yy[sel], xx[sel]] = True
            out.append(m)
        elif sel.any():                       # fold tiny parts into the previous one
            if out:
                out[-1][zz[sel], yy[sel], xx[sel]] = True
            else:
                m = np.zeros_like(mask)
                m[zz[sel], yy[sel], xx[sel]] = True
                out.append(m)
    return out


def regions(ref: np.ndarray, target: np.ndarray, voxel_mm: float, n_sectors: int = 4, shell_mm: float = 10.0,
            body_frac: float = 0.01, resolved: bool = True) -> tuple[list[np.ndarray], list[str], int]:
    """Parameter regions: target parts, shell, and the remaining activity in n_sectors transverse sectors.

    resolved=True splits the target into octants and the shell into 8 sectors.  The bound then also requires the data
    to resolve the *distribution* of activity around the target, which needs views from many directions.  With a
    single target region (resolved=False) the model knows the target's shape and simply favours the closest,
    least attenuated views; designs from it concentrate on one arc, which biases OSEM (limited-angle artefacts).
    Returns (masks, names, number of target parts); target parts come first.
    """
    it = max(1, int(round(shell_mm / voxel_mm))) if shell_mm > 0 else 0
    shell = (ndi.binary_dilation(target, iterations=it) & ~target) if it else np.zeros_like(target)
    smooth = ndi.uniform_filter(ref, 3)
    body = (smooth > body_frac * float(smooth.max())) & ~target & ~shell
    _, yc, xc = ndi.center_of_mass(target)
    t_parts = _split_octants(target) if resolved else [target]
    s_parts = _split_sectors(shell, (yc, xc), 8 if resolved else 1)
    b_parts = _split_sectors(body, (yc, xc), max(n_sectors, 1))
    masks = t_parts + s_parts + b_parts
    names = ([f"target part {k + 1}" for k in range(len(t_parts))] if len(t_parts) > 1 else ["target"]) + \
            ([f"shell sector {k + 1}" for k in range(len(s_parts))] if len(s_parts) > 1 else ["shell"] * len(s_parts)) + \
            ([f"body sector {k + 1}" for k in range(len(b_parts))] if len(b_parts) > 1 else ["body"] * len(b_parts))
    return masks, names, len(t_parts)


# ====================================================================== information


@dataclass
class ViewInfo:
    region_names: list[str]
    stop_view: np.ndarray            # (n_views,) stop index of each projector view
    det_view: np.ndarray             # (n_views,) head index
    angle_deg: np.ndarray            # (n_stops, n_det) gantry angle of each head at each stop (DICOM convention)
    fisher_view: np.ndarray          # (n_views, K, K) per full acquired dwell
    fisher_stop: np.ndarray          # (n_stops, K, K)
    counts_pp: np.ndarray            # (n_stops, n_det) measured photopeak counts
    scatter: np.ndarray              # (n_stops, n_det) scatter estimate in the photopeak window
    target_counts: np.ndarray        # (n_stops, n_det) expected counts from the target (A_v t_target)
    target_contrast: np.ndarray      # (n_stops, n_det) target share of expected counts inside its own footprint
    target_dist_mm: np.ndarray       # (n_stops, n_det) distance target centroid -> collimator face
    seconds_per_stop: float | None   # acquired dwell
    c: np.ndarray = None             # (K,) target total = sum_k c_k theta_k (relative), zero for nuisance regions

    @property
    def n_stops(self) -> int:
        return self.fisher_stop.shape[0]

    def target_info_view(self) -> np.ndarray:
        """(n_stops, n_det) information about the target total if everything else were known (c' F_v c), per head."""
        out = np.zeros(self.counts_pp.shape)
        out[self.stop_view, self.det_view] = np.einsum("j,vjk,k->v", self.c, self.fisher_view, self.c)
        return out

    def target_info_stop(self) -> np.ndarray:
        return np.einsum("j,sjk,k->s", self.c, self.fisher_stop, self.c)

    def crb_pct(self, p: np.ndarray) -> float:
        return crb_pct(self.fisher_stop, p, self.c)

    def loss_without_stop(self) -> np.ndarray:
        """% increase of the bound if one stop is skipped (all others keep the uniform dwell)."""
        base = self.crb_pct(np.ones(self.n_stops))
        out = np.empty(self.n_stops)
        for s in range(self.n_stops):
            p = np.ones(self.n_stops)
            p[s] = 0.0
            out[s] = 100.0 * (self.crb_pct(p) / base - 1.0)
        return out


def crb_pct(fisher_stop: np.ndarray, p: np.ndarray, c: np.ndarray | None = None) -> float:
    """100 * sqrt(c' F(p)^-1 c): relative SD bound of the target total for dwell fractions p."""
    F = np.tensordot(np.asarray(p, float), fisher_stop, axes=1)
    if c is None:
        c = np.eye(F.shape[0])[0]
    try:
        v = float(c @ np.linalg.solve(F, c))
    except np.linalg.LinAlgError:
        return float("inf")
    return 100.0 * math.sqrt(v) if v > 0 and np.isfinite(v) else float("inf")


def compute_info(system: ReconSystem, ps: ProjectionSet, counts: np.ndarray, ref: np.ndarray, target: np.ndarray,
                 n_sectors: int = 4, shell_mm: float = 10.0, scatter: np.ndarray | None = None,
                 resolved: bool = True, progress=None, cancel=None) -> ViewInfo:
    """Per-view Fisher information about the target.

    ref     reconstruction of `counts` in counts per *full acquired* view per voxel (as osem_weighted returns it)
    scatter optional scatter estimate per full view; by default from `counts` (DEW, as in the reconstruction)
    """
    dx = system.dx
    masks, names, n_t = regions(ref, target, dx, n_sectors, shell_mm, resolved=resolved)
    c = np.zeros(len(masks))
    c[:n_t] = [float(ref[m].sum()) for m in masks[:n_t]]
    c /= max(c.sum(), 1e-12)
    S = scatter if scatter is not None else system.scatter_estimate(counts)
    steps = len(masks) + 1
    done = 0

    def tick():
        nonlocal done
        done += 1
        if cancel is not None and cancel():
            raise InterruptedError
        if progress is not None:
            progress(done, steps)

    yb = system.forward(ref)
    tick()
    if S is not None:
        yb = yb + S
    yb = np.maximum(yb, 1e-6)
    nv = system.n_views
    G = []
    for m in masks:
        G.append(system.forward(np.where(m, ref, 0.0).astype(np.float32)).reshape(nv, -1))
        tick()
    G = np.stack(G)                                       # (K, nv, pix)
    W = G / yb.reshape(nv, -1)[None]
    fisher_view = np.einsum("jvp,kvp->vjk", G, W, optimize=True)
    sv = stop_of_view(system)
    dv = system.vt.det.astype(int)
    ns, nd = n_stops(system), int(dv.max()) + 1
    fisher_stop = np.zeros((ns,) + fisher_view.shape[1:])
    np.add.at(fisher_stop, sv, fisher_view)

    P = system.projections(counts)
    counts_pp = np.zeros((ns, nd))
    counts_pp[sv, dv] = P.reshape(nv, -1).sum(axis=1)
    scat = np.zeros((ns, nd))
    if S is not None:
        scat[sv, dv] = S.reshape(nv, -1).sum(axis=1)
    g0 = G[:n_t].sum(axis=0)
    tc = np.zeros((ns, nd))
    tc[sv, dv] = g0.sum(axis=1)
    contrast = np.zeros((ns, nd))
    ybf = yb.reshape(nv, -1)
    for v in range(nv):
        fp = g0[v] > 0.05 * max(float(g0[v].max()), 1e-12)
        contrast[sv[v], dv[v]] = g0[v][fp].sum() / max(float(ybf[v][fp].sum()), 1e-12) if fp.any() else 0.0
    # distance of the target centroid from each collimator face (same rotation convention as the projector)
    _, yc, xc = ndi.center_of_mass(target)
    ctr = (system.nc - 1) / 2.0
    dist = np.zeros((ns, nd))
    for v in range(nv):
        cs, sn = system._trig[v]
        dist[sv[v], dv[v]] = system.vt.radius[v] + (cs * (yc - ctr) - sn * (xc - ctr)) * dx
    angles = np.asarray(ps.angles, float).T[:ns, :nd]
    secs = ps.frame_duration_ms / 1000.0 if ps.frame_duration_ms else None
    return ViewInfo(names, sv, dv, angles, fisher_view, fisher_stop, counts_pp, scat, tc, contrast, dist, secs, c)


# ====================================================================== designs


@dataclass
class Design:
    name: str
    p: np.ndarray                    # dwell per stop as a fraction of the acquired dwell
    note: str = ""


def fit_box(w: np.ndarray, budget: float, lo: float, hi: float) -> np.ndarray:
    """Scale w so that mean(clip(c * w, lo, hi)) = budget (bisection on c)."""
    w = np.maximum(np.asarray(w, float), 0.0)
    if not (lo - 1e-12 <= budget <= hi + 1e-12):
        raise ValueError(f"budget {budget:.3g} outside the dwell limits [{lo:.3g}, {hi:.3g}]")
    if w.max() <= 0:
        return np.full(w.shape, budget)
    a, b = 0.0, 1.0
    while np.clip(b * w, lo, hi).mean() < budget:
        b *= 2.0
        if b > 1e12:
            break
    for _ in range(200):
        c = 0.5 * (a + b)
        if np.clip(c * w, lo, hi).mean() < budget:
            a = c
        else:
            b = c
    return np.clip(b * w, lo, hi)


def design_uniform(n: int, budget: float) -> Design:
    return Design("uniform", np.full(n, budget), "equal dwell at every stop")


def design_proportional(info: ViewInfo, budget: float, lo: float, hi: float, gamma: float = 0.5) -> Design:
    score = info.target_info_stop() ** gamma
    return Design(f"proportional (gamma {gamma:g})", fit_box(score, budget, lo, hi),
                  "dwell proportional to the stop's target information^gamma")


def design_crb(info: ViewInfo, budget: float, lo: float, hi: float, iters: int = 400) -> Design:
    """Minimise the target CRB over {lo <= p <= hi, mean p = budget} (Frank-Wolfe with a line search)."""
    Fs = info.fisher_stop
    n = Fs.shape[0]
    if not (lo - 1e-12 <= budget <= hi + 1e-12):
        raise ValueError(f"budget {budget:.3g} outside the dwell limits [{lo:.3g}, {hi:.3g}]")
    p = np.full(n, budget)
    total = n * budget
    grid = np.linspace(0.0, 1.0, 41)[1:]
    for _ in range(iters):
        F = np.tensordot(p, Fs, axes=1)
        u = np.linalg.solve(F, info.c)
        g = -np.einsum("i,sij,j->s", u, Fs, u)
        x = np.full(n, lo)
        room = total - n * lo
        for s in np.argsort(g):
            add = min(hi - lo, room)
            x[s] += add
            room -= add
            if room <= 1e-12:
                break
        best_val, best_t = info.crb_pct(p), 0.0
        for t in grid:
            val = info.crb_pct(p + t * (x - p))
            if val < best_val:
                best_val, best_t = val, t
        if best_t == 0.0:
            break
        p = p + best_t * (x - p)
    return Design("CRB-optimal", p, "minimises the Cramer-Rao bound on the target activity")


def design_sparse_even(n: int, keep: int, budget: float, hi: float) -> Design:
    idx = np.unique(np.floor(np.arange(keep) * n / keep).astype(int))
    p = np.zeros(n)
    p[idx] = budget * n / len(idx)
    if p.max() > hi + 1e-9:
        raise ValueError(f"{keep} stops at this budget need {p.max():.3g} of the acquired dwell per stop (> {hi:.3g})")
    return Design(f"{len(idx)} stops, even", p, "only every k-th stop, longer dwell")


def design_sparse_greedy(info: ViewInfo, keep: int, budget: float, hi: float) -> Design:
    Fs = info.fisher_stop
    n = Fs.shape[0]
    active = list(range(n))
    while len(active) > keep:
        best, best_val = None, float("inf")
        for s in active:
            w = np.zeros(n)
            w[[a for a in active if a != s]] = 1.0
            val = info.crb_pct(w)
            if val < best_val:
                best, best_val = s, val
        active.remove(best)
    p = np.zeros(n)
    p[active] = budget * n / keep
    if p.max() > hi + 1e-9:
        raise ValueError(f"{keep} stops at this budget need {p.max():.3g} of the acquired dwell per stop (> {hi:.3g})")
    return Design(f"{keep} stops, by information", p, "stops kept by backward elimination on the bound")


# ====================================================================== sampling + weighted OSEM


class DisjointSampler:
    """Thinned copies of one dataset that are mutually independent Poisson data.

    Each draw takes a binomial share of the counts not used by earlier draws.  Draw r with per-frame fraction f_r is
    then Poisson(f_r * lambda) and independent of every other draw, as long as sum_r f_r <= 1 for each frame.
    """

    def __init__(self, counts: np.ndarray):
        self.remaining = counts.astype(np.int64, copy=True)
        self.frac = np.ones(counts.shape[0])

    def copy(self) -> "DisjointSampler":
        s = DisjointSampler.__new__(DisjointSampler)
        s.remaining, s.frac = self.remaining.copy(), self.frac.copy()
        return s

    def draw(self, f_frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        f = np.asarray(f_frame, float)
        if np.any(f > self.frac + 1e-9):
            raise ValueError("requested fractions exceed the unused share of the data")
        prob = np.divide(f, self.frac, out=np.zeros_like(f), where=self.frac > 0)
        k = rng.binomial(self.remaining, np.clip(prob, 0.0, 1.0)[:, None, None])
        self.remaining -= k
        self.frac = np.maximum(self.frac - f, 0.0)
        return k


def rng_for(seed: int, *keys) -> np.random.Generator:
    spawn = tuple(zlib.crc32(str(k).encode()) for k in keys)
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=spawn))


def osem_weighted(system: ReconSystem, counts: np.ndarray, w_view: np.ndarray, iterations: int | None = None,
                  subsets: int | None = None, postfilter: flt.FilterSpec | None = None, progress=None,
                  cancel=None, P: np.ndarray | None = None, S: np.ndarray | None = None) -> np.ndarray:
    """OSEM with a per-view dwell weight w (fraction of the acquired dwell; 0 = view not acquired).

    Model: E[P_v] = w_v * A_v f + S_v, with S_v estimated from the (thinned) data itself.  The result is in counts per
    *full acquired* view per voxel whatever the weights, so designs are directly comparable with the full-data recon.
    """
    cfg = system.cfg
    iterations = iterations or cfg.iterations
    subsets = subsets or cfg.subsets
    w = np.asarray(w_view, np.float32)
    if P is None:                      # P / S may be given directly (photopeak projections, scatter), e.g. for tests
        P = system.projections(counts)
        S = system.scatter_estimate(counts)
    active = np.flatnonzero(w > 0)
    order = active[np.argsort(np.mod(system.vt.alpha[active], 2 * math.pi), kind="stable")]
    subs = [order[k::subsets] for k in range(subsets) if len(order[k::subsets])]
    ones = np.ones((1, system.nz, system.nc), np.float32)
    sens = [system.back(w[sv][:, None, None] * np.repeat(ones, len(sv), axis=0), sv) for sv in subs]
    tot_sens = np.sum(sens, axis=0)
    support = tot_sens > 1e-3 * tot_sens.max()
    f = np.ones((system.nz, system.ny, system.nx), np.float32)
    s0 = subs[0]
    est0 = system.forward(f, s0) * w[s0][:, None, None]
    data0 = P[s0].sum() - (S[s0].sum() if S is not None else 0.0)
    f *= max(data0, 1.0) / max(float(est0.sum()), 1e-9) * support
    total, done = iterations * len(subs), 0
    for _ in range(iterations):
        for k, sv in enumerate(subs):
            if cancel is not None and cancel():
                raise InterruptedError
            est = system.forward(f, sv) * w[sv][:, None, None]
            if S is not None:
                est = est + S[sv]
            ratio = P[sv] / np.maximum(est, 1e-4)
            bp = system.back(ratio * w[sv][:, None, None], sv)
            f *= bp / np.maximum(sens[k], 1e-6 * sens[k].max())
            f *= support
            done += 1
            if progress is not None:
                progress(done, total)
    spec = postfilter if postfilter is not None else cfg.filter_spec()
    return flt.apply(f, spec, system.dx)


# ====================================================================== evaluation


@dataclass
class EvalSettings:
    budget: float                    # mean dwell as a fraction of the acquired dwell
    p_min: float
    p_max: float                     # <= 0.5 for independent pairs
    n_pairs: int = 5
    seed: int = 12345
    pilot: float = 0.0               # 0 = designs from the full-data reference ("oracle"); else pilot fraction
    voi_frac: float = 0.4            # target = this fraction of the max (reference, or pilot when designing)
    gamma: float = 0.5
    keep: int = 24
    methods: tuple = ("uniform", "proportional", "crb_optimal", "sparse_even", "sparse_greedy")
    n_sectors: int = 4
    shell_mm: float = 10.0
    resolved: bool = True            # target split into parts (see regions)
    noise_free_check: bool = True    # also reconstruct the noise-free scaled data of every design (systematic bias)


METHOD_LABELS = {"uniform": "Uniform", "proportional": "Proportional to information", "crb_optimal": "CRB-optimal",
                 "sparse_even": "Fewer stops, evenly spaced", "sparse_greedy": "Fewer stops, chosen by information"}


def make_design(method: str, info: ViewInfo, st: EvalSettings, base: float = 0.0) -> Design:
    """Design with mean dwell st.budget.  `base` is dwell already spent at every stop (a pilot scan): every stop keeps
    at least `base`, and the sparse designs place the rest of the budget on their chosen stops."""
    n = info.n_stops
    lo = max(st.p_min, base)
    if method == "uniform":
        return design_uniform(n, st.budget)
    if method == "proportional":
        return design_proportional(info, st.budget, lo, st.p_max, st.gamma)
    if method == "crb_optimal":
        return design_crb(info, st.budget, lo, st.p_max)
    if method in ("sparse_even", "sparse_greedy"):
        if method == "sparse_even":
            d = design_sparse_even(n, st.keep, st.budget - base, st.p_max - base)
        else:
            d = design_sparse_greedy(info, st.keep, st.budget - base, st.p_max - base)
        d.p = d.p + base
        if base > 0:
            d.name += " + pilot"
        return d
    raise ValueError(method)


def evaluate(system: ReconSystem, ps: ProjectionSet, ref: np.ndarray, voi: np.ndarray, info_ref: ViewInfo,
             st: EvalSettings, progress=None, cancel=None, log=None) -> dict:
    """Reconstruct n_pairs independent pairs per design and measure the VOI total against the full-data reference.

    Returns {"designs": [...summary dicts...], "rows": [...per realization...]}.
    """
    log = log or (lambda m: None)
    if st.p_max > 0.5 + 1e-9:
        raise ValueError("maximum dwell must be <= 0.5 of the acquired dwell so that pairs of independent scans exist")
    if st.pilot > 0 and st.pilot > st.budget:
        raise ValueError("the pilot fraction cannot exceed the budget")
    sv = stop_of_view(system)
    ns = n_stops(system)
    ref_total = float(ref[voi].sum())
    methods = list(st.methods)
    oracle = {m: make_design(m, info_ref, st) for m in methods} if st.pilot <= 0 else {}
    nf_designs = oracle or {m: make_design(m, info_ref, st, base=st.pilot) for m in methods}
    n_steps = st.n_pairs * (2 * len(methods) + (2 if st.pilot > 0 else 0)) + (len(methods) if st.noise_free_check else 0)
    step = 0

    def tick(msg):
        nonlocal step
        step += 1
        if cancel is not None and cancel():
            raise InterruptedError
        if progress is not None:
            progress(step, n_steps, msg)

    rows: list[dict] = []
    p_acc = {m: np.zeros(ns) for m in methods}
    nf_bias: dict[str, float] = {}
    if st.noise_free_check:
        for m in methods:
            d = nf_designs[m]
            log(f"{d.name}: noise-free check")
            expected = (ps.counts * frame_fractions(ps, d.p)[:, None, None]).astype(np.float32)
            vol = osem_weighted(system, expected, d.p[sv], cancel=cancel)
            nf_bias[m] = 100.0 * (float(vol[voi].sum()) / ref_total - 1.0)
            tick(f"{d.name} noise-free")
    for i in range(st.n_pairs):
        base = DisjointSampler(ps.counts)
        pilots, pilot_designs = [None, None], [dict(), dict()]
        if st.pilot > 0:
            for m_ in range(2):
                pil = base.draw(frame_fractions(ps, np.full(ns, st.pilot)), rng_for(st.seed, i, m_, "pilot"))
                pilots[m_] = pil
                log(f"pair {i + 1}: pilot {m_ + 1} reconstruction + information")
                rec = osem_weighted(system, pil, np.full(system.n_views, st.pilot, np.float32), cancel=cancel)
                tgt = target_from_threshold(rec, st.voi_frac)
                S = system.scatter_estimate(pil)
                info_p = compute_info(system, ps, pil, rec, tgt, st.n_sectors, st.shell_mm,
                                      scatter=None if S is None else S / st.pilot, resolved=st.resolved, cancel=cancel)
                for m in methods:
                    try:
                        pilot_designs[m_][m] = make_design(m, info_p, st, base=st.pilot)
                    except ValueError as exc:
                        raise ValueError(f"{m}: {exc}") from exc
                tick(f"pair {i + 1} pilot {m_ + 1}")
        for m in methods:
            totals = []
            pool = base.copy()
            for m_ in range(2):
                d = pilot_designs[m_][m] if st.pilot > 0 else oracle[m]
                add = d.p - (st.pilot if st.pilot > 0 else 0.0)
                data = pool.draw(frame_fractions(ps, np.maximum(add, 0.0)), rng_for(st.seed, i, m_, m))
                if pilots[m_] is not None:
                    data = data + pilots[m_]
                log(f"{d.name}: pair {i + 1}, scan {m_ + 1}")
                vol = osem_weighted(system, data, d.p[sv], cancel=cancel)
                tot = float(vol[voi].sum())
                r = vol[voi]
                rr = ref[voi]
                nrmse = 100.0 * float(np.sqrt(((r - rr) ** 2).mean()) / max(np.sqrt((rr ** 2).mean()), 1e-12))
                totals.append(tot)
                p_acc[m] += d.p / (2 * st.n_pairs)
                rows.append({"design": d.name, "method": m, "pair": i + 1, "scan": m_ + 1, "voi_total": tot,
                             "rel_pct": 100.0 * (tot / ref_total - 1.0), "nrmse_pct": nrmse,
                             "crb_pct_oracle_info": info_ref.crb_pct(d.p)})
                tick(f"{d.name} pair {i + 1} scan {m_ + 1}")
    out = []
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        nan = float("nan")
        bias = sd = nrmse = nan
        if rs:
            x = np.array([r["voi_total"] for r in rs]).reshape(st.n_pairs, 2)
            bias = float(100.0 * (x.mean() / ref_total - 1.0))
            sd = 100.0 * math.sqrt(float(np.mean((x[:, 0] - x[:, 1]) ** 2) / 2.0)) / ref_total
            nrmse = float(np.mean([r["nrmse_pct"] for r in rs]))
        p_mean = p_acc[m] if rs else nf_designs[m].p
        out.append({"method": m, "design": rs[0]["design"] if rs else nf_designs[m].name, "n_scans": len(rs),
                    "bias_pct": bias, "sd_pct": sd, "total_error_pct": math.sqrt(bias ** 2 + sd ** 2),
                    "noise_free_bias_pct": nf_bias.get(m, nan), "nrmse_pct": nrmse,
                    "crb_pct": info_ref.crb_pct(p_mean), "p_mean": p_mean})
    return {"designs": out, "rows": rows, "ref_total": ref_total}


# ====================================================================== angle selections (which stops, no thinning)
#
# A selection is a set of gantry stops that are used at their full acquired dwell; the other stops are left out, as if
# the camera had skipped them.  Nothing is thinned: the question is only which angles are needed.


@dataclass
class Selection:
    name: str
    stops: np.ndarray                # sorted 0-based stop indices that are used
    kind: str                        # all / even / top_info / bound / bound_gap / arc / random / blocks / leave_out / custom
    note: str = ""

    @property
    def key(self) -> tuple:
        return tuple(int(s) for s in self.stops)


KIND_LABELS = {"all": "All stops", "even": "Evenly spaced", "top_info": "Highest information", "bound": "Lowest bound",
               "bound_gap": "Lowest bound, limited gaps", "arc": "One arc (most informative)", "random": "Random",
               "blocks": "Repeating keep/skip", "leave_out": "One block left out", "custom": "Custom",
               "suggested": "Suggested"}


def parse_stops(text: str, n: int) -> np.ndarray:
    """'1-7, 11-20, 31-48' or '1-47:2' (1-based, inclusive, optional step) -> sorted 0-based indices."""
    out: set[int] = set()
    for tok in text.replace(";", ",").replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        step, body = 1, tok
        try:
            if ":" in body:
                body, s = body.split(":", 1)
                step = int(s)
            if "-" in body:
                a, b = (int(x) for x in body.split("-", 1))
            else:
                a = b = int(body)
        except ValueError:
            raise ValueError(f"'{tok}' is not a stop number or a range such as 3-9 or 1-48:2") from None
        if step < 1 or a < 1 or b > n or a > b:
            raise ValueError(f"'{tok}' is outside stops 1-{n}")
        out.update(range(a - 1, b, step))
    if not out:
        raise ValueError("no stops given")
    return np.array(sorted(out), dtype=int)


def format_stops(stops) -> str:
    """Inverse of parse_stops: runs as 'a-b', a constant step > 1 as 'a-b:step'."""
    s = [int(x) + 1 for x in np.sort(np.asarray(stops, int))]
    if not s:
        return ""
    if len(s) >= 3:
        d = set(np.diff(s).tolist())
        if len(d) == 1 and next(iter(d)) > 1:
            return f"{s[0]}-{s[-1]}:{next(iter(d))}"
    runs, a, prev = [], s[0], s[0]
    for x in s[1:] + [None]:
        if x is None or x != prev + 1:
            runs.append(f"{a}-{prev}" if prev > a else f"{a}")
            a = x
        prev = x
    return ", ".join(runs)


def largest_gap(stops, n: int, circular: bool = True) -> int:
    """Longest run of consecutive stops that are left out."""
    s = np.sort(np.asarray(stops, int))
    if len(s) == 0:
        return n
    g = int((np.diff(s) - 1).max()) if len(s) > 1 else 0
    if circular:
        return max(g, int(s[0] + n - s[-1] - 1))
    return max(g, int(s[0]), int(n - 1 - s[-1]))


def angle_step_deg(angle_deg: np.ndarray) -> float:
    d = np.abs(np.diff(np.asarray(angle_deg, float)[:, 0]))
    d = np.minimum(d, 360.0 - d)
    return float(np.median(d)) if len(d) else 0.0


def stops_circular(angle_deg: np.ndarray) -> bool:
    """True if the last stop is angularly next to the first (the heads together, or each head, cover 360 degrees)."""
    n, nd = np.asarray(angle_deg).shape
    step = angle_step_deg(angle_deg)
    return step > 0 and (abs(n * step - 360.0) < 1.5 * step or abs(n * step * nd - 360.0) < 1.5 * step)


def select_all(n: int) -> Selection:
    return Selection("All stops", np.arange(n), "all", "the full acquisition")


def select_even(n: int, keep: int) -> Selection:
    idx = np.unique(np.floor(np.arange(keep) * n / keep).astype(int))
    return Selection(f"{len(idx)} evenly spaced", idx, "even", "as evenly spaced as the stop grid allows")


def select_top_info(info: ViewInfo, keep: int) -> Selection:
    idx = np.sort(np.argsort(-info.target_info_stop(), kind="stable")[:keep])
    return Selection(f"{keep} highest information", idx, "top_info", "the stops with the most target information")


def _eliminate(info: ViewInfo, keep: int, max_gap: int | None = None, circular: bool = True) -> np.ndarray | None:
    """Backward elimination on the bound: drop the stop whose loss raises it least, optionally limiting gaps."""
    n = info.n_stops
    active = list(range(n))
    while len(active) > keep:
        best, best_val = None, float("inf")
        for s in active:
            rest = [a for a in active if a != s]
            if max_gap is not None and largest_gap(rest, n, circular) > max_gap:
                continue
            w = np.zeros(n)
            w[rest] = 1.0
            val = info.crb_pct(w)
            if best is None or val < best_val:
                best, best_val = s, val
        if best is None:
            return None
        active.remove(best)
    return np.array(active, dtype=int)


def select_bound(info: ViewInfo, keep: int) -> Selection:
    return Selection(f"{keep} lowest bound", _eliminate(info, keep), "bound",
                     "stops kept by backward elimination on the Cramer-Rao bound")


def select_bound_gap(info: ViewInfo, keep: int, extra: int = 1, circular: bool = True) -> Selection:
    """As select_bound, but no run of skipped stops may be longer than even spacing would give plus `extra`."""
    n = info.n_stops
    for g in range(max(math.ceil(n / keep) - 1 + extra, 0), n):
        idx = _eliminate(info, keep, g, circular)
        if idx is not None:
            return Selection(f"{keep} lowest bound, gaps <= {g}", idx, "bound_gap",
                             f"backward elimination on the bound, never more than {g} consecutive stops skipped")
    raise ValueError("no selection found")


def select_arc(info: ViewInfo, keep: int, circular: bool = True) -> Selection:
    ts = info.target_info_stop()
    n = len(ts)
    starts = range(n) if circular else range(n - keep + 1)
    best = max(starts, key=lambda s: float(ts[np.arange(s, s + keep) % n].sum()))
    idx = np.sort(np.arange(best, best + keep) % n)
    return Selection(f"{keep} in one arc", idx, "arc", "consecutive stops with the most target information")


def select_blocks(n: int, keep_run: int, skip_run: int) -> Selection:
    i = np.arange(n)
    idx = i[(i % (keep_run + skip_run)) < keep_run]
    return Selection(f"keep {keep_run} / skip {skip_run}", idx, "blocks", "repeating pattern from stop 1")


def select_leave_out(n: int, block: int) -> list[Selection]:
    out = []
    for a in range(0, n, block):
        b = min(a + block, n)
        idx = np.r_[np.arange(0, a), np.arange(b, n)]
        out.append(Selection(f"without {a + 1}-{b}" if b - a > 1 else f"without {a + 1}", idx, "leave_out",
                             "every stop except this block"))
    return out


@dataclass
class SelectionSpec:
    keeps: tuple = (24,)             # numbers of stops for the rules below
    even: bool = True
    top_info: bool = True
    bound: bool = True
    bound_gap: bool = True
    gap_extra: int = 1
    arc: bool = False
    n_random: int = 0
    blocks: tuple | None = None      # (keep_run, skip_run)
    leave_out: int = 0               # block size; 0 = off
    custom: tuple = ()               # ((name or "", stops array), ...)
    extra: tuple = ()                # ready-made Selection objects (e.g. suggested by angle_suggest)
    seed: int = 12345


def build_selections(info: ViewInfo, spec: SelectionSpec, circular: bool | None = None,
                     cache: dict | None = None) -> list[Selection]:
    """All stops first, then the requested selections; selections with identical stops are listed once.

    cache: optional dict that keeps the (slower) bound-based selections of this `info` between calls.
    """
    n = info.n_stops
    if circular is None:
        circular = stops_circular(info.angle_deg)

    def memo(key, fn):
        if cache is None:
            return fn()
        if key not in cache:
            cache[key] = fn()
        c = cache[key]
        return Selection(c.name, c.stops.copy(), c.kind, c.note)
    sels = [select_all(n)]
    for keep in spec.keeps:
        if not 1 <= keep < n:
            continue
        if spec.even:
            sels.append(select_even(n, keep))
        if spec.top_info:
            sels.append(select_top_info(info, keep))
        if spec.bound:
            sels.append(memo(("bound", keep), lambda: select_bound(info, keep)))
        if spec.bound_gap:
            sels.append(memo(("bound_gap", keep, spec.gap_extra, circular),
                             lambda: select_bound_gap(info, keep, spec.gap_extra, circular)))
        if spec.arc:
            sels.append(select_arc(info, keep, circular))
        for j in range(spec.n_random):
            idx = np.sort(rng_for(spec.seed, "random", keep, j).choice(n, keep, replace=False))
            sels.append(Selection(f"{keep} random #{j + 1}", idx, "random", "random stops (baseline)"))
    if spec.blocks:
        sels.append(select_blocks(n, *spec.blocks))
    if spec.leave_out > 0:
        sels.extend(select_leave_out(n, spec.leave_out))
    for name, stops in spec.custom:
        stops = np.asarray(stops, int)
        sels.append(Selection(name or f"custom {format_stops(stops)}", stops, "custom", "entered by hand"))
    sels.extend(Selection(e.name, np.asarray(e.stops, int), e.kind, e.note) for e in spec.extra)
    out, seen = [], {}
    for s in sels:
        if s.key in seen:
            first = seen[s.key]
            if s.name not in first.note:
                first.note += f"; same stops as '{s.name}'"
            continue
        seen[s.key] = s
        out.append(s)
    return out


def thinned_scan(ps: ProjectionSet, dwell: float, seed: int) -> np.ndarray:
    """The scan as it would be at `dwell` times the acquired dwell per stop: a binomial share of every count.

    Thinning Poisson counts gives Poisson counts of the shorter scan exactly.  The draw depends only on the seed, the
    dwell and the file, so the single-bed and whole-body reconstructions of a bed use the same shorter scan.
    """
    if dwell >= 1.0 - 1e-9:
        return ps.counts
    rng = rng_for(seed, "dwell", round(float(dwell), 6), ps.key)
    return DisjointSampler(ps.counts).draw(np.full(ps.counts.shape[0], float(dwell)), rng)


def image_metrics(vol: np.ndarray, ref: np.ndarray, voi: np.ndarray, voi_frac: float) -> dict:
    """How a reconstruction differs from the reference: VOI total, peak, voxel pattern, whole image."""
    r, rr = vol[voi], ref[voi]
    rt = float(rr.sum())
    own = target_from_threshold(vol, voi_frac)
    return {"voi_pct": 100.0 * (float(r.sum()) / rt - 1.0),
            "peak_pct": 100.0 * (float(r.max()) / float(rr.max()) - 1.0),
            "voi_nrmse_pct": 100.0 * float(np.sqrt(((r - rr) ** 2).mean()) / max(np.sqrt((rr ** 2).mean()), 1e-12)),
            "image_rms_pct": 100.0 * float(np.sqrt(((vol - ref) ** 2).sum() / max(float((ref ** 2).sum()), 1e-12))),
            "rethresh_pct": 100.0 * (float(vol[own].sum()) / rt - 1.0)}


def evaluate_selections(system: ReconSystem, ps: ProjectionSet, ref: np.ndarray, voi: np.ndarray, info: ViewInfo,
                        selections: list[Selection], noise_free: bool = True, n_pairs: int = 0, seed: int = 12345,
                        voi_frac: float = 0.4, keep_volumes: bool = True, progress=None, cancel=None, log=None,
                        dwell: float = 1.0, nf_have=()) -> dict:
    """Reconstruct from each selection of stops and compare with the full acquisition.

    measured      the acquired data of the selected stops, compared with `ref` (all stops, full dwell, same data).  The
                  difference is what leaving the other stops out does to this scan (sampling + fewer counts).
    dwell         fraction of the acquired dwell to use at each selected stop.  Below 1 the data are thinned once
                  (binomial, see thinned_scan) and every selection takes its stops from that one shorter scan, so
                  selections differ only by their stops; the comparison is still with `ref` at the full dwell.
    nf_have       stop tuples whose noise-free result is already known (it does not depend on the dwell): skipped.
    noise_free    data = forward projection of `ref` (+ scatter), exactly consistent with the model, reconstructed from
                  all stops and from the selection: the effect of the angular sampling alone.
    n_pairs > 0   two independent scans are drawn from the data, each at `dwell` (at most half the acquired dwell, so
                  that two fit); every selection and the full set are reconstructed from both.  Gives the noise (SD)
                  of each selection at that dwell ("pair_dwell" in the results) and the paired difference from all
                  stops in the same scan.

    Returns {"results": [dict per selection, in order], "all_half": {...} | None, "rows": [per half-scan]}.
    """
    log = log or (lambda m: None)
    sv = stop_of_view(system)
    ns = n_stops(system)
    ones = np.ones(system.n_views, np.float32)
    ref_total = float(ref[voi].sum())
    todo = [s for s in selections if s.kind != "all"]
    cost = [len(s.stops) / ns for s in todo]
    dwell = float(min(max(dwell, 0.0), 1.0))
    if dwell <= 0:
        raise ValueError("the dwell per stop must be above zero")
    pair_p = min(dwell, 0.5)
    nf_have = set(nf_have)
    nf_todo = [(s, c) for s, c in zip(todo, cost) if s.key not in nf_have] if noise_free else []
    full = {s.key for s in todo if len(s.stops) == ns}          # "all stops" at this dwell: its pairs are the baseline
    total = (sum(cost) + sum(c for _, c in nf_todo) + (1 if nf_todo else 0)
             + 2 * n_pairs * (1 + sum(c for s, c in zip(todo, cost) if s.key not in full)))
    done = 0.0

    def tick(c, msg):
        nonlocal done
        done += c
        if cancel is not None and cancel():
            raise InterruptedError
        if progress is not None:
            progress(int(round(100 * done)), int(round(100 * total)), msg)

    def weights(s: Selection, dwell: float = 1.0) -> np.ndarray:
        m = np.zeros(ns, np.float32)
        m[s.stops] = dwell
        return m[sv]

    P_full, S_full = system.projections(ps.counts), system.scatter_estimate(ps.counts)
    if dwell < 1.0 - 1e-9:
        data = thinned_scan(ps, dwell, seed)
        P, S = system.projections(data), system.scatter_estimate(data)
    else:
        P, S = P_full, S_full
    res: dict[tuple, dict] = {}
    for s, c in zip(todo, cost):
        log(f"{s.name}: measured data")
        vol = osem_weighted(system, None, weights(s, dwell), P=P, S=S, cancel=cancel)
        m = np.zeros(ns)
        m[s.stops] = 1.0
        res[s.key] = {**image_metrics(vol, ref, voi, voi_frac), "bound_pct": info.crb_pct(m)}
        if keep_volumes:
            res[s.key]["vol"] = vol
        tick(c, s.name)
    if nf_todo:
        log("Noise-free data: all stops")
        S = S_full
        P_nf = system.forward(ref)
        if S is not None:
            P_nf = P_nf + S
        all_nf = osem_weighted(system, None, ones, P=P_nf, S=S, cancel=cancel)
        tick(1, "noise-free, all stops")
        for s, c in nf_todo:
            log(f"{s.name}: noise-free data")
            vol = osem_weighted(system, None, weights(s), P=P_nf, S=S, cancel=cancel)
            mm = image_metrics(vol, all_nf, voi, voi_frac)
            res[s.key].update({"nf_voi_pct": mm["voi_pct"], "nf_peak_pct": mm["peak_pct"],
                               "nf_voi_nrmse_pct": mm["voi_nrmse_pct"], "nf_image_rms_pct": mm["image_rms_pct"]})
            tick(c, f"{s.name} noise-free")
    rows: list[dict] = []
    all_half = None
    if n_pairs > 0:
        half = np.full(ps.counts.shape[0], pair_p)
        tot = {s.key: np.zeros((n_pairs, 2)) for s in todo}
        tot_all = np.zeros((n_pairs, 2))
        for i in range(n_pairs):
            samp = DisjointSampler(ps.counts)
            for j in range(2):
                data = samp.draw(half, rng_for(seed, i, j, "half"))
                Ph, Sh = system.projections(data), system.scatter_estimate(data)
                log(f"pair {i + 1}, half {j + 1}: all stops")
                va = osem_weighted(system, None, pair_p * ones, P=Ph, S=Sh, cancel=cancel)
                tot_all[i, j] = float(va[voi].sum())
                rows.append({"selection": "All stops", "pair": i + 1, "half": j + 1, "voi_total": tot_all[i, j],
                             "rel_pct": 100.0 * (tot_all[i, j] / ref_total - 1.0)})
                tick(1, f"pair {i + 1} half {j + 1}: all stops")
                for s, c in zip(todo, cost):
                    if s.key in full:                           # the same reconstruction as "all stops" above
                        tot[s.key][i, j] = tot_all[i, j]
                    else:
                        log(f"pair {i + 1}, half {j + 1}: {s.name}")
                        v = osem_weighted(system, None, weights(s, pair_p), P=Ph, S=Sh, cancel=cancel)
                        tot[s.key][i, j] = float(v[voi].sum())
                    rows.append({"selection": s.name, "pair": i + 1, "half": j + 1, "voi_total": tot[s.key][i, j],
                                 "rel_pct": 100.0 * (tot[s.key][i, j] / ref_total - 1.0)})
                    if s.key not in full:
                        tick(c, f"pair {i + 1} half {j + 1}: {s.name}")

        def stats(x):
            return (100.0 * (float(x.mean()) / ref_total - 1.0),
                    100.0 * math.sqrt(float(np.mean((x[:, 0] - x[:, 1]) ** 2) / 2.0)) / ref_total)

        b, sd = stats(tot_all)
        all_half = {"half_bias_pct": b, "half_sd_pct": sd, "n_pairs": n_pairs, "pair_dwell": pair_p}
        for s in todo:
            b, sd = stats(tot[s.key])
            d = 100.0 * (tot[s.key] - tot_all).ravel() / ref_total
            res[s.key].update({"half_bias_pct": b, "half_sd_pct": sd, "half_paired_pct": float(d.mean()),
                               "half_paired_se_pct": float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan"),
                               "n_pairs": n_pairs, "pair_dwell": pair_p})
    out = []
    for s in selections:
        r = {"name": s.name, "kind": s.kind, "stops": np.asarray(s.stops, int), "n": len(s.stops), "note": s.note}
        if s.kind == "all":
            r.update({"voi_pct": 0.0, "peak_pct": 0.0, "voi_nrmse_pct": 0.0, "image_rms_pct": 0.0, "rethresh_pct": 0.0,
                      "bound_pct": info.crb_pct(np.ones(ns))})
            if noise_free:
                r.update({"nf_voi_pct": 0.0, "nf_peak_pct": 0.0, "nf_voi_nrmse_pct": 0.0, "nf_image_rms_pct": 0.0})
            if all_half:
                r.update({**all_half, "half_paired_pct": 0.0, "half_paired_se_pct": 0.0})
            if keep_volumes:
                r["vol"] = ref
        else:
            r.update(res[s.key])
        out.append(r)
    return {"results": out, "all_half": all_half, "rows": rows, "ref_total": ref_total, "dwell": dwell}


# ---------------------------------------------------------------------- volume export
def export_volumes(folder: str | Path, ps: ProjectionSet, items: list[dict], *, rows: tuple[int, int],
                   center_xy: tuple[float, float], cfg=None, dwell_s: float | None = None, n_stops_total: int | None = None,
                   z_shift: float = 0.0, dicom: bool = True, numpy: bool = False, stamp: str = "",
                   position_note: str = "", align=None, title: str | None = None, rows_text: str | None = None,
                   prefix: str = "") -> list[dict]:
    """Write reconstructed volumes of chosen selections to `folder`, with an index CSV.

    items   dicts with "name", "stops" (0-based) and "vol" (nz, ny, nx); other keys ("kind", "voi_pct", ...) go to the
            index when present.  "dwell_s" (seconds per stop of that volume, default `dwell_s`) and "acquired_s" (the
            acquired dwell it was thinned from) are noted in the image comment.
    DICOM   one multi-frame NM reconstruction per volume (see spect_io.build_recon_dataset), all with the same pixel
            scale so they stay comparable.  Values are counts per view per voxel, the units of the reconstruction: a
            selection of fewer stops is on the same scale as all stops.
    NumPy   float32 (nz, ny, nx) exactly as held by the tool: slice i is detector row rows[0] + i (descending z).
    align   a spect_io.ReconAlignment: place the DICOM volumes as the scanner's own reconstruction is placed (its
            SPECT/CT alignment) instead of on `center_xy` without tilt.
    title, rows_text, prefix   for volumes that are not one bed (wholebody.py): series title instead of the bed's name,
            a description of the slices instead of "detector rows a-b", and a file-name prefix.  `ps` and `rows` then
            only fix the position: the volume's slice i is at the z of detector row rows[0] + i of `ps`.  An item's
            "comment" text, if any, is added to its image comment.
    Returns the index rows.
    """
    if not (dicom or numpy):
        raise ValueError("choose at least one file format")
    items = [it for it in items if it.get("vol") is not None]
    if not items:
        raise ValueError("no reconstructed volumes to save")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    slope = recon_slope([it["vol"] for it in items])
    recon_note, corrected, kernel = "", ("UNIF",), ()
    if cfg is not None:
        f = cfg.filter_spec()
        gauss = f.kind == "gaussian"
        corr = [c for c, on in (("CT attenuation", cfg.attenuation), (f"DEW scatter (k = {cfg.scatter_k:g})", cfg.scatter),
                                ("resolution recovery", cfg.psf)) if on]
        recon_note = (f"OSEM {cfg.iterations} iterations x {cfg.subsets} subsets, "
                      + (f"{f.fwhm_mm:g} mm Gaussian" if gauss else f"{f.kind} post-filter")
                      + ("; " + ", ".join(corr) if corr else "; no corrections") + ".")
        corrected += tuple(c for c, on in (("ATTN", cfg.attenuation), ("SCAT", cfg.scatter)) if on)
        kernel = (f"OSEM,{cfg.iterations}i,{cfg.subsets}s",) + ((f"Gauss,{f.fwhm_mm:.2f}mm",) if gauss else ())
    if align is not None:
        position = f"as the scanner reconstruction '{align.label()}'"
        position_note = f"Position and orientation taken from the scanner reconstruction '{align.label()}'."
    else:
        position = "rotation axis on the CT centre, no tilt" if not position_note else "from the table height (no CT)"
    index, used = [], set()
    for i, it in enumerate(items):
        stops = np.asarray(it["stops"], int)
        base = re.sub(r"[^A-Za-z0-9]+", "_", str(it["name"])).strip("_") or "selection"
        base = f"{prefix}{i + 1:02d}_{base}"[:60]
        while base in used:
            base += "_"
        used.add(base)
        row = {"selection": it["name"], "rule": it.get("kind", ""), "n_stops": len(stops), "stops": format_stops(stops),
               "seconds_per_stop": it.get("dwell_s", dwell_s) or "",
               "voi_total_pct_vs_all_stops": it.get("voi_pct", ""), "dicom_file": "", "numpy_file": "",
               "units": "counts per view per voxel", "dicom_scale": slope if dicom else "",
               "rows": rows_text or f"{rows[0]}-{rows[1]}", "voxel_mm": float(ps.header.PixelSpacing[0]),
               "dicom_position": position if dicom else ""}
        if dicom:
            used_txt = f"{len(stops)}" + (f" of {n_stops_total}" if n_stops_total else "") + " gantry stops"
            t_stop, t_acq = it.get("dwell_s", dwell_s), it.get("acquired_s")
            thin = (f" (counts thinned from the acquired {t_acq:.2f} s; values are scaled to the acquired dwell, so "
                    f"they compare directly with the full scan)" if t_stop and t_acq and t_stop < t_acq - 1e-6 else "")
            comment = (f"Stops used (numbered from 1): {format_stops(stops)}; {used_txt}"
                       + (f" at {t_stop:.2f} s per stop{thin}" if t_stop else "")
                       + f"; {rows_text or f'detector rows {rows[0]}-{rows[1]}'}. "
                       + recon_note + (" " + it["comment"] if it.get("comment") else "")
                       + (" " + position_note if position_note else ""))
            ds = build_recon_dataset(ps, it["vol"], rows=rows, center_xy=center_xy, z_shift=z_shift, slope=slope,
                                     description=f"{(title or ps.name)[:38]} [{it['name']}]", comment=comment,
                                     series_number=2000 + i, corrected=corrected, kernel=kernel,
                                     window=cfg.photopeak_window if cfg is not None else 0,
                                     align=align,
                                     uid_salt=(tuple(int(x) for x in stops), stamp))
            write_dataset(ds, folder / f"{base}.dcm")
            row["dicom_file"] = f"{base}.dcm"
        if numpy:
            np.save(folder / f"{base}.npy", np.asarray(it["vol"], np.float32))
            row["numpy_file"] = f"{base}.npy"
        index.append(row)
    with open(folder / "volumes_index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0].keys()))
        w.writeheader()
        w.writerows(index)
    return index
