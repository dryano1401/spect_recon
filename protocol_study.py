"""Batch protocol study: a mix of acquisition times and numbers of gantry stops against the full acquisition.

Every *protocol* is a number of evenly spaced gantry stops (or a custom set) and a dwell time per stop.  Its data are
made from the acquired scan: the stops that are not used are dropped, and a shorter dwell is a binomial share of every
count (exact for Poisson data).  All loaded beds are reconstructed and joined into one whole-body volume, several times
with independent draws, and compared with the *reference*: all stops at the full acquired dwell.

Regions are defined once, on the smoothed reference image, so that every protocol is measured in the same voxels:

  whole image, active region (above a small share of the maximum), each bed,
  intensity bands (share of the reference maximum; the low bands are the low-count part of the image),
  VOIs grown round the local maxima of the reference (hot spots of very different count levels).

Statistics (see analysis.py): the draws all come from the same measured data, so their spread under-reports the noise of
an independent scan by sqrt(1 - p), p = dwell / acquired dwell.  `sd_corr_pct` is the spread divided by that.  The mean
over the draws against the reference is the bias the shorter protocol adds (low-count bias of OSEM and the scatter
subtraction, and the effect of fewer angles); the noise of the reference itself cannot be removed.

Data sources (StudyConfig.sources).  "measured" is the above.  Two more go beyond the counts of one acquired stop, both
made from the acquired projections alone (simcounts.py):

  "combined"   the counts of neighbouring stops are added onto fewer stops (24 stops with up to twice the dwell, ...),
               real counts only, with the change of the projection between the neighbouring angles corrected from
               the smoothed projections.  Compared with the same reference.
  "simulated"  Poisson draws from the smoothed projections at any dwell, also above the acquired one.  The draws are
               independent, so their spread needs no correction.  They are compared with the *simulated reference*,
               the reconstruction of the smoothed projections themselves (all stops, acquired dwell, no noise added),
               which is the object those draws are scans of; how it differs from the measured reference is reported.

With `overlap_check` both are also run where measured data exist, and the three are put side by side ("checks").

Outline check (StudyConfig.outline_check).  Tests a way of working with a short scan alone: look for the lesions on the
*augmented* image of the short scan (its projections smoothed, then reconstructed: cleaner, but its numbers are not to
be trusted) and take the numbers from the short scan's own reconstruction inside the VOIs drawn there.  For every draw
of every measured protocol the hot-spot VOIs are drawn anew on the augmented image, and for comparison on the short
scan's own image, by the rule used on the reference; each reference VOI is paired with the drawn VOI that overlaps it
most, and the total of the short scan inside the drawn VOI is compared with the reference total of the reference VOI.

Nothing that identifies a patient is written: no names, IDs, dates or file paths, only series descriptions and
acquisition parameters.  The one exception is asked for explicitly: `save_dicom` writes the volumes as DICOM into
volumes_dicom/, and DICOM files carry the header of the scan they come from.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import angle_info as ai
import projstats as pst
import simcounts as sim
import wholebody as wb
from recon import ReconConfig
from spect_io import ProjectionSet, rotation_axis_xy

FWHM2SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
FULL_DWELL = 0.995          # a dwell within 0.5 % of the acquired one is the acquired one (8 s against 8.001 s)
MAX_PER_RUN = 12             # whole-body volumes held in memory at once (about 30 MB each)
SOURCES = ("measured", "combined", "simulated")


@dataclass
class StudyConfig:
    dwell_s: tuple = (4.0, 2.0, 1.0)         # seconds per stop to test
    stops: tuple = (48, 24)                  # numbers of evenly spaced stops to test
    pairs: tuple | None = None               # ((dwell_s, n_stops), ...): only these combinations, not the full grid
    custom: tuple = ()                       # ((name, "1-7, 11-20, 31-48"), ...): own stop sets, run at every dwell_s
    realizations: int = 5                    # independent draws per protocol (protocols at the full dwell have one)
    seed: int = 12345
    region_smooth_mm: float = 10.0           # Gaussian FWHM applied to the reference before regions are defined
    active_pct: float = 1.0                  # active region: smoothed reference >= this % of its maximum
    band_edges_pct: tuple = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    voi_max: int = 12                        # at most this many hot-spot VOIs
    voi_min_peak_pct: float = 2.0            # a hot spot must reach this % of the reference maximum
    voi_peak_frac: float = 0.5               # VOI = connected voxels >= this share of the hot spot's own peak
    voi_radius_mm: float = 40.0              # ... and within this distance of the peak
    voi_min_ml: float = 2.0
    label_file: str = ""                     # optional .npy of integer labels on the whole-body grid: extra VOIs
    tol_bias_pct: float = 5.0                # a VOI is within tolerance when |bias| <= this ...
    tol_sd_pct: float = 10.0                 # ... and the corrected SD <= this
    save_volumes: bool = False               # write the reference and each protocol's first draw as .npy (volumes/)
    organs: bool = False                     # organ VOIs from the RT structure set of the reconstruction context
    save_dicom: bool = False                 # ... and as DICOM for a viewer (volumes_dicom/): these carry the scan's
    #                                          header, so the patient's identity, unlike everything else in the folder
    sources: tuple = ("measured",)           # where the data of a protocol come from: measured / combined / simulated
    overlap_check: bool = True               # run combined and simulated protocols also where measured data exist
    sim_smooth_mm: float = 20.0              # smoothing of the projections (simcounts.smoothed_mean): widest FWHM,
    sim_smooth_min_mm: float = 0.0           # ... finest FWHM (0: the measured counts where one pixel holds enough),
    sim_smooth_stops: float = 0.5            # ... sigma across neighbouring stops,
    sim_knee_counts: float = 25.0            # ... counts a kernel must gather
    combine_correct: bool = True             # correct combined stops for the change between the neighbouring angles
    outline_check: bool = False              # also draw the VOIs on each short scan's augmented and own image

    def to_json(self) -> dict:
        d = asdict(self)
        d["label_file"] = Path(self.label_file).name if self.label_file else ""       # never a path
        return d


@dataclass
class Protocol:
    name: str
    stops: np.ndarray                        # 0-based stops of the reference bed
    dwell_s: float
    dwell_frac: float                        # dwell / acquired dwell
    kind: str = "even"                       # even / custom
    source: str = "measured"                 # measured / combined / simulated
    data_frac: float = 0.0                   # share of the measured counts behind it that each draw holds (0: independent)
    variant: str = ""                        # settings of the source that change its data

    @property
    def key(self) -> str:
        h = hashlib.sha1(np.asarray(self.stops, np.int32).tobytes()).hexdigest()[:8]
        base = f"{len(self.stops)}st_{self.dwell_frac:.6f}_{h}"
        return base if self.source == "measured" else f"{self.source}_{base}_{self.variant}"


@dataclass
class Region:
    name: str
    kind: str                                # whole / active / bed / band / voi
    index: np.ndarray                        # flat voxel indices in the whole-body volume
    info: dict = field(default_factory=dict)


# ====================================================================== protocols
def acquired_dwell_s(ps: ProjectionSet) -> float:
    if not ps.frame_duration_ms:
        raise ValueError(f"{ps.name}: the dwell time is not in the file")
    return ps.frame_duration_ms / 1000.0


def smooth_kw(study: StudyConfig) -> dict:
    """The smoothing of the projections, as keys of a wholebody selection."""
    return {"smooth_mm": float(study.sim_smooth_mm), "smooth_min_mm": float(study.sim_smooth_min_mm),
            "smooth_stops": float(study.sim_smooth_stops), "smooth_knee": float(study.sim_knee_counts)}


def _variant(study: StudyConfig) -> str:
    k = smooth_kw(study)
    return f"f{k['smooth_mm']:g}-{k['smooth_min_mm']:g}_a{k['smooth_stops']:g}_k{k['smooth_knee']:g}"


def protocols_for(study: StudyConfig, t0: float, n: int) -> list[Protocol]:
    """The protocols for a scan of n stops at t0 seconds per stop, longest scan first, the reference left out.

    A (seconds, stops) combination gives one protocol per data source that can make it:
      measured   up to the acquired dwell
      combined   evenly spaced stops that divide n, up to n / stops times the acquired dwell
      simulated  any dwell
    The last two are left out at or below the acquired dwell unless `overlap_check` is set.
    """
    srcs = tuple(dict.fromkeys(study.sources)) or ("measured",)
    bad = [x for x in srcs if x not in SOURCES]
    if bad:
        raise ValueError(f"unknown data source {bad[0]!r}: use {', '.join(SOURCES)}")
    combos = list(study.pairs) if study.pairs else [(t, k) for t in study.dwell_s for k in study.stops]
    var = _variant(study)
    out: dict[str, Protocol] = {}

    def add(name, stops, t, kind):
        if t <= 0:
            raise ValueError(f"{t:g} s per stop is not possible")
        f, m = t / t0, len(stops)
        above = f > 1.005
        for src in srcs:
            if src == "measured":
                if above:
                    if srcs == ("measured",):
                        raise ValueError(f"{t:g} s per stop is not possible: the scan was acquired at {t0:.2f} s per stop")
                    continue
                frac = 1.0 if f >= FULL_DWELL else f
                p = Protocol(name, stops, t, frac, kind, "measured", frac)
                if m == n and frac >= 1.0:
                    continue                                          # the reference itself
            elif not above and not study.overlap_check:
                continue
            elif src == "combined":
                if kind != "even" or m >= n or n % m or np.any(np.diff(stops) != n // m):
                    continue
                fac = n // m
                if f > fac * 1.005:
                    continue
                frac = float(fac) if f >= FULL_DWELL * fac else f
                p = Protocol(f"{name} (combined)", stops, t, frac, kind, "combined", frac / fac,
                             ("corr_" + var) if study.combine_correct else "plain")
            else:
                frac = 1.0 if abs(f - 1.0) <= 1.0 - FULL_DWELL else f
                p = Protocol(f"{name} (simulated)", stops, t, frac, kind, "simulated", 0.0, var)
            out.setdefault(p.key, p)

    for t, k in combos:
        k = int(k)
        if not 2 <= k <= n:
            raise ValueError(f"{k} stops is not possible: the scan has {n} stops")
        sel = ai.select_even(n, k)
        add(f"{len(sel.stops)} stops x {float(t):g} s", sel.stops, float(t), "even")
    for name, text in study.custom:
        stops = ai.parse_stops(text, n)
        if len(stops) < 2:
            raise ValueError(f"custom selection '{name or text}' has fewer than 2 stops")
        for t in study.dwell_s:
            add(f"{name or ai.format_stops(stops)} x {float(t):g} s", stops, float(t), "custom")
    if not out:
        raise ValueError("no protocol to run: every combination is the reference itself or cannot be made from this scan "
                         "by the chosen data sources")
    return sorted(out.values(), key=lambda p: (-len(p.stops) * p.dwell_s, -len(p.stops), SOURCES.index(p.source), p.name))


def build_protocols(study: StudyConfig, ref: ProjectionSet) -> list[Protocol]:
    """The protocols to run, longest scan first.  The reference itself (all stops, full dwell) is not in the list."""
    return protocols_for(study, acquired_dwell_s(ref), ref.n_view)


def n_draws(p: Protocol, study: StudyConfig) -> int:
    """Simulated protocols are always drawn anew; the others have one draw when they use all their measured counts."""
    return 1 if p.source != "simulated" and p.data_frac >= 1.0 else max(int(study.realizations), 1)


def wants_outline(p: Protocol, study: StudyConfig) -> bool:
    return bool(study.outline_check) and p.source == "measured"


def needs_smoothed_reference(protocols: list[Protocol], study: StudyConfig) -> bool:
    return any(p.source == "simulated" or wants_outline(p, study) for p in protocols)


def work_units(protocols: list[Protocol], study: StudyConfig, n_view: int) -> float:
    """Whole-body reconstructions, in units of one all-stops reconstruction (each reference counts as 1)."""
    refs = 1.0 + (1.0 if needs_smoothed_reference(protocols, study) else 0.0)
    return refs + sum(n_draws(p, study) * len(p.stops) / n_view * (2 if wants_outline(p, study) else 1) for p in protocols)


def selection_of(p: Protocol, study: StudyConfig) -> dict:
    """The protocol as a selection of wholebody.reconstruct_wholebody."""
    sel = {"name": p.name, "stops": p.stops, "dwell": p.dwell_frac, "source": p.source}
    if p.source != "measured":
        sel.update(smooth_kw(study), correct=bool(study.combine_correct))
    return sel


# ====================================================================== regions
def define_regions(ref: np.ndarray, voxel_mm: float, plan: wb.WholeBodyPlan, study: StudyConfig,
                   organs: dict | None = None) -> list[Region]:
    """The regions every reconstruction is measured in.  `organs`: {name: mask on the whole-body grid}, organ VOIs
    from an RT structure set (pipeline.ReconContext.organ_masks), added to the automatic hot-spot VOIs."""
    sig = study.region_smooth_mm * FWHM2SIGMA / voxel_mm
    rs = ndi.gaussian_filter(ref.astype(np.float32), sig) if sig > 0 else ref.astype(np.float32)
    gmax = float(rs.max())
    if gmax <= 0:
        raise ValueError("the reference reconstruction is empty")
    ml = (voxel_mm / 10.0) ** 3
    flat = np.arange(ref.size).reshape(ref.shape)
    regions: list[Region] = []

    def add(name, kind, mask, **info):
        idx = flat[mask]
        if idx.size:
            regions.append(Region(name, kind, idx, {"voxels": int(idx.size), "volume_ml": float(idx.size * ml), **info}))

    add("Whole image", "whole", np.ones(ref.shape, bool))
    add(f"Active region (>= {study.active_pct:g} % of max)", "active", rs >= study.active_pct / 100.0 * gmax)
    for b in plan.beds:
        m = np.zeros(ref.shape, bool)
        o = int(round(b.offset))
        m[max(o, 0):min(o + b.n, ref.shape[0])] = True
        add(b.ps.name, "bed", m)
    spans = [(b.ps.name, int(round(b.offset)), int(round(b.offset)) + b.n) for b in plan.beds]

    def bed_of(z: float) -> str:                         # the bed whose slice range has z deepest inside it
        return max(spans, key=lambda sp: min(z - sp[1], sp[2] - 1 - z))[0]

    edges = sorted(float(e) for e in study.band_edges_pct)
    for lo, hi in zip(edges, edges[1:]):
        m = (rs >= lo / 100.0 * gmax) & ((rs < hi / 100.0 * gmax) if hi < 100.0 else True)
        add(f"{lo:g}-{hi:g} % of max", "band", m, lo_pct=lo, hi_pct=hi)

    # hot-spot VOIs round the local maxima, strongest first
    size = max(3, int(round(30.0 / voxel_mm)) | 1)
    peaks = np.argwhere((rs == ndi.maximum_filter(rs, size=size)) & (rs >= study.voi_min_peak_pct / 100.0 * gmax))
    peaks = peaks[np.argsort(-rs[tuple(peaks.T)], kind="stable")]
    taken = np.zeros(ref.shape, bool)
    rad = max(int(math.ceil(study.voi_radius_mm / voxel_mm)), 1)
    k = 0
    for z, y, x in peaks:
        if k >= study.voi_max:
            break
        if taken[z, y, x]:
            continue
        sl = tuple(slice(max(c - rad, 0), min(c + rad + 1, s)) for c, s in zip((z, y, x), ref.shape))
        loc = (z - sl[0].start, y - sl[1].start, x - sl[2].start)
        zz, yy, xx = np.ogrid[sl]
        near = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= rad ** 2
        sub = (rs[sl] >= study.voi_peak_frac * rs[z, y, x]) & near & ~taken[sl]
        lab, _ = ndi.label(sub)
        if lab[loc] == 0:
            continue
        comp = lab == lab[loc]
        if comp.sum() * ml < study.voi_min_ml:
            continue
        m = np.zeros(ref.shape, bool)
        m[sl] = comp
        # isolated: the VOI is everything connected to the peak above the threshold, so its edge is the fall-off of
        # the hot spot itself and not the distance limit or a neighbouring VOI (a piece of a larger uniform object)
        big = tuple(slice(max(c - rad - 2, 0), min(c + rad + 3, s)) for c, s in zip((z, y, x), ref.shape))
        lab2, _ = ndi.label(rs[big] >= study.voi_peak_frac * rs[z, y, x])
        whole_spot = lab2 == lab2[z - big[0].start, y - big[1].start, x - big[2].start]
        taken |= m
        k += 1
        add(f"VOI {k}", "voi", m, peak_pct=100.0 * float(rs[z, y, x]) / gmax, slice=int(z), row=int(y), col=int(x),
            bed=bed_of(float(z)), isolated=bool(int(whole_spot.sum()) == int(comp.sum())))
    if study.label_file:
        lab = np.load(study.label_file)
        if lab.shape != ref.shape:
            raise ValueError(f"label file has shape {lab.shape}, the whole-body volume {ref.shape}")
        for v in np.unique(lab[lab > 0]):
            m = lab == v
            add(f"Label {int(v)}", "voi", m, peak_pct=100.0 * float(rs[m].max()) / gmax,
                bed=bed_of(float(np.argwhere(m)[:, 0].mean())))
    for name, m in (organs or {}).items():
        if m.shape != ref.shape:
            raise ValueError(f"organ mask '{name}' has shape {m.shape}, the whole-body volume {ref.shape}")
        if m.any():
            add(name, "voi", m, peak_pct=100.0 * float(rs[m].max()) / gmax, bed=bed_of(float(np.argwhere(m)[:, 0].mean())),
                organ=True)
    for r in regions:
        v = ref.ravel()[r.index]
        r.info.update(ref_total=float(v.sum(dtype=np.float64)), ref_mean=float(v.mean()), ref_max=float(v.max()))
    return regions


def measure(vol: np.ndarray, ref: np.ndarray, regions: list[Region]) -> dict:
    """Region totals and maxima of one reconstruction, and its voxel agreement with the reference in the active region.

    covs    spread of the voxels inside each region, SD in % of the region mean (noise, uptake pattern and edges)
    diffs   RMS voxel difference from `ref` inside each region, in % of the mean of `ref` there (what the two images do
            not have in common: the noise added by the shorter scan, and any bias)
    """
    v, rv = vol.ravel(), ref.ravel()
    tot = np.array([v[r.index].sum(dtype=np.float64) for r in regions])
    mx = np.array([float(v[r.index].max()) for r in regions])
    covs, diffs = np.full(len(regions), np.nan), np.full(len(regions), np.nan)
    for j, r in enumerate(regions):
        a, b = v[r.index].astype(np.float64), rv[r.index].astype(np.float64)
        if a.mean() > 0:
            covs[j] = 100.0 * a.std() / a.mean()
        if b.mean() > 0:
            diffs[j] = 100.0 * math.sqrt(float(((a - b) ** 2).mean())) / b.mean()
    act = next((r.index for r in regions if r.kind == "active"), regions[0].index)
    a, b = v[act].astype(np.float64), ref.ravel()[act].astype(np.float64)
    nrmse = 100.0 * math.sqrt(float(((a - b) ** 2).mean())) / max(float(b.mean()), 1e-30)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"totals": tot, "maxima": mx, "nrmse_pct": nrmse, "pearson_r": r, "covs": covs, "diffs": diffs}


# ====================================================================== outlines drawn on a short scan
OUTLINE_METHODS = ("augmented", "own")       # the image the VOIs are drawn on: the short scan's augmented / own image
OUTLINE_VERSION = 2                          # part of the cache file names: raise it when the pairing rule changes
OUTLINE_KEYS = ("found", "dice", "voxels", "fast_total", "ref_total", "peak_mm")


def reference_vois(regions: list[Region]) -> list[int]:
    """Indices of the automatic hot-spot VOIs of the reference (VOIs from a label file cannot be drawn anew)."""
    return [j for j, r in enumerate(regions) if r.kind == "voi" and "slice" in r.info]


def outline_vois(vol: np.ndarray, plan: wb.WholeBodyPlan, study: StudyConfig) -> list[Region]:
    """Hot-spot VOIs drawn on `vol` by the rule that draws them on the reference."""
    try:
        return [r for r in define_regions(vol, plan.voxel_mm, plan, replace(study, label_file="")) if r.kind == "voi"]
    except ValueError:                                              # an empty image
        return []


def outline_measure(outlines: list[Region], refs: list[Region], fast: np.ndarray, ref_vol: np.ndarray,
                    voxel_mm: float) -> dict:
    """Each reference VOI paired with the drawn VOI that overlaps it most, when that drawn VOI lies more on this
    reference VOI than on any other (a drawn VOI that swallows a small reference VOI next to a large one belongs to
    the large one, and the small one counts as not found).

    Per reference VOI: found (0/1), dice (overlap of the two), voxels (of the drawn VOI), fast_total (the short scan in
    the drawn VOI), ref_total (the reference image in the drawn VOI), peak_mm (distance between the two peaks); NaN
    where no drawn VOI overlaps.  "n": drawn VOIs, "extra": drawn VOIs that overlap no reference VOI.
    """
    n = len(refs)
    lab = np.zeros(ref_vol.size, np.int32)
    for j, r in enumerate(refs):
        lab[r.index] = j + 1
    ov = np.array([np.bincount(lab[o.index], minlength=n + 1) for o in outlines]).reshape(len(outlines), n + 1)
    out = {k: np.full(n, np.nan) for k in OUTLINE_KEYS}
    out["found"] = np.zeros(n)
    f, g = fast.ravel(), ref_vol.ravel()
    mine = ov[:, 1:] * (ov[:, 1:] == ov[:, 1:].max(axis=1, keepdims=True)) if len(outlines) and n else ov[:, 1:]
    for j, r in enumerate(refs):
        if not len(outlines) or mine[:, j].max() == 0:
            continue
        i = int(np.argmax(mine[:, j]))
        o = outlines[i]
        out["found"][j] = 1.0
        out["dice"][j] = 2.0 * ov[i, j + 1] / (o.index.size + r.index.size)
        out["voxels"][j] = o.index.size
        out["fast_total"][j] = f[o.index].sum(dtype=np.float64)
        out["ref_total"][j] = g[o.index].sum(dtype=np.float64)
        out["peak_mm"][j] = voxel_mm * math.dist([o.info[k] for k in ("slice", "row", "col")],
                                                 [r.info[k] for k in ("slice", "row", "col")])
    out["n"] = float(len(outlines))
    out["extra"] = float(sum(1 for i in range(len(outlines)) if ov[i, 1:].sum() == 0))
    return out


def outline_draw(fast: np.ndarray, aug: np.ndarray, ref_vol: np.ndarray, regions: list[Region], plan, study) -> dict:
    """The outline check of one short scan: flat dict "<method>_<key>" for the cache file."""
    refs = [regions[j] for j in reference_vois(regions)]
    out = {}
    for method, image in (("augmented", aug), ("own", fast)):
        m = outline_measure(outline_vois(image, plan, study), refs, fast, ref_vol, plan.voxel_mm)
        out.update({f"{method}_{k}": v for k, v in m.items()})
    return out


def _nanmean(a, axis=None):
    a = np.asarray(a, float)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def outline_stats(d: list[dict], method: str, refs: list[Region], corr: float, only=None) -> dict:
    """Statistics of one method over the draws of one protocol.  `d`: outline_draw dicts; `corr`: SD correction;
    `only`: boolean per reference VOI, the VOIs that the summary is over (default all)."""
    g = {k: np.array([x[f"{method}_{k}"] for x in d], float) for k in OUTLINE_KEYS}        # (draws, VOIs)
    ref_tot = np.array([r.info["ref_total"] for r in refs])
    ref_vox = np.array([r.info["voxels"] for r in refs], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        work = 100.0 * (g["fast_total"] / ref_tot - 1.0)            # what the way of working reports, end to end
        outl = 100.0 * (g["ref_total"] / ref_tot - 1.0)             # ... the part that the different outline causes
        meas = 100.0 * (g["fast_total"] / g["ref_total"] - 1.0)     # ... the part that the short scan causes inside it
        conc = 100.0 * ((g["fast_total"] / g["voxels"]) / (ref_tot / ref_vox) - 1.0)       # mean concentration
        vol = g["voxels"] / ref_vox
    nf = g["found"].sum(axis=0)
    sd = np.full(len(refs), np.nan)
    for j in range(len(refs)):
        w = work[:, j][np.isfinite(work[:, j])]
        if w.size > 1:
            sd[j] = w.std(ddof=1) * corr
    per = {"found_pct": 100.0 * g["found"].mean(axis=0), "dice": _nanmean(g["dice"], 0), "volume_ratio": _nanmean(vol, 0),
           "peak_mm": _nanmean(g["peak_mm"], 0), "workflow_bias_pct": _nanmean(work, 0), "workflow_sd_pct": sd,
           "outline_effect_pct": _nanmean(outl, 0), "measure_effect_pct": _nanmean(meas, 0),
           "concentration_bias_pct": _nanmean(conc, 0)}
    only = np.ones(len(refs), bool) if only is None else np.asarray(only, bool)
    some = (nf > 0) & only
    nf, g = nf[only], {k: v[:, only] for k, v in g.items()}

    def over(key, fn):
        v = per[key][some & np.isfinite(per[key])]
        return float(fn(v)) if v.size else float("nan")

    return {"per_voi": per, "summary": {
        "found_pct": float(100.0 * g["found"].mean()) if g["found"].size else float("nan"),
        "vois_always_found": int((nf == len(d)).sum()), "vois_never_found": int((nf == 0).sum()),
        "drawn_per_scan": float(np.mean([x[f"{method}_n"] for x in d])),
        "extra_per_scan": float(np.mean([x[f"{method}_extra"] for x in d])),
        "dice_mean": over("dice", np.mean), "volume_ratio_median": over("volume_ratio", np.median),
        "peak_mm_mean": over("peak_mm", np.mean),
        "workflow_bias_mean_pct": over("workflow_bias_pct", np.mean),
        "workflow_bias_maxabs_pct": over("workflow_bias_pct", lambda v: np.abs(v).max()),
        "workflow_sd_median_pct": over("workflow_sd_pct", np.median),
        "workflow_sd_max_pct": over("workflow_sd_pct", np.max),
        "outline_effect_mean_pct": over("outline_effect_pct", np.mean),
        "outline_effect_maxabs_pct": over("outline_effect_pct", lambda v: np.abs(v).max()),
        "measure_effect_mean_pct": over("measure_effect_pct", np.mean),
        "measure_effect_maxabs_pct": over("measure_effect_pct", lambda v: np.abs(v).max()),
        "concentration_bias_mean_pct": over("concentration_bias_pct", np.mean),
        "concentration_bias_maxabs_pct": over("concentration_bias_pct", lambda v: np.abs(v).max())}}


# ====================================================================== running
def _signature(sets, cfg: ReconConfig, study: StudyConfig, ref: ProjectionSet) -> str:
    c = {k: (repr(v) if not isinstance(v, (int, float, bool, str, type(None))) else v) for k, v in cfg.__dict__.items()
         if k not in ("threads", "rows")}
    s = study.to_json()
    for k in ("dwell_s", "stops", "pairs", "custom", "realizations", "tol_bias_pct", "tol_sd_pct", "save_volumes",
              "sources", "overlap_check", "sim_smooth_mm", "sim_smooth_min_mm", "sim_smooth_stops", "sim_knee_counts",
              "combine_correct", "outline_check", "save_dicom", "organs"):
        s.pop(k, None)                       # these do not change what one reconstruction or the regions are (the
        #                                      settings of a data source are part of its protocols' cache names)
    blob = json.dumps({"cfg": c, "study": s, "data": sorted(repr(p.key) for p in sets), "ref": repr(ref.key)}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def run_study(ctx, sets: list[ProjectionSet], cfg: ReconConfig, study: StudyConfig, out_dir, ref: ProjectionSet | None = None,
              progress=None, cancel=None, log=None) -> dict:
    """Run every protocol and write the tables, figures and report into `out_dir`.  Returns the results dict.

    Finished reconstructions are kept in out_dir/cache, so a stopped or extended study continues where it was as long as
    the data, the reconstruction settings and the region settings are the same.
    """
    log = log or (lambda m: None)
    out = Path(out_dir)
    ref = ref or sets[0]
    protocols = build_protocols(study, ref)
    cache = out / "cache" / _signature(sets, cfg, study, ref)
    cache.mkdir(parents=True, exist_ok=True)
    total = work_units(protocols, study, ref.n_view)
    done = 0.0
    t_start = time.time()

    def tick(extra, name):
        if progress is not None:
            progress(int(round(1000 * min(done + extra, total) / total)), 1000, name)

    # ---- reference
    plan = wb.plan_wholebody(sets, (lambda ps: wb.ct_rows(ctx.ct(log), ps, ctx.shift[2])) if cfg.attenuation else None)
    all_stops = np.arange(ref.n_view)
    ref_file = cache / "reference.npy"
    if ref_file.exists():
        ref_vol = np.load(ref_file)
        log("Reference: taken from the cache")
    else:
        log("Reference: all stops at the full dwell ...")
        res = wb.reconstruct_wholebody(ctx, sets, cfg, [{"name": "Reference", "stops": all_stops}], ref,
                                       progress=lambda d, t, m: tick(d / max(t, 1), m), cancel=cancel, log=log)
        ref_vol = res["items"][0]["vol"]
        np.save(ref_file, ref_vol)
    done = 1.0
    organs, osfx = {}, ""
    if study.organs:                                        # organ VOIs: part of the draws' cache names, so the
        if getattr(ctx, "structures", None) is None:        # reference and a study without organs stay usable
            raise ValueError("organ VOIs were asked for, but no RT structure set is loaded")
        organs = ctx.organ_masks(plan.top, plan.rows, log)
        if not organs:
            raise ValueError("none of the organ contours of the structure set lies inside the reconstructed volume")
        osfx = f"_org{ctx.organ_digest()}"
        log(f"Organ VOIs from the structure set: {', '.join(organs)}")
    regions = define_regions(ref_vol, plan.voxel_mm, plan, study, organs)
    ref_m = measure(ref_vol, ref_vol, regions)

    # ---- simulated reference: the smoothed projections themselves, which the simulated draws are scans of
    sim_vol = sim_m = None
    if needs_smoothed_reference(protocols, study):
        sim_file = cache / f"sim_reference_{_variant(study)}.npy"
        if sim_file.exists():
            sim_vol = np.load(sim_file)
            log("Simulated reference: taken from the cache")
        else:
            log("Simulated reference: the smoothed projections, all stops ...")
            sel = {"name": "Simulated reference", "stops": all_stops, "dwell": 1.0, "source": "simulated",
                   "noise_free": True, **smooth_kw(study)}
            res = wb.reconstruct_wholebody(ctx, sets, cfg, [sel], ref, cancel=cancel, log=log,
                                           progress=lambda d, t, m: tick(d / max(t, 1), m))
            sim_vol = res["items"][0]["vol"]
            np.save(sim_file, sim_vol)
        done = 2.0
        sim_m = measure(sim_vol, ref_vol, regions)
    base_vol = {"measured": ref_vol, "combined": ref_vol, "simulated": sim_vol}

    # ---- protocols
    def cfile(p: Protocol, r: int) -> Path:
        return cache / f"{p.key}_r{r}{osfx}.npz"

    def ofile(p: Protocol, r: int) -> Path:                 # the outline check of a draw (its own file: added later)
        return cache / f"{p.key}_r{r}_outline{OUTLINE_VERSION}_{_variant(study)}.npz"

    aug_name = lambda p: f"{p.name} [augmented]"            # noqa: E731
    keep = bool(study.save_volumes or study.save_dicom)     # volumes of the first draws, as .npy in out/volumes
    vdir = out / "volumes"
    vfile = lambda p: vdir / f"{_slug(p.name)}.npy"                       # noqa: E731
    afile = lambda p: vdir / f"{_slug(p.name)}_augmented.npy"             # noqa: E731
    if keep:
        vdir.mkdir(parents=True, exist_ok=True)

    def missing(p: Protocol, r: int) -> bool:
        if not cfile(p, r).exists() or (wants_outline(p, study) and not ofile(p, r).exists()):
            return True                                     # a volume asked for after its draw was cached: once more
        return keep and r == 0 and not (vfile(p).exists() and (afile(p).exists() or not wants_outline(p, study)))

    # One whole-body run per draw holds every dwell (the projector of a bed is built once per run); a run is split when
    # it would hold more than MAX_PER_RUN volumes in memory.
    cost = {p.key: len(p.stops) / ref.n_view * (2 if wants_outline(p, study) else 1) for p in protocols}
    vols_of = {p.key: 2 if wants_outline(p, study) else 1 for p in protocols}
    for r in range(max(n_draws(p, study) for p in protocols)):
        todo = [p for p in protocols if r < n_draws(p, study)]
        need = [p for p in todo if missing(p, r)]
        done += sum(cost[p.key] for p in todo if p not in need)
        parts, held = [[]], 0
        for p in need:                                      # split so that a run holds at most MAX_PER_RUN volumes
            if parts[-1] and held + vols_of[p.key] > MAX_PER_RUN:
                parts.append([])
                held = 0
            parts[-1].append(p)
            held += vols_of[p.key]
        for part in parts:
            if not part:
                continue
            if cancel is not None and cancel():
                raise InterruptedError
            unit = sum(cost[p.key] for p in part)
            sels = [selection_of(p, study) for p in part]
            sels += [{**selection_of(p, study), **smooth_kw(study), "name": aug_name(p), "source": "augmented"}
                     for p in part if wants_outline(p, study)]
            res = wb.reconstruct_wholebody(ctx, sets, cfg, sels, ref, cancel=cancel, log=log, seed=study.seed + r,
                                           progress=lambda d, t, m, u=unit, r=r: tick(u * d / max(t, 1), f"draw {r + 1}: {m}"))
            got = {item["name"]: item["vol"] for item in res["items"]}
            for p in part:
                vol = got[p.name]
                if not cfile(p, r).exists():
                    m = measure(vol, base_vol[p.source], regions)
                    extra = {}
                    if r == 0:
                        extra = {"mip_cor": vol.max(axis=1).astype(np.float32), "mip_sag": vol.max(axis=2).astype(np.float32)}
                    np.savez(cfile(p, r), totals=m["totals"], maxima=m["maxima"], nrmse_pct=m["nrmse_pct"],
                             pearson_r=m["pearson_r"], covs=m["covs"], diffs=m["diffs"], **extra)
                if keep and r == 0:
                    np.save(vfile(p), vol.astype(np.float32))
                if wants_outline(p, study):
                    aug = got[aug_name(p)]
                    if not ofile(p, r).exists():
                        o = outline_draw(vol, aug, ref_vol, regions, plan, study)
                        if r == 0:
                            o["mip_cor"] = aug.max(axis=1).astype(np.float32)
                        np.savez(ofile(p, r), **o)
                    if keep and r == 0:
                        np.save(afile(p), aug.astype(np.float32))
            del res, got
            done += unit
    saved = {"numpy": 0, "dicom": 0, "folder_numpy": "", "folder_dicom": ""}
    if keep:
        np.save(vdir / "reference.npy", ref_vol.astype(np.float32))
        if sim_vol is not None:
            np.save(vdir / "simulated_reference.npy", sim_vol.astype(np.float32))
        saved.update(numpy=len(list(vdir.glob("*.npy"))), folder_numpy="volumes")
        log(f"Volumes (NumPy, {plan.n_slices} x {ref.rows} x {ref.cols}, counts per view per voxel) written to {vdir}")
    if study.save_dicom:
        log("Writing the volumes as DICOM ...")
        t0 = acquired_dwell_s(ref)
        items = [{"name": "Reference", "kind": "measured", "stops": all_stops, "vol": ref_vol, "dwell_s": t0,
                  "acquired_s": t0}]
        if sim_vol is not None:
            items.append({"name": "Smoothed reference", "kind": "simulated", "stops": all_stops, "vol": sim_vol,
                          "dwell_s": t0, "acquired_s": t0,
                          "comment": "Reconstructed from the smoothed measured projections, no noise added: the "
                                     "reference of the simulated protocols and the augmented image of the full scan."})
        note = {"measured": "", "combined": "Counts of the neighbouring gantry stops were added onto these stops; values "
                                            "are scaled to the acquired dwell.",
                "simulated": "Simulated acquisition: a Poisson draw from the smoothed measured projections at this dwell, "
                             "first realization; values are scaled to the acquired dwell."}
        for p in protocols:
            items.append({"name": p.name, "kind": p.source, "stops": p.stops, "vol": np.load(vfile(p)),
                          "dwell_s": p.dwell_s, "acquired_s": t0, "comment": note[p.source]})
            if wants_outline(p, study):
                items.append({"name": aug_name(p), "kind": "augmented", "stops": p.stops, "vol": np.load(afile(p)),
                              "dwell_s": p.dwell_s, "acquired_s": t0,
                              "comment": "Augmented image: reconstructed from the smoothed projections of this short "
                                         "scan. For viewing, not for quantification."})
        pos = ""
        if ctx.ct_files:
            c = ctx.ct(log)
            center, z_shift = (c.center_xy[0] + ctx.shift[0], c.center_xy[1] + ctx.shift[1]), float(ctx.shift[2])
        else:
            center, z_shift = rotation_axis_xy(plan.top), 0.0
            pos = "No CT was loaded: the in-plane position is taken from the table height and is approximate."
        many = len(plan.beds) > 1
        index = ai.export_volumes(
            out / "volumes_dicom", plan.top, items, rows=plan.rows, center_xy=center, cfg=cfg, dwell_s=t0,
            n_stops_total=ref.n_view, z_shift=z_shift, dicom=True, numpy=False, stamp=time.strftime("%Y%m%d_%H%M%S"),
            position_note=pos, title="Whole body" if many else None,
            rows_text=f"{len(plan.beds)} beds joined into {plan.n_slices} slices" if many else None)
        saved.update(dicom=len(index), folder_dicom="volumes_dicom")
        del items
        log(f"{len(index)} DICOM volume(s) written to {out / 'volumes_dicom'}")

    # ---- collect
    draws, images = {}, {"Reference": ref_vol.max(axis=1).astype(np.float32)}
    if sim_vol is not None:
        images["Simulated reference"] = sim_vol.max(axis=1).astype(np.float32)
    outl = {}
    for p in protocols:
        rows, orows = [], []
        for r in range(n_draws(p, study)):
            with np.load(cfile(p, r)) as z:
                rows.append({k: z[k] for k in ("totals", "maxima", "nrmse_pct", "pearson_r")})
                for k in ("covs", "diffs"):                 # not in draws cached by an earlier version
                    rows[-1][k] = z[k] if k in z.files else np.full(len(regions), np.nan)
                if r == 0:
                    images[p.name] = z["mip_cor"]
            if wants_outline(p, study):
                with np.load(ofile(p, r)) as z:
                    orows.append({k: z[k] for k in z.files if k != "mip_cor"})
                    if r == 0:
                        images[aug_name(p)] = z["mip_cor"]
        draws[p.key] = rows
        if orows:
            outl[p.key] = orows
    if outl:                                                # the full scan: VOIs drawn on its augmented image
        refs = [regions[j] for j in reference_vois(regions)]
        m = outline_measure(outline_vois(sim_vol, plan, study), refs, ref_vol, ref_vol, plan.voxel_mm)
        outl["reference"] = [{f"augmented_{k}": v for k, v in m.items()}]
    results = summarize(sets, plan, cfg, study, ref, protocols, regions, ref_m, draws, sim_m, outl)
    results["volumes"] = saved
    results["elapsed_s"] = time.time() - t_start
    write_outputs(out, results, images)
    log(f"Study written to {out}")
    if progress is not None:
        progress(1000, 1000, "done")
    return results


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


# ====================================================================== statistics
def _counts(sets, plan, ref: ProjectionSet, stops, frac: float, window: int, source: str = "measured") -> dict:
    per_bed, per_proj = {}, {}
    for b in plan.beds:
        st = wb.match_stops(ref, b.ps, stops)
        if source == "combined":                                   # all stops' counts, moved onto these stops
            c = pst.selection_counts(b.ps, np.arange(b.ps.n_view), frac * len(st) / b.ps.n_view, window)
        else:
            c = pst.selection_counts(b.ps, st, frac, window)
        per_bed[b.ps.name] = c
        per_proj[b.ps.name] = c / (b.ps.n_det * len(st))
    return {"counts_total": float(sum(per_bed.values())), "counts_bed": per_bed, "counts_per_proj_bed": per_proj,
            "counts_per_proj_mean": float(np.mean(list(per_proj.values()))),
            "counts_per_proj_min_bed": float(min(per_proj.values())),
            "counts_per_proj_max_bed": float(max(per_proj.values()))}


def summarize(sets, plan, cfg: ReconConfig, study: StudyConfig, ref: ProjectionSet, protocols, regions, ref_m, draws,
              sim_m=None, outl=None) -> dict:
    t0, n_view, n_beds = acquired_dwell_s(ref), ref.n_view, len(plan.beds)
    stats = {}
    ref_time = n_view * t0 * n_beds
    reg_rows = [{"region": r.name, "kind": r.kind, **{k: v for k, v in r.info.items()}} for r in regions]
    voi = [j for j, r in enumerate(regions) if r.kind == "voi"]
    whole = next(j for j, r in enumerate(regions) if r.kind == "whole")
    prot_rows, sum_rows, raw_rows = [], [], []
    ref_tot = ref_m["totals"]
    for p in protocols:
        d = draws[p.key]
        n = len(d)
        tot = np.array([x["totals"] for x in d])                         # (draws, regions)
        mx = np.array([x["maxima"] for x in d])
        base = sim_m if p.source == "simulated" else ref_m          # what this protocol is a shorter scan of
        ref_tot = base["totals"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = 100.0 * (tot / ref_tot - 1.0)                          # % difference from the reference, per draw
            rel_max = 100.0 * (mx / base["maxima"] - 1.0)
        bias = rel.mean(axis=0)
        sd = rel.std(axis=0, ddof=1) if n > 1 else np.full(len(regions), np.nan)
        nan = np.full(len(regions), np.nan)
        cov = np.array([x.get("covs", nan) for x in d]).mean(axis=0)     # voxel spread inside the region, mean of the draws
        dif = np.array([x.get("diffs", nan) for x in d]).mean(axis=0)    # RMS voxel difference from the reference
        if p.source == "simulated":
            corr = 1.0                                               # independent draws
        else:                                                        # draws share the measured counts
            corr = 1.0 / math.sqrt(1.0 - p.data_frac) if p.data_frac < 1.0 else float("nan")
        sd_corr = sd * corr
        stats[p.key] = (bias, sd_corr, n)
        for j, r in enumerate(regions):
            sum_rows.append({
                "protocol": p.name, "source": p.source, "region": r.name, "kind": r.kind, "draws": n,
                "ref_total": float(ref_tot[j]), "mean_total": float(tot[:, j].mean()),
                "bias_pct": float(bias[j]), "bias_se_pct": float(sd[j] / math.sqrt(n)) if n > 1 else float("nan"),
                "sd_pct": float(sd[j]), "sd_corr_pct": float(sd_corr[j]),
                "total_error_pct": float(math.hypot(bias[j], sd_corr[j])) if n > 1 else float("nan"),
                "max_bias_pct": float(rel_max[:, j].mean()) if r.kind == "voi" else float("nan"),
                "voxel_cov_pct": float(cov[j]), "ref_voxel_cov_pct": float(base.get("covs", nan)[j]),
                "voxel_diff_rms_pct": float(dif[j]), "organ": bool(r.info.get("organ", False)),
                "within_tolerance": bool(abs(bias[j]) <= study.tol_bias_pct and (n < 2 or sd_corr[j] <= study.tol_sd_pct)),
            })
            for k in range(n):
                raw_rows.append({"protocol": p.name, "draw": k + 1, "seed": study.seed + k, "region": r.name, "kind": r.kind,
                                 "total": float(tot[k, j]), "diff_pct": float(rel[k, j])})
        vb, vs = bias[voi], sd_corr[voi]
        bed_voi = {}                                     # worst VOI of each bed, for bias against the local count level
        for name in {regions[j].info.get("bed") for j in voi} - {None}:
            js = [j for j in voi if regions[j].info.get("bed") == name]
            bed_voi[name] = {"vois": len(js), "bias_maxabs_pct": float(np.max(np.abs(bias[js]))),
                             "sd_corr_max_pct": float(np.nanmax(sd_corr[js])) if n > 1 else float("nan")}
        ok = [abs(b) <= study.tol_bias_pct and (n < 2 or s <= study.tol_sd_pct) for b, s in zip(vb, vs)]
        prot_rows.append({
            "protocol": p.name, "kind": p.kind, "source": p.source,
            "compared_with": "simulated reference" if p.source == "simulated" else "reference",
            "stops": len(p.stops), "which_stops": ai.format_stops(p.stops),
            "seconds_per_stop": p.dwell_s, "dwell_fraction": p.dwell_frac, "data_fraction": p.data_frac,
            "draws": n, "noise_measured": n > 1,
            "scan_time_bed_s": len(p.stops) * p.dwell_s, "scan_time_total_s": len(p.stops) * p.dwell_s * n_beds,
            "scan_time_pct_of_reference": 100.0 * len(p.stops) * p.dwell_s * n_beds / ref_time,
            **_counts(sets, plan, ref, p.stops, p.dwell_frac, cfg.photopeak_window, p.source),
            "whole_image_bias_pct": float(bias[whole]),
            "nrmse_pct": float(np.mean([x["nrmse_pct"] for x in d])),
            "pearson_r": float(np.mean([x["pearson_r"] for x in d])),
            "voi_bias_mean_pct": float(np.mean(vb)) if voi else float("nan"),
            "voi_bias_maxabs_pct": float(np.max(np.abs(vb))) if voi else float("nan"),
            "voi_sd_corr_median_pct": float(np.nanmedian(vs)) if voi and n > 1 else float("nan"),
            "voi_sd_corr_max_pct": float(np.nanmax(vs)) if voi and n > 1 else float("nan"),
            "vois_within_tolerance": int(sum(ok)), "vois": len(voi), "all_vois_within_tolerance": bool(voi) and all(ok),
            "bed_voi": bed_voi,
        })
    corrs = [c for c, on in (("CT attenuation", cfg.attenuation), (f"DEW scatter (k = {cfg.scatter_k:g}, "
                             f"{cfg.scatter_smooth_fwhm:g} mm smoothing)", cfg.scatter), ("resolution recovery", cfg.psf)) if on]
    f = cfg.filter_spec()
    reference = {"protocol": "Reference", "source": "measured", "stops": n_view, "seconds_per_stop": t0,
                 "scan_time_bed_s": n_view * t0,
                 "scan_time_total_s": ref_time, **_counts(sets, plan, ref, np.arange(n_view), 1.0, cfg.photopeak_window)}

    # ---- the other data sources against the measured data at the same stops and dwell
    twin = {(p.stops.tobytes(), round(p.dwell_s, 6)): p for p in protocols if p.source == "measured"}
    checks = []
    for p in protocols:
        m = twin.get((p.stops.tobytes(), round(p.dwell_s, 6)))
        if p.source == "measured" or m is None or not voi:
            continue
        (b0, s0, n0), (b1, s1, n1) = stats[m.key], stats[p.key]
        d = b1[voi] - b0[voi]
        both = n0 > 1 and n1 > 1
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = float(np.nanmedian(s1[voi] / s0[voi])) if both else float("nan")
        checks.append({
            "protocol": p.name, "source": p.source, "measured_protocol": m.name, "vois": len(voi),
            "voi_bias_measured_mean_pct": float(b0[voi].mean()), "voi_bias_mean_pct": float(b1[voi].mean()),
            "voi_bias_diff_mean_pct": float(d.mean()), "voi_bias_diff_maxabs_pct": float(np.abs(d).max()),
            "voi_bias_diff_rms_pct": float(np.sqrt((d ** 2).mean())),
            "voi_sd_measured_median_pct": float(np.nanmedian(s0[voi])) if n0 > 1 else float("nan"),
            "voi_sd_median_pct": float(np.nanmedian(s1[voi])) if n1 > 1 else float("nan"), "voi_sd_ratio_median": ratio,
            "whole_bias_measured_pct": float(b0[whole]), "whole_bias_pct": float(b1[whole]),
            "voi_pairs": [{"region": regions[j].name, "bias_measured_pct": float(b0[j]), "bias_pct": float(b1[j]),
                           "sd_measured_pct": float(s0[j]), "sd_pct": float(s1[j])} for j in voi]})

    # ---- how the simulated reference (the smoothed projections) differs from the measured reference
    sim_ref = None
    if sim_m is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            dr = 100.0 * (sim_m["totals"] / ref_m["totals"] - 1.0)
        sim_ref = {"smoothing": smooth_kw(study),
                   "ladder_mm": sim.smoothing_ladder(study.sim_smooth_mm, study.sim_smooth_min_mm),
                   "whole_diff_pct": float(dr[whole]), "nrmse_pct": float(sim_m["nrmse_pct"]),
                   "pearson_r": float(sim_m["pearson_r"]),
                   "voi_diff_mean_pct": float(dr[voi].mean()) if voi else float("nan"),
                   "voi_diff_maxabs_pct": float(np.abs(dr[voi]).max()) if voi else float("nan"),
                   "regions": [{"region": r.name, "kind": r.kind, "diff_pct": float(dr[j])} for j, r in enumerate(regions)]}

    # ---- VOIs drawn on the short scan itself (its augmented image, its own image) instead of on the reference
    outline = None
    if outl:
        refs_j = reference_vois(regions)
        refs = [regions[j] for j in refs_j]
        o_prot, o_voi = [], []

        iso = np.array([bool(r.info.get("isolated")) for r in refs])

        def add(name, key, methods, corr, row):
            for method in methods:
                st_ = outline_stats(outl[key], method, refs, corr)
                lone = outline_stats(outl[key], method, refs, corr, iso)["summary"] if iso.any() else {}
                o_prot.append({"protocol": name, "outline_on": method, "draws": len(outl[key]), "vois": len(refs), **row,
                               **st_["summary"], "isolated_vois": int(iso.sum()),
                               **{f"isolated_{k}": v for k, v in lone.items()}})
                for i, r in enumerate(refs):
                    o_voi.append({"protocol": name, "outline_on": method, "region": r.name, "isolated": bool(iso[i]),
                                  "peak_pct": r.info.get("peak_pct"), "volume_ml": r.info["volume_ml"],
                                  **{k: float(v[i]) for k, v in st_["per_voi"].items()}})

        add("Reference", "reference", ("augmented",), float("nan"), {"scan_time_pct_of_reference": 100.0})
        for p, row in zip(protocols, prot_rows):
            if p.key not in outl:
                continue
            corr = 1.0 / math.sqrt(1.0 - p.data_frac) if p.data_frac < 1.0 else float("nan")
            b, sdc, n = stats[p.key]
            add(p.name, p.key, OUTLINE_METHODS, corr, {"scan_time_pct_of_reference": row["scan_time_pct_of_reference"]})
            fixed = {"protocol": p.name, "outline_on": "reference", "draws": n, "vois": len(refs),
                     "scan_time_pct_of_reference": row["scan_time_pct_of_reference"], "isolated_vois": int(iso.sum())}
            for pre, js in (("", refs_j), ("isolated_", [j for j, on in zip(refs_j, iso) if on])):
                if js:                                      # the VOIs of the reference, as in the main tables
                    fixed.update({pre + "found_pct": 100.0, pre + "dice_mean": 1.0, pre + "volume_ratio_median": 1.0,
                                  pre + "workflow_bias_mean_pct": float(b[js].mean()),
                                  pre + "workflow_bias_maxabs_pct": float(np.abs(b[js]).max()),
                                  pre + "workflow_sd_median_pct": float(np.nanmedian(sdc[js])) if n > 1 else float("nan"),
                                  pre + "workflow_sd_max_pct": float(np.nanmax(sdc[js])) if n > 1 else float("nan")})
            o_prot.append(fixed)
        outline = {"methods": list(OUTLINE_METHODS), "vois": len(refs), "isolated_vois": int(iso.sum()),
                   "isolated_names": [r.name for r, on in zip(refs, iso) if on],
                   "protocols": o_prot, "per_voi": o_voi, "smoothing": smooth_kw(study)}
    return {
        "protocols": prot_rows, "regions": reg_rows, "summary": sum_rows, "raw": raw_rows, "reference": reference,
        "checks": checks, "simulated_reference": sim_ref, "outline": outline,
        "organs": [r.name for r in regions if r.info.get("organ")],
        "settings": {
            "beds": [b.ps.name for b in plan.beds], "heads": ref.n_det, "stops_acquired": n_view, "dwell_acquired_s": t0,
            "voxel_mm": plan.voxel_mm, "slices": plan.n_slices, "matrix": [ref.rows, ref.cols],
            "energy_windows": [{"name": w.name, "kev": [round(float(w.lower), 1), round(float(w.upper), 1)]} for w in ref.windows],
            "osem": {"iterations": cfg.iterations, "subsets": cfg.subsets}, "corrections": corrs,
            "postfilter": f"{f.fwhm_mm:g} mm Gaussian" if f.kind == "gaussian" else f.kind,
            "study": study.to_json(), "plan_notes": list(plan.notes),
            "sources": [x for x in SOURCES if any(p.source == x for p in protocols)],
        },
    }


# ====================================================================== output
PROTOCOL_FIELDS = ["protocol", "kind", "source", "compared_with", "stops", "which_stops", "seconds_per_stop", "dwell_fraction",
                   "data_fraction", "draws", "noise_measured",
                   "scan_time_bed_s", "scan_time_total_s", "scan_time_pct_of_reference", "counts_total",
                   "counts_per_proj_mean", "counts_per_proj_min_bed", "counts_per_proj_max_bed", "whole_image_bias_pct",
                   "nrmse_pct", "pearson_r", "voi_bias_mean_pct", "voi_bias_maxabs_pct", "voi_sd_corr_median_pct",
                   "voi_sd_corr_max_pct", "vois_within_tolerance", "vois", "all_vois_within_tolerance"]


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and v != v else v) for k, v in r.items()})


def write_outputs(out: Path, results: dict, images: dict):
    """Tables (CSV), results.json, images.npz, figures and REPORT.md."""
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "protocols.csv", [{**r, **{f"counts_{b}": c for b, c in r["counts_bed"].items()}}
                                      for r in [results["reference"]] + results["protocols"]],
               PROTOCOL_FIELDS + [f"counts_{b}" for b in results["reference"]["counts_bed"]])
    _write_csv(out / "regions.csv", results["regions"])
    _write_csv(out / "region_results.csv", results["summary"])
    _write_csv(out / "draws.csv", results["raw"])
    _write_csv(out / "checks.csv", [{k: v for k, v in c.items() if k != "voi_pairs"} for c in results.get("checks") or []])
    if results.get("outline"):
        _write_csv(out / "outline_protocols.csv", results["outline"]["protocols"])
        _write_csv(out / "outline_vois.csv", results["outline"]["per_voi"])
    slim = {k: v for k, v in results.items() if k != "raw"}
    (out / "results.json").write_text(json.dumps(slim, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(out / "images.npz", names=np.array(list(images)), **{f"mip_{i}": v for i, v in enumerate(images.values())})
    import study_figures
    import study_report
    figs = study_figures.make_all(out, results, images)
    study_report.write(out, results, figs)


def load_results(out_dir) -> tuple[dict, dict]:
    """(results, images) of a finished study, e.g. to redraw the figures."""
    out = Path(out_dir)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    with np.load(out / "images.npz") as z:
        images = {str(n): z[f"mip_{i}"] for i, n in enumerate(z["names"])}
    return results, images
