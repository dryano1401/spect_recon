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

Nothing that identifies a patient is written: no names, IDs, dates or file paths, only series descriptions and
acquisition parameters.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import angle_info as ai
import projstats as pst
import wholebody as wb
from recon import ReconConfig
from spect_io import ProjectionSet

FWHM2SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
FULL_DWELL = 0.995          # a dwell within 0.5 % of the acquired one is the acquired one (8 s against 8.001 s)
MAX_PER_RUN = 12             # whole-body volumes held in memory at once (about 30 MB each)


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
    save_volumes: bool = False               # write the reference and each protocol's first draw as .npy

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

    @property
    def key(self) -> str:
        h = hashlib.sha1(np.asarray(self.stops, np.int32).tobytes()).hexdigest()[:8]
        return f"{len(self.stops)}st_{self.dwell_frac:.6f}_{h}"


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


def build_protocols(study: StudyConfig, ref: ProjectionSet) -> list[Protocol]:
    """The protocols to run, longest scan first.  The reference itself (all stops, full dwell) is not in the list."""
    t0, n = acquired_dwell_s(ref), ref.n_view
    combos = list(study.pairs) if study.pairs else [(t, k) for t in study.dwell_s for k in study.stops]
    out: dict[str, Protocol] = {}

    def frac(t):
        if t <= 0 or t > t0 * 1.005:
            raise ValueError(f"{t:g} s per stop is not possible: the scan was acquired at {t0:.2f} s per stop")
        return 1.0 if t >= FULL_DWELL * t0 else t / t0

    for t, k in combos:
        k = int(k)
        if not 2 <= k <= n:
            raise ValueError(f"{k} stops is not possible: the scan has {n} stops")
        sel = ai.select_even(n, k)
        p = Protocol(f"{len(sel.stops)} stops x {float(t):g} s", sel.stops, float(t), frac(float(t)))
        if not (len(sel.stops) == n and p.dwell_frac >= 1.0):
            out.setdefault(p.key, p)
    for name, text in study.custom:
        stops = ai.parse_stops(text, n)
        if len(stops) < 2:
            raise ValueError(f"custom selection '{name or text}' has fewer than 2 stops")
        for t in study.dwell_s:
            p = Protocol(f"{name or ai.format_stops(stops)} x {float(t):g} s", stops, float(t), frac(float(t)), "custom")
            if not (len(stops) == n and p.dwell_frac >= 1.0):
                out.setdefault(p.key, p)
    if not out:
        raise ValueError("no protocol to run: every combination is the reference itself")
    return sorted(out.values(), key=lambda p: (-len(p.stops) * p.dwell_s, -len(p.stops), p.name))


def n_draws(p: Protocol, study: StudyConfig) -> int:
    return 1 if p.dwell_frac >= 1.0 else max(int(study.realizations), 1)


def work_units(protocols: list[Protocol], study: StudyConfig, n_view: int) -> float:
    """Whole-body reconstructions, in units of one all-stops reconstruction (the reference counts as 1)."""
    return 1.0 + sum(n_draws(p, study) * len(p.stops) / n_view for p in protocols)


# ====================================================================== regions
def define_regions(ref: np.ndarray, voxel_mm: float, plan: wb.WholeBodyPlan, study: StudyConfig) -> list[Region]:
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
        taken |= m
        k += 1
        add(f"VOI {k}", "voi", m, peak_pct=100.0 * float(rs[z, y, x]) / gmax, slice=int(z), row=int(y), col=int(x),
            bed=bed_of(float(z)))
    if study.label_file:
        lab = np.load(study.label_file)
        if lab.shape != ref.shape:
            raise ValueError(f"label file has shape {lab.shape}, the whole-body volume {ref.shape}")
        for v in np.unique(lab[lab > 0]):
            m = lab == v
            add(f"Label {int(v)}", "voi", m, peak_pct=100.0 * float(rs[m].max()) / gmax,
                bed=bed_of(float(np.argwhere(m)[:, 0].mean())))
    for r in regions:
        v = ref.ravel()[r.index]
        r.info.update(ref_total=float(v.sum(dtype=np.float64)), ref_mean=float(v.mean()), ref_max=float(v.max()))
    return regions


def measure(vol: np.ndarray, ref: np.ndarray, regions: list[Region]) -> dict:
    """Region totals and maxima of one reconstruction, and its voxel agreement with the reference in the active region."""
    v = vol.ravel()
    tot = np.array([v[r.index].sum(dtype=np.float64) for r in regions])
    mx = np.array([float(v[r.index].max()) for r in regions])
    act = next((r.index for r in regions if r.kind == "active"), regions[0].index)
    a, b = v[act].astype(np.float64), ref.ravel()[act].astype(np.float64)
    nrmse = 100.0 * math.sqrt(float(((a - b) ** 2).mean())) / max(float(b.mean()), 1e-30)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"totals": tot, "maxima": mx, "nrmse_pct": nrmse, "pearson_r": r}


# ====================================================================== running
def _signature(sets, cfg: ReconConfig, study: StudyConfig, ref: ProjectionSet) -> str:
    c = {k: (repr(v) if not isinstance(v, (int, float, bool, str, type(None))) else v) for k, v in cfg.__dict__.items()
         if k not in ("threads", "rows")}
    s = study.to_json()
    for k in ("dwell_s", "stops", "pairs", "custom", "realizations", "tol_bias_pct", "tol_sd_pct", "save_volumes"):
        s.pop(k, None)                       # these do not change what one reconstruction or the regions are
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
    regions = define_regions(ref_vol, plan.voxel_mm, plan, study)
    ref_m = measure(ref_vol, ref_vol, regions)

    # ---- protocols
    def cfile(p: Protocol, r: int) -> Path:
        return cache / f"{p.key}_r{r}.npz"

    # One whole-body run per draw holds every dwell (the projector of a bed is built once per run); a run is split when
    # it would hold more than MAX_PER_RUN volumes in memory.
    cost = {p.key: len(p.stops) / ref.n_view for p in protocols}
    for r in range(max(n_draws(p, study) for p in protocols)):
        todo = [p for p in protocols if r < n_draws(p, study)]
        need = [p for p in todo if not cfile(p, r).exists()]
        done += sum(cost[p.key] for p in todo if p not in need)
        for i in range(0, len(need), MAX_PER_RUN):
            part = need[i:i + MAX_PER_RUN]
            if cancel is not None and cancel():
                raise InterruptedError
            unit = sum(cost[p.key] for p in part)
            sels = [{"name": p.name, "stops": p.stops, "dwell": p.dwell_frac} for p in part]
            res = wb.reconstruct_wholebody(ctx, sets, cfg, sels, ref, cancel=cancel, log=log, seed=study.seed + r,
                                           progress=lambda d, t, m, u=unit, r=r: tick(u * d / max(t, 1), f"draw {r + 1}: {m}"))
            for p, item in zip(part, res["items"]):
                vol = item["vol"]
                m = measure(vol, ref_vol, regions)
                extra = {}
                if r == 0:
                    extra = {"mip_cor": vol.max(axis=1).astype(np.float32), "mip_sag": vol.max(axis=2).astype(np.float32)}
                    if study.save_volumes:
                        (out / "volumes").mkdir(parents=True, exist_ok=True)
                        np.save(out / "volumes" / f"{_slug(p.name)}.npy", vol.astype(np.float32))
                np.savez(cfile(p, r), totals=m["totals"], maxima=m["maxima"], nrmse_pct=m["nrmse_pct"],
                         pearson_r=m["pearson_r"], **extra)
            del res
            done += unit
    if study.save_volumes:
        (out / "volumes").mkdir(parents=True, exist_ok=True)
        np.save(out / "volumes" / "reference.npy", ref_vol.astype(np.float32))

    # ---- collect
    draws, images = {}, {"Reference": ref_vol.max(axis=1).astype(np.float32)}
    for p in protocols:
        rows = []
        for r in range(n_draws(p, study)):
            with np.load(cfile(p, r)) as z:
                rows.append({k: z[k] for k in ("totals", "maxima", "nrmse_pct", "pearson_r")})
                if r == 0:
                    images[p.name] = z["mip_cor"]
        draws[p.key] = rows
    results = summarize(sets, plan, cfg, study, ref, protocols, regions, ref_m, draws)
    results["elapsed_s"] = time.time() - t_start
    write_outputs(out, results, images)
    log(f"Study written to {out}")
    if progress is not None:
        progress(1000, 1000, "done")
    return results


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


# ====================================================================== statistics
def _counts(sets, plan, ref: ProjectionSet, stops, frac: float, window: int) -> dict:
    per_bed, per_proj = {}, {}
    for b in plan.beds:
        st = wb.match_stops(ref, b.ps, stops)
        c = pst.selection_counts(b.ps, st, frac, window)
        per_bed[b.ps.name] = c
        per_proj[b.ps.name] = c / (b.ps.n_det * len(st))
    return {"counts_total": float(sum(per_bed.values())), "counts_bed": per_bed, "counts_per_proj_bed": per_proj,
            "counts_per_proj_mean": float(np.mean(list(per_proj.values()))),
            "counts_per_proj_min_bed": float(min(per_proj.values())),
            "counts_per_proj_max_bed": float(max(per_proj.values()))}


def summarize(sets, plan, cfg: ReconConfig, study: StudyConfig, ref: ProjectionSet, protocols, regions, ref_m, draws) -> dict:
    t0, n_view, n_beds = acquired_dwell_s(ref), ref.n_view, len(plan.beds)
    ref_tot = ref_m["totals"]
    ref_time = n_view * t0 * n_beds
    reg_rows = [{"region": r.name, "kind": r.kind, **{k: v for k, v in r.info.items()}} for r in regions]
    voi = [j for j, r in enumerate(regions) if r.kind == "voi"]
    whole = next(j for j, r in enumerate(regions) if r.kind == "whole")
    prot_rows, sum_rows, raw_rows = [], [], []
    for p in protocols:
        d = draws[p.key]
        n = len(d)
        tot = np.array([x["totals"] for x in d])                         # (draws, regions)
        mx = np.array([x["maxima"] for x in d])
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = 100.0 * (tot / ref_tot - 1.0)                          # % difference from the reference, per draw
            rel_max = 100.0 * (mx / ref_m["maxima"] - 1.0)
        bias = rel.mean(axis=0)
        sd = rel.std(axis=0, ddof=1) if n > 1 else np.full(len(regions), np.nan)
        corr = 1.0 / math.sqrt(1.0 - p.dwell_frac) if p.dwell_frac < 1.0 else float("nan")
        sd_corr = sd * corr
        for j, r in enumerate(regions):
            sum_rows.append({
                "protocol": p.name, "region": r.name, "kind": r.kind, "draws": n,
                "ref_total": float(ref_tot[j]), "mean_total": float(tot[:, j].mean()),
                "bias_pct": float(bias[j]), "bias_se_pct": float(sd[j] / math.sqrt(n)) if n > 1 else float("nan"),
                "sd_pct": float(sd[j]), "sd_corr_pct": float(sd_corr[j]),
                "total_error_pct": float(math.hypot(bias[j], sd_corr[j])) if n > 1 else float("nan"),
                "max_bias_pct": float(rel_max[:, j].mean()) if r.kind == "voi" else float("nan"),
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
            "protocol": p.name, "kind": p.kind, "stops": len(p.stops), "which_stops": ai.format_stops(p.stops),
            "seconds_per_stop": p.dwell_s, "dwell_fraction": p.dwell_frac, "draws": n, "noise_measured": n > 1,
            "scan_time_bed_s": len(p.stops) * p.dwell_s, "scan_time_total_s": len(p.stops) * p.dwell_s * n_beds,
            "scan_time_pct_of_reference": 100.0 * len(p.stops) * p.dwell_s * n_beds / ref_time,
            **_counts(sets, plan, ref, p.stops, p.dwell_frac, cfg.photopeak_window),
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
    reference = {"protocol": "Reference", "stops": n_view, "seconds_per_stop": t0, "scan_time_bed_s": n_view * t0,
                 "scan_time_total_s": ref_time, **_counts(sets, plan, ref, np.arange(n_view), 1.0, cfg.photopeak_window)}
    return {
        "protocols": prot_rows, "regions": reg_rows, "summary": sum_rows, "raw": raw_rows, "reference": reference,
        "settings": {
            "beds": [b.ps.name for b in plan.beds], "heads": ref.n_det, "stops_acquired": n_view, "dwell_acquired_s": t0,
            "voxel_mm": plan.voxel_mm, "slices": plan.n_slices, "matrix": [ref.rows, ref.cols],
            "energy_windows": [{"name": w.name, "kev": [round(float(w.lower), 1), round(float(w.upper), 1)]} for w in ref.windows],
            "osem": {"iterations": cfg.iterations, "subsets": cfg.subsets}, "corrections": corrs,
            "postfilter": f"{f.fwhm_mm:g} mm Gaussian" if f.kind == "gaussian" else f.kind,
            "study": study.to_json(), "plan_notes": list(plan.notes),
        },
    }


# ====================================================================== output
PROTOCOL_FIELDS = ["protocol", "kind", "stops", "which_stops", "seconds_per_stop", "dwell_fraction", "draws", "noise_measured",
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
