"""Reconstruct every bed of a multi-bed SPECT acquisition and join the beds into one volume.

Each bed is reconstructed on its own (same OSEM settings, same gantry stops) over the detector rows that actually
see the patient, and the bed volumes are then placed on one common grid of slices.  Where neighbouring beds overlap,
the two estimates are cross-faded: each bed's slice is weighted by its distance from that bed's edge, so the bed for
which a slice lies deeper inside the field of view counts more and there is no step at the joint.

Facts this relies on (Symbia Intevo Lu-177 test data): the detector matrix has 128 rows but only the central 80 lie in
the field of view (the header gives it as 383 mm), the table moves 76 rows between beds, so neighbours share 4 slices;
alternate beds are acquired in the opposite rotation direction, so a gantry stop is identified by its head angles, not
by its number.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

import angle_info as ai
import simcounts as sim
from recon import ReconConfig, view_table
from spect_io import ProjectionSet


def detector_rows(ps: ProjectionSet) -> tuple[int, int]:
    """Detector rows [r0, r1) inside the field of view.

    From the header's field-of-view size when present (the half-covered rows at either end are left out); otherwise
    the rows that hold any counts, without the first and last of them.
    """
    try:
        fov = [float(v) for v in ps.header.DetectorInformationSequence[0].FieldOfViewDimensions]
        n = int(round(fov[1] / float(ps.header.PixelSpacing[0])))          # (length of a row, length of a column)
        if 0 < n <= ps.rows:
            r0 = int(round((ps.rows - n) / 2.0))
            return r0, r0 + n
    except Exception:
        pass
    nz = np.flatnonzero(ps.counts.reshape(ps.n_frames, ps.rows, -1).sum(axis=(0, 2)) > 0)
    if nz.size == 0 or (nz[0] == 0 and nz[-1] == ps.rows - 1) or nz.size < 3:
        return 0, ps.rows
    return int(nz[0]) + 1, int(nz[-1])


def ct_rows(ct, ps: ProjectionSet, z_shift: float = 0.0) -> tuple[int, int]:
    """Detector rows [r0, r1) of a bed that lie inside the axial range of the CT (ct.CtVolume); (0, 0) if none.

    Same rule as the attenuation map (ct.mu_on_spect_grid), without resampling the CT.
    """
    z = _z_row0(ps) + z_shift - float(ps.header.PixelSpacing[0]) * np.arange(ps.rows)
    lo, hi = ct.z_range
    ok = np.flatnonzero((z >= lo) & (z <= hi))
    return (int(ok.min()), int(ok.max()) + 1) if ok.size else (0, 0)


def stop_angles(ps: ProjectionSet) -> np.ndarray:
    """(n_stops, n_heads) viewing angle of every head at every gantry stop, radians in [0, 2 pi)."""
    vt = view_table(ps)
    a = np.zeros((ps.n_view, ps.n_det))
    a[vt.view.astype(int), vt.det.astype(int)] = np.mod(vt.alpha, 2 * math.pi)
    return a


def _circ(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % (2 * math.pi)
    return np.minimum(d, 2 * math.pi - d)


def match_stops(ref: ProjectionSet, bed: ProjectionSet, stops) -> np.ndarray:
    """Stops of `bed` at the same gantry angles as `stops` (0-based) of `ref`, in the same order.

    Heads may be exchanged and the rotation direction reversed between beds.  Raises ValueError when the bed has no
    stop within a quarter of an angular step of one that is asked for.
    """
    stops = np.asarray(stops, int)
    a, b = stop_angles(ref), stop_angles(bed)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"{bed.name} has {b.shape[1]} head(s), {ref.name} has {a.shape[1]}")
    step = ai.angle_step_deg(np.degrees(a)) if a.shape[0] > 1 else 360.0
    tol = math.radians(max(step, 0.1)) / 4.0
    cost = np.full((len(stops), b.shape[0]), np.inf)
    for perm in itertools.permutations(range(a.shape[1])):
        c = _circ(a[stops][:, None, :], b[None, :, list(perm)]).max(axis=2)
        cost = np.minimum(cost, c)
    best = cost.argmin(axis=1)
    worst = float(cost[np.arange(len(stops)), best].max()) if len(stops) else 0.0
    if worst > tol:
        raise ValueError(f"{bed.name} was not acquired at the same gantry angles as {ref.name} "
                         f"(nearest stop is {math.degrees(worst):.2f} deg away)")
    return best.astype(int)


@dataclass
class BedPlan:
    ps: ProjectionSet
    rows: tuple[int, int]         # detector rows reconstructed
    offset: float                 # slice index, in the joined volume, of its first reconstructed row
    scale: float = 1.0            # brings its counts per view to the dwell of the first bed

    @property
    def n(self) -> int:
        return self.rows[1] - self.rows[0]


@dataclass
class WholeBodyPlan:
    beds: list[BedPlan]           # head-most (highest z) first
    n_slices: int
    voxel_mm: float
    notes: list[str] = field(default_factory=list)

    @property
    def top(self) -> ProjectionSet:
        return self.beds[0].ps

    @property
    def rows(self) -> tuple[int, int]:
        """Row range of the joined volume in the row numbering of the head-most bed (may run past its matrix)."""
        r0 = self.beds[0].rows[0]
        return r0, r0 + self.n_slices

    def overlaps(self) -> list[int]:
        """Slices shared by each pair of neighbouring beds (negative = gap)."""
        return [int(round(a.offset + a.n - b.offset)) for a, b in zip(self.beds, self.beds[1:])]


def _z_row0(ps: ProjectionSet) -> float:
    return float(ps.header.DetectorInformationSequence[0].ImagePositionPatient[2])


def plan_wholebody(sets: list[ProjectionSet], ct_rows=None) -> WholeBodyPlan:
    """Lay the beds out on one grid of slices (slice index grows towards -z, like detector rows).

    ct_rows(ps) -> (r0, r1) limits a bed to the rows the CT covers (attenuation correction); None = no limit.
    """
    if not sets:
        raise ValueError("no beds loaded")
    first = sets[0]
    dx = float(first.header.PixelSpacing[0])
    frame = str(first.header.get("FrameOfReferenceUID", ""))
    beds, notes = [], []
    for ps in sets:
        if abs(float(ps.header.PixelSpacing[0]) - dx) > 1e-6 or (ps.rows, ps.cols) != (first.rows, first.cols):
            raise ValueError(f"{ps.name} has a different matrix or pixel size from {first.name}")
        if str(ps.header.get("FrameOfReferenceUID", "")) != frame:
            raise ValueError(f"{ps.name} is not in the same frame of reference as {first.name} (another scan?)")
        r0, r1 = detector_rows(ps)
        if ct_rows is not None:
            c0, c1 = ct_rows(ps)
            if max(r0, c0) >= min(r1, c1):
                notes.append(f"{ps.name} left out: the CT does not cover it")
                continue
            if (max(r0, c0), min(r1, c1)) != (r0, r1):
                notes.append(f"{ps.name} limited to rows {max(r0, c0)}-{min(r1, c1)} by the CT")
            r0, r1 = max(r0, c0), min(r1, c1)
        beds.append(BedPlan(ps, (r0, r1), 0.0))
    if not beds:
        raise ValueError("the CT covers none of the beds")
    beds.sort(key=lambda b: -(_z_row0(b.ps) - dx * b.rows[0]))            # head-most first
    z_top = _z_row0(beds[0].ps) - dx * beds[0].rows[0]
    t0 = beds[0].ps.frame_duration_ms
    for b in beds:
        b.offset = (z_top - (_z_row0(b.ps) - dx * b.rows[0])) / dx
        t = b.ps.frame_duration_ms
        if t0 and t and abs(t - t0) > 1e-6 * t0:
            b.scale = t0 / t
            notes.append(f"{b.ps.name} scaled by {b.scale:.4f} (dwell {t / 1000:.2f} s against {t0 / 1000:.2f} s)")
    for a, b in zip(beds, beds[1:]):
        ov = a.offset + a.n - b.offset
        if ov < -0.5:
            notes.append(f"gap of {-ov * dx:.0f} mm between {a.ps.name} and {b.ps.name}: those slices are empty")
        elif abs(b.offset - a.offset) < 0.5:
            raise ValueError(f"{a.ps.name} and {b.ps.name} are at the same table position")
    n = int(round(max(b.offset + b.n for b in beds)))
    return WholeBodyPlan(beds, n, dx, notes)


def edge_weights(n: int) -> np.ndarray:
    """Weight of each of a bed's n slices: its distance, in slices, from the nearer edge of the bed."""
    t = np.arange(n, dtype=np.float32)
    return np.minimum(t + 1.0, n - t)


def join_beds(plan: WholeBodyPlan, volumes: list[np.ndarray]) -> np.ndarray:
    """Place the bed volumes (in the order of plan.beds, each (n_rows, ny, nx)) on the common grid and cross-fade overlaps."""
    ny, nx = volumes[0].shape[1:]
    acc = np.zeros((plan.n_slices, ny, nx), np.float64)
    wsum = np.zeros(plan.n_slices, np.float64)
    for b, vol in zip(plan.beds, volumes):
        if vol.shape[0] != b.n:
            raise ValueError(f"{b.ps.name}: volume has {vol.shape[0]} slices, plan has {b.n}")
        o = int(round(b.offset))
        frac = b.offset - o
        v = np.asarray(vol, np.float64) * b.scale
        if abs(frac) > 0.02:                                   # table step is not a whole number of rows: resample
            v = ndi.shift(v, (frac, 0, 0), order=1, mode="nearest")
        w = edge_weights(b.n).astype(np.float64)
        lo, hi = max(o, 0), min(o + b.n, plan.n_slices)
        acc[lo:hi] += w[lo - o:hi - o, None, None] * v[lo - o:hi - o]
        wsum[lo:hi] += w[lo - o:hi - o]
    out = np.zeros_like(acc)
    ok = wsum > 0
    out[ok] = acc[ok] / wsum[ok][:, None, None]
    return out.astype(np.float32)


def reconstruct_wholebody(ctx, sets: list[ProjectionSet], cfg: ReconConfig, selections: list[dict], ref: ProjectionSet,
                          progress=None, cancel=None, log=None, seed: int = 12345) -> dict:
    """Reconstruct every bed for every selection of stops and join the beds.

    ctx         pipeline.ReconContext (CT, attenuation maps, projector cache)
    cfg         reconstruction settings; its row range is replaced per bed by the rows inside the field of view
    selections  dicts with "name" and "stops" (0-based stops of the bed `ref`); other keys are passed through.
                "dwell" (default 1) is the dwell at each stop as a fraction of the acquired dwell.
                "source" (default "measured") says where the data of the stops come from:
                  "measured"   the acquired counts of those stops; a dwell below 1 thins every bed to it
                               (angle_info.thinned_scan with `seed`)
                  "combined"   the counts of all stops moved onto those stops (simcounts.combine_scan), so the dwell
                               may reach n_stops / len(stops); "correct" (default True) adds the angular correction
                  "simulated"  Poisson draws from the smoothed projections (simcounts), at any dwell;
                               "noise_free" uses the smoothed projections themselves
                  "augmented"  the measured scan of those stops at that dwell (the same draw as "measured"), with
                               its projections smoothed (simcounts.smoothed_mean on those stops alone): a cleaner
                               image of the short scan to look at, not one to take numbers from
                "smooth_mm" / "smooth_min_mm" / "smooth_stops" / "smooth_knee" set the smoothing of the projections
                for the last two (simcounts.smoothed_mean: widest FWHM, finest FWHM, sigma across stops, counts a
                kernel must gather).
    Stops are matched between beds by gantry angle.  Volumes are in counts per view per voxel at the dwell of the
    head-most bed.

    Returns {"plan": WholeBodyPlan, "items": [selection dict + "vol" (joined) + "bed_stops" {bed name: stops}],
             "bed_volumes": {selection name: [per-bed volumes]}}.
    """
    log = log or (lambda m: None)
    plan = plan_wholebody(sets, (lambda ps: ct_rows(ctx.ct(log), ps, ctx.shift[2])) if cfg.attenuation else None)
    per_bed = [[_match(ref, b.ps, s["stops"]) for s in selections] for b in plan.beds]   # fail early, before any OSEM
    total = sum(len(st) / b.ps.n_view * b.n for b, sts in zip(plan.beds, per_bed) for st in sts)
    done = 0.0
    vols: list[list[np.ndarray]] = [[] for _ in selections]
    for b, sts in zip(plan.beds, per_bed):
        if cancel is not None and cancel():
            raise InterruptedError
        log(f"{b.ps.name}: building the projector for rows {b.rows[0]}-{b.rows[1]} ...")
        system = ctx.system(b.ps, ReconConfig(**{**cfg.__dict__, "rows": b.rows}), log=log)
        ns = ai.n_stops(system)
        data: dict = {}                                     # data of this bed that several selections share
        for i, (sel, st) in enumerate(zip(selections, sts)):
            log(f"{b.ps.name}: {sel['name']}")
            P, S, w_view = selection_data(system, sel, st, seed, data)
            cost = len(st) / ns * b.n
            base = done

            def step(d, t, base=base, cost=cost, name=f"{b.ps.name}: {sel['name']}"):
                if progress is not None:
                    progress(int(round(1000 * (base + cost * d / max(t, 1)) / max(total, 1e-9))), 1000, name)

            vols[i].append(ai.osem_weighted(system, None, w_view, P=P, S=S, cancel=cancel, progress=step))
            done += cost
    items, bed_volumes = [], {}
    for i, sel in enumerate(selections):
        items.append({**sel, "vol": join_beds(plan, vols[i]),
                      "bed_stops": {b.ps.name: np.sort(sts[i]) for b, sts in zip(plan.beds, per_bed)}})
        bed_volumes[sel["name"]] = vols[i]
    return {"plan": plan, "items": items, "bed_volumes": bed_volumes}


def selection_data(system, sel: dict, stops: np.ndarray, seed: int, memo: dict) -> tuple:
    """(photopeak projections, scatter estimate or None, dwell weight per projector view) of one selection on one bed.

    `stops` are the bed's own stops.  `memo` keeps what selections of the same bed share (see reconstruct_wholebody).
    """
    ps = system.ps
    src = sel.get("source", "measured")
    d = float(sel.get("dwell", 1.0))
    sv, ns = ai.stop_of_view(system), ai.n_stops(system)
    lo = sel.get("smooth_min_mm", 0.0)                       # None: one smoothing everywhere
    smooth = (float(sel.get("smooth_mm", 20.0)), float(sel.get("smooth_stops", 0.5)), None if lo is None else float(lo),
              float(sel.get("smooth_knee", 25.0)))

    def mean():
        if ("mean",) + smooth not in memo:
            memo[("mean",) + smooth] = sim.smoothed_mean(ps, *smooth)
        return memo[("mean",) + smooth]

    w = np.zeros(ns, np.float32)
    if src == "measured":
        p = float(min(max(d, 1e-6), 1.0))
        key = ("measured", p)
        if key not in memo:
            counts = ai.thinned_scan(ps, p, seed)
            memo[key] = (system.projections(counts), system.scatter_estimate(counts))
        w[stops] = p
        return (*memo[key], w[sv])
    if src == "augmented":
        p = float(min(max(d, 1e-6), 1.0))
        own = np.sort(np.asarray(stops, int))
        key = ("augmented", p, tuple(int(v) for v in own)) + smooth
        if key not in memo:
            counts = sim.smoothed_mean(ps, *smooth, counts=ai.thinned_scan(ps, p, seed), stops=own)
            memo[key] = (system.projections(counts), system.scatter_estimate(counts))
        w[stops] = p
        return (*memo[key], w[sv])
    if src == "simulated":
        if d <= 0:
            raise ValueError("simulated data need a dwell above 0")
        free = bool(sel.get("noise_free", False))
        key = ("simulated", round(d, 6), free) + smooth
        if key not in memo:
            counts = mean() * np.float32(d) if free else sim.poisson_scan(mean(), d, ai.rng_for(seed, "simulate", round(d, 6), ps.key))
            memo[key] = (system.projections(counts), system.scatter_estimate(counts))
        w[stops] = d
        return (*memo[key], w[sv])
    if src == "combined":
        q = d * len(stops) / ns                             # share of all the acquired counts that the scan uses
        if q > 1.0 + 5e-3:
            raise ValueError(f"{ps.name}: {len(stops)} combined stops hold at most {ns / len(stops):g} times the acquired "
                             f"dwell, {d:g} was asked for")
        q = min(q, 1.0)
        correct = bool(sel.get("correct", True))
        key = ("combined", round(q, 6), tuple(int(v) for v in np.sort(stops)), correct) + (smooth if correct else ())
        if key not in memo:
            comb = sim.combine_scan(ps, stops, q, ai.rng_for(seed, "combine", round(q, 6), len(stops), ps.key))
            P = system.projections(comb["counts"])
            if correct:                                     # move the neighbours' expected counts to the kept angle
                c = sim.combine_correction(ps, mean(), comb)
                S = system.scatter_estimate(comb["counts"].astype(np.float32) - c)
                cp = system.projections(c)
                P = P + np.maximum(-cp, 0.0)                 # data + c-  ~  w A f + S + c+   (all terms stay >= 0)
                S = np.maximum(cp, 0.0) + (np.maximum(S, 0.0) if S is not None else 0.0)
            else:
                S = system.scatter_estimate(comb["counts"])
            vt = system.vt
            memo[key] = (P, S, comb["weight"][vt.det.astype(int) * ps.n_view + vt.view.astype(int)])
        return memo[key]
    raise ValueError(f"unknown data source '{src}'")


def _match(ref: ProjectionSet, bed: ProjectionSet, stops) -> np.ndarray:
    return np.arange(0) if len(stops) == 0 else match_stops(ref, bed, stops)


def estimate_seconds(plan: WholeBodyPlan, selections: list[dict], recon_s: float, ref_rows: int, n_stops: int) -> float:
    """Rough time for reconstruct_wholebody, from the time one reconstruction of `ref_rows` rows with all stops took."""
    per_row = recon_s / max(ref_rows, 1)
    osem = sum(per_row * b.n * len(s["stops"]) / max(n_stops, 1) for b in plan.beds for s in selections)
    return osem + 15.0 * len(plan.beds)                       # plus building each bed's projector
