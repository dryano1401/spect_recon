"""Suggest which gantry stops to acquire: a fast stand-in for the reconstruction, and a search that uses it.

Why not the Fisher information
------------------------------
On real data, choosing stops by the information they carry leaves a wedge of angles unsampled and OSEM then reads the
VOI low (see angle_info).  The information model cannot see that, because it assumes the shape of the activity is
known.  What decides the error is what the *reconstruction* does with the stops it is given, so the predictor here is
the reconstruction itself, made small enough to run thousands of times.

Local model
-----------
A box around the target is divided into small patches (uniform activity in each); activity outside the box is a few
fixed-shape sectors.  Each of these K basis functions is forward-projected once with the full projector (attenuation,
depth-dependent resolution), and only the detector pixels the box projects onto are kept.  This gives a small matrix
G_v (K x pixels) per view.  `LocalModel.run` then runs the same OSEM (same subsets, same number of updates, same
start) on the K coefficients using only the views of a selection.  One run takes a fraction of a second.

It is run on several data sets at once:
    noise-free     G theta_true + scatter: the effect of the angular sampling alone
    measured       the acquired counts on the same pixels
    noisy copies   Poisson noise at the planned dwell, the *same* noise for every selection, so that selections are
                   compared on equal terms; their spread is the predicted noise
and the predicted error of a selection is the difference of its VOI total from the all-stops run.

The model is a stand-in, not the truth: `suggest` only proposes selections, and the tool reconstructs them with the full
OSEM to confirm.  `LocalModel.predict` and the reconstructed results can be compared for any selection (model check).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

import angle_info as ai
from recon import ReconSystem
from spect_io import ProjectionSet


@dataclass
class LocalModel:
    G: list                           # per view: (K, n_pix_v) float32
    scatter: list                     # per view: (n_pix_v,) scatter on those pixels
    ybar: list                        # per view: (n_pix_v,) noise-free data  G theta_true + scatter
    meas: list                        # per view: (n_pix_v,) measured counts on those pixels
    theta_true: np.ndarray            # (K,) activity per voxel in each patch / scale of each outside sector
    theta_start: np.ndarray           # (K,) coefficients of a uniform image (the OSEM start), up to a factor
    w_voi: np.ndarray                 # (K,) VOI total = w_voi @ theta
    n_local: int                      # number of patches in the box (they come first)
    stop_view: np.ndarray
    alpha: np.ndarray
    n_stops: int
    iterations: int
    subsets: int
    box: tuple                        # (z0, z1, y0, y1, x0, x1)
    patch: tuple                      # (pz, pxy)
    build_s: float = 0.0
    note: str = ""                    # e.g. that the patches were made coarser to fit the size limits
    _ref: np.ndarray | None = field(default=None, repr=False)
    _gsum: list | None = field(default=None, repr=False)

    def __post_init__(self):
        self._gsum = [g.sum(axis=1) for g in self.G]              # per view: sensitivity of each coefficient

    @property
    def n_basis(self) -> int:
        return len(self.theta_true)

    @property
    def nbytes(self) -> int:
        return int(sum(g.nbytes for g in self.G))

    def _subsets(self, stops) -> list[np.ndarray]:
        keep = np.zeros(self.n_stops, bool)
        keep[np.asarray(stops, int)] = True
        views = np.flatnonzero(keep[self.stop_view])
        order = views[np.argsort(np.mod(self.alpha[views], 2 * math.pi), kind="stable")]
        return [order[k::self.subsets] for k in range(self.subsets) if len(order[k::self.subsets])]

    def _osem(self, subs, Y, track: bool = False):
        """The reconstruction's OSEM on the K coefficients.  Y[v]: (pixels of view v, columns).  Returns the VOI total
        per column and, with track=True, what the noise calculation needs (for column 0).

        Works view by view on the stored matrices, so a run needs almost no memory of its own.
        """
        sens = []
        for sv in subs:
            s_ = np.sum([self._gsum[v] for v in sv], axis=0)
            sens.append(np.maximum(s_, 1e-6 * float(s_.max()))[:, None])
        c0 = max(float(sum(float(self._gsum[v] @ self.theta_start) for v in subs[0])), 1e-9)
        d0 = np.sum([(Y[v] - self.scatter[v][:, None]).sum(axis=0) for v in subs[0]], axis=0)
        theta = (self.theta_start[:, None] * (np.maximum(d0, 1.0) / c0)[None, :]).astype(np.float32)
        traj = []
        for _ in range(self.iterations):
            for j, sv in enumerate(subs):
                bp = np.zeros_like(theta)
                ests = []
                for v in sv:
                    est = np.maximum(self.G[v].T @ theta + self.scatter[v][:, None], 1e-4)
                    bp += self.G[v] @ (Y[v] / est)
                    if track:
                        ests.append(est[:, 0].copy())
                q = bp / sens[j]
                if track:
                    traj.append((j, theta[:, 0].copy(), ests, q[:, 0].copy()))
                theta *= q
        return (self.w_voi @ theta).astype(float), (traj, sens, c0)

    def run(self, stops) -> tuple[np.ndarray, float]:
        """(VOI totals for the noise-free and the measured data, variance of the noise-free total at the acquired dwell).

        The variance is exact to first order: the derivative of the final VOI total with respect to every detector
        count is obtained by stepping backwards through the OSEM updates, and Var = sum (dT/dy_i)^2 * mean count_i.
        No random numbers are involved, so two selections can be compared without noise in the comparison.
        """
        subs = self._subsets(stops)
        Y = {int(v): np.stack([self.ybar[v], self.meas[v]], axis=1) for sv in subs for v in sv}
        tot, (traj, sens, c0) = self._osem(subs, Y, track=True)
        lam = self.w_voi.astype(np.float64)
        grad = {v: np.zeros(len(self.ybar[v])) for v in Y}
        for j, th, ests, q in reversed(traj):
            u = (th * lam / sens[j][:, 0]).astype(np.float32)
            acc = np.zeros(len(lam))
            for v, est in zip(subs[j], ests):
                a = self.G[v].T @ u
                grad[int(v)] += a / est
                acc += self.G[v] @ (-a * self.ybar[v] / est ** 2).astype(np.float32)
            lam = lam * q + acc
        g0 = float(lam @ self.theta_start) / c0                       # the start image is scaled to the data
        for v in subs[0]:
            grad[int(v)] += g0
        var = sum(float((grad[v] ** 2 * np.maximum(self.ybar[v], 0.0)).sum()) for v in grad)
        return tot, var

    def reference(self) -> np.ndarray:
        """All-stops VOI total for the noise-free and the measured data (what every selection is compared with)."""
        if self._ref is None:
            self._ref = self.run(np.arange(self.n_stops))[0]
        return self._ref

    def predict(self, stops, dwell: float = 1.0) -> dict:
        """Predicted difference from the all-stops result, in % of the VOI total.

        bias_pct      noise-free data: the effect of the angular sampling alone
        measured_pct  the acquired counts (same scan, other stops left out)
        sd_pct        predicted noise for a dwell of `dwell` x the acquired dwell per stop
        error_pct     sqrt(bias^2 + sd^2)
        """
        ref = self.reference()
        t, var = self.run(stops)
        b = 100.0 * (t[0] / ref[0] - 1.0)
        sd = 100.0 * math.sqrt(max(var, 0.0) / dwell) / ref[0]
        return {"bias_pct": b, "measured_pct": 100.0 * (t[1] / ref[1] - 1.0), "sd_pct": sd, "error_pct": math.hypot(b, sd)}

    def noisy_check(self, stops, dwell: float = 1.0, n: int = 32, seed: int = 12345) -> np.ndarray:
        """Deviation (%) of n simulated noisy scans from the all-stops noise-free value.

        Checks the predicted noise with actual Poisson noise.  A view gets the same noise in every selection that
        contains it, so two selections can be compared scan by scan.
        """
        subs = self._subsets(stops)
        Y = {}
        for sv in subs:
            for v in sv:
                lam = np.maximum(self.ybar[v], 0.0) * dwell
                rng = ai.rng_for(seed, "noisy-check", int(v), round(dwell, 6))
                Y[int(v)] = (rng.poisson(lam, size=(n, len(lam))) / dwell).T.astype(np.float32)
        tot, _ = self._osem(subs, Y)
        return 100.0 * (tot / self.reference()[0] - 1.0)


def _box(target: np.ndarray, margin_xy: int, margin_z: int, pz: int, pxy: int) -> tuple:
    """Target bounding box plus a margin, grown to whole patches and clipped to the volume."""
    idx = np.nonzero(target)
    out = []
    for ax, (m, p) in enumerate(((margin_z, pz), (margin_xy, pxy), (margin_xy, pxy))):
        lo, hi = int(idx[ax].min()) - m, int(idx[ax].max()) + 1 + m
        lo, hi = max(lo, 0), min(hi, target.shape[ax])
        hi = min(lo + max(1, math.ceil((hi - lo) / p)) * p, target.shape[ax])       # whole patches, never smaller
        out += [lo, hi]
    return tuple(out)


class ModelTooLarge(ValueError):
    pass


def _n_patches(box: tuple, pz: int, pxy: int) -> int:
    z0, z1, y0, y1, x0, x1 = box
    return math.ceil((z1 - z0) / pz) * math.ceil((y1 - y0) / pxy) * math.ceil((x1 - x0) / pxy)


def choose_patch(target: np.ndarray, margin_xy: int, margin_z: int, patch_xy: int, patch_z: int, max_patches: int) -> tuple:
    """Smallest patches, not smaller than requested, that keep the number of patches within max_patches.

    Missing angles distort the image in the transverse plane, so the transverse size is kept as fine as possible: for
    each transverse size the axial size is tried at 1x, 2x and 3x before the transverse size is increased.
    Returns (patch_z, patch_xy).
    """
    for pxy in range(patch_xy, 33):
        for pz in sorted({max(patch_z, pxy), max(patch_z, 2 * pxy), max(patch_z, 3 * pxy)}):
            if _n_patches(_box(target, margin_xy, margin_z, pz, pxy), pz, pxy) <= max_patches:
                return pz, pxy
    raise ModelTooLarge("the target is too large for the fast model even with 32-voxel patches")


def build_local_model(system: ReconSystem, ps: ProjectionSet, counts: np.ndarray, ref: np.ndarray, target: np.ndarray,
                      margin_mm: float = 30.0, margin_z_mm: float = 10.0, patch_xy: int = 2, patch_z: int = 2,
                      n_sectors: int = 8, max_patches: int = 800, max_bytes: float = 1.5e9,
                      progress=None, cancel=None) -> LocalModel:
    """Forward-project every basis function once (the slow part: one projection per patch).

    The model holds (patches x detector pixels of the box) numbers per view, so a large target could need tens of GB.
    max_patches and max_bytes bound it: the patches are made coarser (see choose_patch) until both are met, and the
    model's `note` says so.  progress(done, total, seconds_left).
    """
    import time
    t0 = time.time()
    dx = system.dx
    m_xy, m_z = int(round(margin_mm / dx)), int(round(margin_z_mm / dx))
    nv = system.n_views
    asked = (patch_z, patch_xy)
    if cancel is not None and cancel():
        raise InterruptedError
    while True:
        patch_z, patch_xy = choose_patch(target, m_xy, m_z, patch_xy, patch_z, max_patches)
        z0, z1, y0, y1, x0, x1 = _box(target, m_xy, m_z, patch_z, patch_xy)
        inbox = np.zeros(ref.shape, bool)
        inbox[z0:z1, y0:y1, x0:x1] = True
        foot = system.forward(inbox.astype(np.float32)).reshape(nv, -1)      # which detector pixels see the box
        pix = [np.flatnonzero(foot[v] > 1e-3 * float(foot[v].max())) for v in range(nv)]
        n_pat = _n_patches((z0, z1, y0, y1, x0, x1), patch_z, patch_xy)
        if 4.0 * (n_pat + n_sectors) * sum(len(p) for p in pix) <= max_bytes:
            break
        if patch_xy >= 32:
            raise ModelTooLarge("the target is too large for the fast model: limit the rows around the target, raise the "
                                "VOI threshold, or reduce the margin")
        patch_xy += 1                                                        # still too much memory: coarser again
    del foot
    note = ""
    if (patch_z, patch_xy) != asked:
        note = (f"patches enlarged from {asked[1]}x{asked[1]}x{asked[0]} to {patch_xy}x{patch_xy}x{patch_z} voxels to keep "
                f"the model within {max_patches} patches and {max_bytes / 1e9:.1f} GB; predictions are coarser, so check "
                f"them against reconstructed selections")
    patches = [(z, min(z + patch_z, z1), y, min(y + patch_xy, y1), x, min(x + patch_xy, x1))
               for z in range(z0, z1, patch_z) for y in range(y0, y1, patch_xy) for x in range(x0, x1, patch_xy)]
    smooth = ndi.uniform_filter(ref, 3)
    outside = (smooth > 0.01 * float(smooth.max())) & ~inbox
    _, yc, xc = ndi.center_of_mass(target)
    sectors = ai._split_sectors(outside, (yc, xc), max(n_sectors, 1)) if outside.any() else []
    K = len(patches) + len(sectors)
    steps, done = K + 1, 0

    t1 = time.time()

    def tick():
        nonlocal done
        done += 1
        if cancel is not None and cancel():
            raise InterruptedError
        if progress is not None:
            progress(done, steps, (time.time() - t1) / done * (steps - done))

    tick()
    try:
        G = [np.empty((K, len(p)), np.float32) for p in pix]
    except MemoryError:
        raise ModelTooLarge("not enough memory for the fast model: limit the rows around the target or lower 'max "
                            "patches'") from None
    theta_true, theta_start, w = np.empty(K), np.empty(K), np.zeros(K)
    basis = np.zeros(ref.shape, np.float32)
    for k, (a, b, c, d, e, f) in enumerate(patches):
        basis[a:b, c:d, e:f] = 1.0
        proj = system.forward(basis).reshape(nv, -1)
        basis[a:b, c:d, e:f] = 0.0
        for v in range(nv):
            G[v][k] = proj[v, pix[v]]
        theta_true[k] = float(ref[a:b, c:d, e:f].mean())
        theta_start[k] = 1.0
        w[k] = float(target[a:b, c:d, e:f].sum())
        tick()
    for j, m in enumerate(sectors):
        k = len(patches) + j
        proj = system.forward(np.where(m, ref, 0.0).astype(np.float32)).reshape(nv, -1)
        for v in range(nv):
            G[v][k] = proj[v, pix[v]]
        theta_true[k] = 1.0
        theta_start[k] = float(m.sum()) / max(float(ref[m].sum()), 1e-12)      # a uniform image in this sector
        tick()
    S = system.scatter_estimate(counts)
    P = system.projections(counts).reshape(nv, -1)
    scat = [(S.reshape(nv, -1)[v, pix[v]] if S is not None else np.zeros(len(pix[v]), np.float32)).astype(np.float32)
            for v in range(nv)]
    tt = theta_true.astype(np.float32)
    ybar = [(G[v].T @ tt + scat[v]).astype(np.float32) for v in range(nv)]
    meas = [P[v, pix[v]].astype(np.float32) for v in range(nv)]
    return LocalModel(G, scat, ybar, meas, tt, theta_start.astype(np.float32), w.astype(np.float32), len(patches),
                      ai.stop_of_view(system), np.asarray(system.vt.alpha, float), ai.n_stops(system),
                      system.cfg.iterations, system.cfg.subsets, (z0, z1, y0, y1, x0, x1), (patch_z, patch_xy),
                      time.time() - t0, note)


# ====================================================================== search


def select_density(weight: np.ndarray, keep: int, gamma: float, phase: float = 0.5) -> np.ndarray:
    """`keep` stops spaced so that their density follows weight**gamma (gamma 0 = evenly spaced).

    Stops are placed at equal steps of the cumulative weight, so informative arcs are sampled more finely and the rest
    more coarsely, without leaving any arc empty.
    """
    w = np.maximum(np.asarray(weight, float), 1e-12) ** gamma
    n = len(w)
    cdf = np.cumsum(w) / w.sum()
    idx = np.minimum(np.searchsorted(cdf, (np.arange(keep) + phase) / keep), n - 1)
    used, out = set(), []
    for i in idx:                                  # two levels in one stop: take the nearest free stop
        i = int(i)
        for d in range(n):
            for c in ((i + d) % n, (i - d) % n):
                if c not in used:
                    used.add(c)
                    out.append(c)
                    break
            else:
                continue
            break
    return np.array(sorted(out), dtype=int)


def select_even_offset(n: int, keep: int, offset: int) -> np.ndarray:
    return np.unique((np.floor(np.arange(keep) * n / keep).astype(int) + offset) % n)


@dataclass
class SuggestSettings:
    keeps: tuple = (24,)
    dwell: float = 1.0               # planned dwell per stop, as a fraction of the acquired dwell
    same_total_time: bool = False    # True: a selection of N stops gets dwell * n_stops / N (same scan time for all)
    gammas: tuple = (1.0, 2.0, 4.0)  # density-weighted starting points
    max_passes: int = 15
    min_gain: float = 0.01           # a move must lower the predicted error by this fraction to be accepted
    n_check: int = 32                # simulated noisy scans used to check the result (0 = skip)
    n_random: int = 100              # random selections per stop count (shows how much the choice matters)
    seed: int = 12345
    workers: int = 8


def _map(fn, items: list, workers: int, cancel=None) -> list:
    """fn over items in threads; numpy releases the GIL in the matrix products, so threads help."""
    from concurrent.futures import ThreadPoolExecutor

    def one(x):
        if cancel is not None and cancel():
            raise InterruptedError
        return fn(x)

    if workers <= 1 or len(items) < 2:
        return [one(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, items))


def suggest(model: LocalModel, info: ai.ViewInfo, st: SuggestSettings, circular: bool | None = None,
            progress=None, cancel=None, log=None) -> dict:
    """For each number of stops, search for the selection with the lowest predicted error sqrt(bias^2 + noise^2).

    Starting points: evenly spaced (every offset), spacing weighted by the target information (several strengths), and
    the bound-based selection with limited gaps.  The best one is refined by moving single stops by one or two
    positions as long as the predicted error keeps falling.  The winner and plain even spacing are then run on the
    same simulated noisy scans as a check of the prediction.

    Returns {"all": prediction for all stops, "by_n": [ {n, dwell, best{name, stops, pred}, even{...}, gain_pct,
    better, candidates[...], evaluations} ]}.
    """
    log = log or (lambda m: None)
    n = model.n_stops
    if circular is None:
        circular = ai.stops_circular(info.angle_deg)
    ts = info.target_info_stop()
    keeps = [k for k in st.keeps if 2 <= k < n]
    total = len(keeps) * (st.max_passes + 3)
    step = 0

    def tick(msg):
        nonlocal step
        step += 1
        if cancel is not None and cancel():
            raise InterruptedError
        if progress is not None:
            progress(min(step, total), total, msg)

    all_stops = np.arange(n)
    all_pred = {**model.predict(all_stops, st.dwell), "dwell": st.dwell}
    if st.n_check:
        d = model.noisy_check(all_stops, st.dwell, st.n_check, st.seed)
        all_pred.update({"check_sd_pct": float(d.std(ddof=1)), "check_mean_pct": float(d.mean())})
    out = []
    for i_keep, keep in enumerate(keeps):
        dwell = st.dwell * (n / keep if st.same_total_time else 1.0)
        cands: dict[tuple, str] = {}

        def add(stops, name):
            key = tuple(int(x) for x in np.sort(stops))
            if len(key) == keep and key not in cands:
                cands[key] = name

        for off in range(max(1, math.ceil(n / keep))):
            add(select_even_offset(n, keep, off), "evenly spaced" + (f", from stop {off + 1}" if off else ""))
        for g in st.gammas:
            for ph in (0.5, 0.0):
                add(select_density(ts, keep, g, ph), f"spacing by information^{g:g}")
        try:
            add(ai.select_bound_gap(info, keep, 1, circular).stops, "lowest bound, limited gaps")
        except ValueError:
            pass
        log(f"{keep} stops: {len(cands)} starting selections")
        fn = lambda k: model.predict(np.array(k), dwell)                               # noqa: E731
        keys = list(cands)
        preds = dict(zip(keys, _map(fn, keys, st.workers, cancel)))
        tick(f"{keep} stops: starting selections")
        even_key = tuple(int(x) for x in select_even_offset(n, keep, 0))
        cur = min(keys, key=lambda k: preds[k]["error_pct"])
        start_name, moved = cands[cur], 0
        for _ in range(st.max_passes):
            kept = set(cur)
            moves = set()
            for s_ in cur:
                for d in (-2, -1, 1, 2):
                    t = s_ + d
                    if circular:
                        t %= n
                    if 0 <= t < n and t not in kept:
                        moves.add(tuple(sorted((kept - {s_}) | {t})))
            moves = [m for m in moves if m not in preds]
            if not moves:
                break
            preds.update(zip(moves, _map(fn, moves, st.workers, cancel)))
            best = min(moves, key=lambda k: preds[k]["error_pct"])
            tick(f"{keep} stops: refining ({len(preds)} selections tried)")
            if preds[best]["error_pct"] >= preds[cur]["error_pct"] * (1.0 - st.min_gain):
                break
            cur, moved = best, moved + 1
        step = i_keep * (st.max_passes + 3) + st.max_passes + 1
        b, e = dict(preds[cur]), dict(preds[even_key])
        better = None
        if st.n_check:
            db = model.noisy_check(np.array(cur), dwell, st.n_check, st.seed)
            de = model.noisy_check(np.array(even_key), dwell, st.n_check, st.seed)
            for q, d in ((b, db), (e, de)):
                q.update({"check_sd_pct": float(d.std(ddof=1)), "check_mean_pct": float(d.mean()),
                          "check_error_pct": float(np.sqrt(np.mean(d ** 2)))})
            diff = db ** 2 - de ** 2                    # same noise in both: a paired comparison
            se = float(diff.std(ddof=1) / math.sqrt(diff.size))
            better = bool(cur != even_key and float(diff.mean()) < -2.0 * se)
        tick(f"{keep} stops: checked")
        rnd = {"gap": [], "bias_pct": [], "sd_pct": [], "error_pct": []}
        if st.n_random:
            rk = [tuple(sorted(ai.rng_for(st.seed, "suggest-random", keep, j).choice(n, keep, replace=False).tolist()))
                  for j in range(st.n_random)]
            for k, q in zip(rk, _map(fn, rk, st.workers, cancel)):
                rnd["gap"].append(ai.largest_gap(k, n, circular))
                for key in ("bias_pct", "sd_pct", "error_pct"):
                    rnd[key].append(q[key])
        tick(f"{keep} stops: random selections")
        name = start_name if not moved else f"{start_name}, {moved} stop(s) moved"
        out.append({"n": keep, "dwell": dwell,
                    "best": {"name": name, "stops": np.array(cur), "pred": b},
                    "even": {"name": "evenly spaced", "stops": np.array(even_key), "pred": e},
                    "gain_pct": 100.0 * (1.0 - b["error_pct"] / max(e["error_pct"], 1e-12)),
                    "better": better, "same_as_even": cur == even_key, "evaluations": len(preds) + st.n_random,
                    "random": {k: np.array(v) for k, v in rnd.items()},
                    "candidates": sorted(({"name": cands[k], "stops": np.array(k), "pred": preds[k]} for k in keys),
                                         key=lambda c: c["pred"]["error_pct"])})
    return {"all": all_pred, "by_n": out, "settings": st}
