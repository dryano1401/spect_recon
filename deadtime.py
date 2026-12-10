"""Effect of dead-time count loss on the reconstruction.

Every bed is reconstructed twice from the same data and with the same settings:

  uncorrected   as usual
  corrected     each projection (one head at one gantry stop) is told that it only counted for 1/factor of its dwell,
                where factor = true rate / recorded rate from the dead-time model (projstats.deadtime_factor) and the
                recorded all-window rate of that projection.  The OSEM model is  E[P_v] = w_v * A_v f + S_v  with
                w_v = 1/factor_v; the scatter estimate comes from the recorded data, which lost the same share.

The difference between the two is what ignoring dead time costs.  Nothing here changes the normal reconstructions.
"""
from __future__ import annotations

import numpy as np

import angle_info as ai
import projstats as pst
import wholebody as wb
from recon import ReconConfig
from spect_io import ProjectionSet


def live_fraction(ps: ProjectionSet, tau_us: float, model: str = "paralyzable") -> np.ndarray:
    """(n_det, n_view) share of the dwell each projection really counted for (1 / dead-time factor)."""
    rate = pst.all_window_rate(ps)
    if rate is None:
        raise ValueError(f"{ps.name}: the dwell time is not in the file, so there is no count rate")
    f = pst.deadtime_factor(rate, tau_us, model)
    if np.isnan(f).any():
        raise ValueError(f"{ps.name}: the recorded rate ({rate.max():,.0f} counts/s) is above what a {model} detector "
                         f"with a {tau_us:g} us constant can record; check the constant")
    return 1.0 / f


def bed_rows(ctx, sets: list[ProjectionSet], cfg: ReconConfig, log=None) -> dict:
    """ProjectionSet.key -> detector rows to reconstruct (the rows inside the field of view, and the CT when AC is on)."""
    try:
        plan = wb.plan_wholebody(sets, (lambda ps: wb.ct_rows(ctx.ct(log), ps, ctx.shift[2])) if cfg.attenuation else None)
        return {b.ps.key: b.rows for b in plan.beds}
    except Exception:  # noqa: BLE001  (beds that do not form one whole-body scan: keep the configured rows)
        return {ps.key: cfg.rows for ps in sets}


def impact(ctx, sets: list[ProjectionSet], cfg: ReconConfig, tau_us: float, model: str = "paralyzable",
           voi_frac: float = 0.4, progress=None, cancel=None, log=None) -> list[dict]:
    """Reconstruct every bed without and with the dead-time correction; one dict per bed.

    predicted_pct     photopeak-count-weighted mean of (factor - 1): what a single global factor would give
    factor_spread_pct largest minus smallest factor over the projections (the part a global factor cannot fix)
    volume_pct        change of the whole reconstructed volume's total
    hot_pct           change of the total in the hot region (largest connected region >= voi_frac of the maximum)
    hot_voxel_min_pct / hot_voxel_max_pct   range of the voxel-wise change inside the hot region
    """
    log = log or (lambda *_: None)
    rows = bed_rows(ctx, sets, cfg, log)
    out = []
    n = len(sets)
    for i, ps in enumerate(sets):
        if cancel is not None and cancel():
            raise InterruptedError
        live = live_fraction(ps, tau_us, model)
        r = rows.get(ps.key) or cfg.rows
        log(f"{ps.name}: building the projector" + (f" for rows {r[0]}-{r[1]}" if r else "") + " ...")
        system = ctx.system(ps, ReconConfig(**{**cfg.__dict__, "rows": r}), log=log)
        P, S = system.projections(ps.counts), system.scatter_estimate(ps.counts)
        det, view = system.vt.det.astype(int), system.vt.view.astype(int)
        w = live[det, view].astype(np.float32)
        vols = []
        for k, (name, wv) in enumerate((("uncorrected", np.ones_like(w)), ("dead-time corrected", w))):
            def step(d, t, base=2 * i + k, label=f"{ps.name}: {name}"):
                if progress is not None:
                    progress(int(round(1000 * (base + d / max(t, 1)) / (2 * n))), 1000, label)
            vols.append(ai.osem_weighted(system, None, wv, P=P, S=S, cancel=cancel, progress=step).astype(np.float64))
        base, corr = vols
        hot = ai.target_from_threshold(base, voi_frac)
        ratio = corr[hot] / np.maximum(base[hot], 1e-12)
        factor = 1.0 / live
        pp = pst.projection_counts(ps, cfg.photopeak_window).astype(float)
        pct = lambda a, b: 100.0 * (a / b - 1.0) if b > 0 else float("nan")      # noqa: E731
        out.append({
            "bed": ps.name, "tau_us": float(tau_us), "model": model, "rows": f"{system.r0}-{system.r1}",
            "iterations": cfg.iterations, "subsets": cfg.subsets,
            "predicted_pct": 100.0 * float((pp * (factor - 1.0)).sum() / max(pp.sum(), 1.0)),
            "factor_spread_pct": 100.0 * float(factor.max() - factor.min()),
            "volume_pct": pct(float(corr.sum()), float(base.sum())),
            "hot_voxels": int(hot.sum()), "hot_threshold_pct": 100.0 * voi_frac,
            "hot_pct": pct(float(corr[hot].sum()), float(base[hot].sum())),
            "hot_voxel_min_pct": 100.0 * float(ratio.min() - 1.0) if ratio.size else float("nan"),
            "hot_voxel_max_pct": 100.0 * float(ratio.max() - 1.0) if ratio.size else float("nan"),
        })
    return out
