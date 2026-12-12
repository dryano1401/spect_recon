"""VOI metrics for judging how far acquisition time can be cut.

All volumes here are *rates* (counts/s per voxel, or Bq/mL when a calibration is given) so that thinned and
full-count reconstructions are directly comparable.

Statistics note
---------------
Thinning realizations are all drawn from the same measured data N.  Conditional on N, a metric M of a level-p
reconstruction has variance (1 - p) * V_p, where V_p is the variance an *independent* acquisition at that level would
show (first-order, linear-response argument: K = pN + sqrt(Np(1-p)) * xi).  The spread across realizations therefore
under-reports the true noise, and the true SD is estimated as SD_realizations / sqrt(1 - p).  The reference (full
count) reconstruction carries its own noise, which no thinning study can remove.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi


def make_vois(ref: np.ndarray, thresholds=(0.4,), largest_component: bool = False) -> dict[str, np.ndarray]:
    """Threshold VOIs (fraction of the reference maximum) on the reference reconstruction."""
    vois: dict[str, np.ndarray] = {}
    peak = float(ref.max())
    for t in thresholds:
        mask = ref >= t * peak
        if largest_component and mask.any():
            lab, n = ndi.label(mask)
            sizes = ndi.sum(mask, lab, range(1, n + 1))
            mask = lab == (1 + int(np.argmax(sizes)))
        vois[f"VOI>={t * 100:g}%max"] = mask
    return vois


def voi_bbox_rows(mask: np.ndarray, margin: int) -> tuple[int, int]:
    """First/last axial index touched by the mask, widened by `margin`, as a half-open range clipped to the volume."""
    z = np.flatnonzero(mask.any(axis=(1, 2)))
    return max(int(z.min()) - margin, 0), min(int(z.max()) + 1 + margin, mask.shape[0])


def measure(vol: np.ndarray, ref: np.ndarray, mask: np.ndarray, voxel_ml: float) -> dict:
    v, r = vol[mask], ref[mask]
    denom = float(np.sqrt((r ** 2).mean())) or 1.0
    mean = float(v.mean())
    return {
        "voxels": int(mask.sum()),
        "total": float(v.sum()),                 # sum over the VOI (rate units x voxels)
        "mean": mean,
        "max": float(v.max()),
        "cov_pct": 100.0 * float(v.std()) / mean if mean > 0 else float("nan"),   # spread of the voxels in the VOI
        "nrmse_pct": 100.0 * float(np.sqrt(((v - r) ** 2).mean())) / denom,
        "volume_ml": float(mask.sum() * voxel_ml),
    }


def summarize(rows: list[dict], ref_rows: dict) -> list[dict]:
    """Group per-realization rows by (bed, voi, level) and add bias / noise / total-error columns.

    rows:     dicts with bed, voi, retain (0-1), time_per_view_s, realization, total, nrmse_pct
    ref_rows: {(bed, voi): reference total}
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["bed"], r["voi"], r["retain"])].append(r)
    out = []
    for (bed, voi, p), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2])):
        ref = ref_rows.get((bed, voi))
        tot = np.array([x["total"] for x in g], dtype=float)
        n = len(tot)
        if not ref:
            continue
        bias = 100.0 * (tot.mean() / ref - 1.0)
        sd_cond = 100.0 * (tot.std(ddof=1) / ref) if n > 1 else float("nan")
        sd_true = sd_cond / math.sqrt(1.0 - p) if (n > 1 and p < 0.999) else float("nan")
        total_err = math.sqrt(bias ** 2 + sd_true ** 2) if not math.isnan(sd_true) else float("nan")
        out.append({
            "bed": bed, "voi": voi, "retain_pct": 100.0 * p, "time_per_view_s": g[0]["time_per_view_s"],
            "n_real": n, "bias_pct": bias, "sd_realizations_pct": sd_cond, "sd_true_est_pct": sd_true,
            "total_error_pct": total_err, "nrmse_pct": float(np.mean([x["nrmse_pct"] for x in g])),
            "voxel_cov_pct": float(np.mean([x.get("cov_pct", float("nan")) for x in g])),
        })
    return out


def smallest_acceptable(summary: list[dict], bed, voi, max_bias_pct: float, max_sd_pct: float):
    """Shortest tested time per view whose |bias| and estimated true SD are both within tolerance (and every longer
    time is also within tolerance, so a lucky isolated level does not count)."""
    rows = sorted((r for r in summary if r["bed"] == bed and r["voi"] == voi and not math.isnan(r["sd_true_est_pct"])),
                  key=lambda r: -r["time_per_view_s"])
    best = None
    for r in rows:
        if abs(r["bias_pct"]) <= max_bias_pct and r["sd_true_est_pct"] <= max_sd_pct:
            best = r
        else:
            break
    return best
