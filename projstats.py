"""Count statistics of SPECT projection data.

A *projection* here is one frame of the acquisition: one detector head at one gantry stop, in one energy window.  A
*stop* collects the projections of all heads acquired together.  Everything is plain counts as stored in the file (no
decay, dead-time or sensitivity correction).
"""
from __future__ import annotations

import numpy as np

from spect_io import ProjectionSet


def projection_counts(ps: ProjectionSet, window: int = 0) -> np.ndarray:
    """(n_det, n_view) total counts of every projection of one energy window."""
    frames = ps.index[window]                                       # (n_det, n_view) -> frame number
    tot = ps.counts.reshape(ps.counts.shape[0], -1).sum(axis=1, dtype=np.int64)
    return tot[frames]


def window_role(ps: ProjectionSet, window: int, photopeak: int = 0, scatter: int = 1) -> str:
    if window == photopeak:
        return "photopeak"
    if window == scatter and ps.n_win > 1:
        return "scatter"
    return "other"


def window_stats(ps: ProjectionSet, photopeak: int = 0, scatter: int = 1) -> list[dict]:
    """One dict per energy window of a projection set.

    total            counts in the window, all heads and stops
    per_head         list, counts of each head
    proj_mean/min/max   counts per projection (one head at one stop)
    stop_mean        counts per gantry stop (all heads together)
    max_pixel        largest single pixel value
    rate_cps         counts per second, all heads together (total / (stops * dwell)); None if the dwell is unknown
    """
    dwell = ps.frame_duration_ms / 1000.0 if ps.frame_duration_ms else None
    out = []
    for w in range(ps.n_win):
        c = projection_counts(ps, w)
        win = ps.windows[w]
        total = int(c.sum())
        out.append({
            "bed": ps.name, "window": w + 1, "window_name": win.name or "window", "role": window_role(ps, w, photopeak, scatter),
            "kev_lower": float(win.lower), "kev_upper": float(win.upper),
            "heads": ps.n_det, "stops": ps.n_view, "projections": int(c.size), "dwell_s": dwell,
            "total": total, "per_head": [int(x) for x in c.sum(axis=1)],
            "proj_mean": float(c.mean()), "proj_min": int(c.min()), "proj_max": int(c.max()),
            "stop_mean": float(c.sum(axis=0).mean()),
            "max_pixel": int(ps.counts[ps.index[w].ravel()].max()),
            "rate_cps": total / (ps.n_view * dwell) if dwell else None,
        })
    return out


def selection_counts(ps: ProjectionSet, stops, dwell_frac: float = 1.0, window: int = 0) -> float:
    """Counts a scan of only `stops` (0-based) would hold at `dwell_frac` of the acquired dwell (expected value)."""
    stops = np.asarray(stops, int)
    if stops.size == 0:
        return 0.0
    return float(projection_counts(ps, window)[:, stops].sum()) * float(dwell_frac)


CSV_FIELDS = ["bed", "window", "window_name", "role", "kev_lower", "kev_upper", "heads", "stops", "projections", "dwell_s",
              "total", "per_head", "proj_mean", "proj_min", "proj_max", "stop_mean", "max_pixel", "rate_cps"]


def csv_rows(sets: list[ProjectionSet], photopeak: int = 0, scatter: int = 1) -> list[dict]:
    """window_stats of every set, flattened for csv.DictWriter(fieldnames=CSV_FIELDS)."""
    rows = []
    for ps in sets:
        for r in window_stats(ps, photopeak, scatter):
            rows.append({**r, "per_head": " / ".join(str(x) for x in r["per_head"])})
    return rows
