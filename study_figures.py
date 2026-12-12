"""Figures of a protocol study (protocol_study.run_study), as 300 dpi PNG and vector PDF.

Drawn with matplotlib's Agg canvas directly (no pyplot), so they can be made from a worker thread of the GUI.
Colour use: one fixed categorical order (Okabe-Ito, colour-blind safe) with a marker shape per series as a second
cue; one hue, light to dark, for magnitudes; two hues with a neutral grey midpoint for signed values.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

SERIES = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]     # fixed order, never cycled
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#1A1A1A", "#5F5F5F", "#D9D9D9"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#F4F8FC", "#9CC3E4", "#2F6FAE", "#0B2F5B"])
DIV = LinearSegmentedColormap.from_list("div_blue_orange", ["#1F5FA8", "#8FB4DB", "#EDEDED", "#E0A45A", "#A8560A"])
WIDE, NARROW = 7.2, 3.6          # inches: double and single journal column
SOURCES = ("measured", "combined", "simulated")
SRC_MARK = {"measured": "o", "combined": "s", "simulated": "^"}
SRC_WORD = {"measured": "Measured data (thinning)", "combined": "Combined neighbouring stops",
            "simulated": "Simulated from the smoothed projections"}


def _src(p) -> str:
    return p.get("source", "measured")


def _stem(base: str, source: str) -> str:
    return base if source == "measured" else f"{base}_{source}"


def _of(results: dict, source: str) -> list[dict]:
    return [p for p in results["protocols"] if p["kind"] == "even" and _src(p) == source]


def sources_in(results: dict) -> list[str]:
    return [x for x in SOURCES if any(_src(p) == x for p in results["protocols"])]


def _fig(w, h):
    fig = Figure(figsize=(w, h), dpi=300, constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(labelsize=7, colors=INK, width=0.6, length=3)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def _save(fig, out: Path, stem: str) -> str:
    fig.savefig(out / f"{stem}.png", dpi=300)
    fig.savefig(out / f"{stem}.pdf")
    return f"{stem}.png"


def _num(x, fmt="{:+.1f}"):
    return "n/a" if x is None or x != x else fmt.format(x)


# ---------------------------------------------------------------------- figure 1: the grid of protocols
def protocol_grid(out: Path, results: dict, source: str = "measured") -> str | None:
    prot = _of(results, source)
    if not prot:
        return None
    ref = results["reference"]
    full = ref["seconds_per_stop"]
    meas = source == "measured"
    col = lambda p: full if meas and p["dwell_fraction"] >= 1.0 else p["seconds_per_stop"]      # noqa: E731
    stops = sorted({p["stops"] for p in prot} | ({ref["stops"]} if meas else set()), reverse=True)
    secs = sorted({col(p) for p in prot} | ({full} if meas else set()), reverse=True)
    by = {(p["stops"], col(p)): p for p in prot}
    panels = [("voi_bias_mean_pct", "Mean VOI bias (%)", DIV, True, "{:+.1f}"),
              ("voi_bias_maxabs_pct", "Largest VOI bias, absolute (%)", SEQ, False, "{:.1f}"),
              ("voi_sd_corr_median_pct", "Median VOI noise SD (%)", SEQ, False, "{:.1f}"),
              ("nrmse_pct", "Voxel NRMSE in the active region (%)", SEQ, False, "{:.0f}")]
    fig = _fig(WIDE, 1.1 + 0.42 * max(len(stops), 2) * 2)          # room for the axis label when there is one row
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for ax, (key, title, cmap, signed, fmt) in zip(axes.ravel(), panels):
        a = np.full((len(stops), len(secs)), np.nan)
        for (s, t), p in by.items():
            a[stops.index(s), secs.index(t)] = p[key] if p[key] is not None else np.nan
        finite = a[np.isfinite(a)]
        hi = float(np.abs(finite).max()) if finite.size else 1.0
        hi = max(hi, 1e-6)
        norm = TwoSlopeNorm(0.0, -hi, hi) if signed else None
        im = ax.imshow(np.ma.masked_invalid(a), cmap=cmap, norm=norm, vmin=None if signed else 0.0,
                       vmax=None if signed else hi, aspect="auto")
        ax.set_facecolor("#F7F7F7")
        for i, s in enumerate(stops):
            for j, t in enumerate(secs):
                if meas and (s, t) == (ref["stops"], ref["seconds_per_stop"]):
                    ax.text(j, i, "reference", ha="center", va="center", fontsize=6, color=MUTED, style="italic")
                elif np.isfinite(a[i, j]):
                    dark = abs(a[i, j]) > 0.6 * hi
                    ax.text(j, i, fmt.format(a[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if dark else INK)
                elif (s, t) in by:
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color=MUTED)
        ax.set_xticks(range(len(secs)), [f"{t:.3g}" for t in secs])
        ax.set_yticks(range(len(stops)), [str(s) for s in stops])
        ax.set_xticks(np.arange(-0.5, len(secs)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(stops)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)          # 2 px surface gap between cells
        ax.tick_params(which="both", length=0, labelsize=7, colors=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=6, length=2)
        cb.outline.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds per stop", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gantry stops", fontsize=8)
    head = {"measured": "Each protocol against the reference (all stops, full dwell). Empty cells were not run; "
                        "n/a: noise is not measured at the full dwell.",
            "combined": "Combined neighbouring stops against the reference (all stops, acquired dwell).\nEmpty cells were "
                        "not run or cannot be made; n/a: noise is not measured when all counts are used.",
            "simulated": "Scans simulated from the smoothed projections against the simulated reference\n(the smoothed "
                         "projections, all stops, acquired dwell). Empty cells were not run."}[source]
    fig.suptitle(head, fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, _stem("fig1_protocol_grid", source))


# ---------------------------------------------------------------------- figure 2: bias by intensity band
def band_bias(out: Path, results: dict, source: str = "measured") -> str | None:
    bands = [r for r in results["regions"] if r["kind"] == "band"]
    prot = _of(results, source)
    if not bands or not prot:
        return None
    rows = {(s["protocol"], s["region"]): s for s in results["summary"] if s["kind"] == "band"}
    stop_counts = sorted({p["stops"] for p in prot}, reverse=True)[:4]
    secs = sorted({p["seconds_per_stop"] for p in prot}, reverse=True)
    shown = secs[:len(SERIES)]
    tol = results["settings"]["study"]["tol_bias_pct"]
    fig = _fig(WIDE, 2.9)
    axes = np.atleast_1d(fig.subplots(1, len(stop_counts), sharey=True))
    x = np.arange(len(bands))
    for ax, n in zip(axes, stop_counts):
        _style(ax)
        ax.axhspan(-tol, tol, color="#EFEFEF", zorder=0)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        for k, t in enumerate(shown):
            p = next((q for q in prot if q["stops"] == n and q["seconds_per_stop"] == t), None)
            if p is None:
                continue
            y = np.array([rows[(p["protocol"], b["region"])]["bias_pct"] for b in bands], float)
            e = np.array([rows[(p["protocol"], b["region"])]["bias_se_pct"] or np.nan for b in bands], float)
            ax.errorbar(x, y, yerr=np.where(np.isfinite(e), e, 0.0), color=SERIES[k], marker=MARKERS[k], markersize=4,
                        linewidth=1.2, elinewidth=0.7, capsize=1.5, markeredgecolor="white", markeredgewidth=0.5,
                        label=f"{t:g} s per stop")
        ax.set_xticks(x, [f"{b['lo_pct']:g}-{b['hi_pct']:g}" for b in bands], rotation=45, ha="right")
        ax.set_title(f"{n} stops", fontsize=8, color=INK, loc="left")
    fig.supxlabel("Reference intensity band (% of image maximum)", fontsize=8)
    axes[0].set_ylabel("Bias of the band total (%)", fontsize=8)
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    order = [f"{t:g} s per stop" for t in shown if f"{t:g} s per stop" in handles]
    fig.legend([handles[k] for k in order], order, loc="outside right center", fontsize=6.5, frameon=False)
    note = f"Grey band: +/-{tol:g} % tolerance. Bars: standard error over the draws."
    if len(secs) > len(shown):
        note += f" Showing the {len(shown)} longest of {len(secs)} dwell times."
    head = {"measured": "Bias against the reference", "combined": "Combined neighbouring stops: bias against the reference",
            "simulated": "Simulated scans: bias against the simulated reference"}[source]
    fig.suptitle(f"{head} by image intensity. Low bands are the low-count part of the image.\n" + note,
                 fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, _stem("fig2_bias_by_intensity_band", source))


# ---------------------------------------------------------------------- figure 3: VOIs by their count level
def voi_by_level(out: Path, results: dict, source: str = "measured") -> str | None:
    vois = [r for r in results["regions"] if r["kind"] == "voi" and r.get("peak_pct")]
    prot = _of(results, source)
    if len(vois) < 2 or not prot:
        return None
    n = max(p["stops"] for p in prot)
    series = sorted([p for p in prot if p["stops"] == n], key=lambda p: -p["seconds_per_stop"])[:len(SERIES)]
    rows = {(s["protocol"], s["region"]): s for s in results["summary"] if s["kind"] == "voi"}
    order = sorted(vois, key=lambda r: r["peak_pct"])
    x = np.arange(len(order), dtype=float)
    tol = results["settings"]["study"]
    fig = _fig(WIDE, 3.0)
    ax_b, ax_s = fig.subplots(1, 2, sharex=True)
    for ax in (ax_b, ax_s):
        _style(ax)
        ax.set_xticks(x, [f"{r['region'].replace('VOI ', '')}\n{r['peak_pct']:.0f}%" for r in order])
        ax.tick_params(axis="x", labelsize=6)
        for v in x[:-1] + 0.5:                                   # faint separators between the VOIs
            ax.axvline(v, color=GRID, linewidth=0.4)
    fig.supxlabel("VOI number and its peak in the reference (% of image maximum), lowest level first", fontsize=8)
    ax_b.axhspan(-tol["tol_bias_pct"], tol["tol_bias_pct"], color="#EFEFEF", zorder=0)
    ax_b.axhline(0, color=MUTED, linewidth=0.6)
    ax_s.axhline(tol["tol_sd_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    any_sd = False
    dodge = np.linspace(-0.25, 0.25, len(series)) if len(series) > 1 else [0.0]
    for k, p in enumerate(series):
        b = np.array([rows[(p["protocol"], r["region"])]["bias_pct"] for r in order], float)
        s = np.array([rows[(p["protocol"], r["region"])]["sd_corr_pct"] if rows[(p["protocol"], r["region"])]["sd_corr_pct"]
                      is not None else np.nan for r in order], float)
        kw = dict(color=SERIES[k], marker=MARKERS[k], markersize=4.5, linestyle="none", markeredgecolor="white",
                  markeredgewidth=0.5, label=f"{p['seconds_per_stop']:g} s per stop")
        ax_b.plot(x + dodge[k], b, **kw)
        if np.isfinite(s).any():
            ax_s.plot(x + dodge[k], s, **kw)
            any_sd = True
    ax_b.set_ylabel("Bias of the VOI total (%)", fontsize=8)
    ax_s.set_ylabel("Noise SD of the VOI total (%)", fontsize=8)
    ax_s.set_ylim(bottom=0)
    ax_b.set_title("Bias", fontsize=8, loc="left", color=INK)
    ax_s.set_title("Noise" if any_sd else "Noise (not measured: one draw)", fontsize=8, loc="left", color=INK)
    ax_b.legend(fontsize=6.5, frameon=False, loc="best")
    head = {"measured": "Each", "combined": "Combined neighbouring stops: each", "simulated": "Simulated scans: each"}[source]
    fig.suptitle(f"{head} hot-spot VOI at {n} stops. Grey band and dashed line: tolerance "
                 f"(+/-{tol['tol_bias_pct']:g} % bias, {tol['tol_sd_pct']:g} % SD).", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, _stem("fig3_voi_bias_and_noise_by_level", source))


# ---------------------------------------------------------------------- figure 4: bias and noise against counts
def _log_ticks(lo: float, hi: float) -> list[float]:
    """Round tick values for a logarithmic axis from lo to hi: the coarsest set that gives at least three."""
    import math
    ticks = []
    for subs in ((1,), (1, 3), (1, 2, 5), (1, 2, 3, 5, 7), (1, 1.5, 2, 3, 4, 5, 7)):
        ticks = [m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
                 for m in subs if lo <= m * 10.0 ** k <= hi]
        if len(ticks) >= 3:
            break
    return ticks


def versus_counts(out: Path, results: dict) -> str | None:
    """Worst VOI of every bed of every protocol against the counts per projection of that bed."""
    prot = [p for p in results["protocols"] if p.get("bed_voi")]
    if len(prot) < 2:
        return None
    stop_counts = sorted({p["stops"] for p in prot}, reverse=True)[:len(SERIES)]
    tol = results["settings"]["study"]
    fig = _fig(WIDE, 2.9)
    ax_b, ax_s = fig.subplots(1, 2, sharex=True)
    for ax in (ax_b, ax_s):
        _style(ax)
        ax.set_xscale("log")
    fig.supxlabel("Photopeak counts per projection in the bed that holds the VOIs", fontsize=8)
    ax_b.axhline(tol["tol_bias_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    ax_s.axhline(tol["tol_sd_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    srcs = sources_in(results)
    for k, n in enumerate(stop_counts):
        for src in srcs:
            pts = sorted((p["counts_per_proj_bed"][bed], v["bias_maxabs_pct"], v["sd_corr_max_pct"])
                         for p in prot if p["stops"] == n and _src(p) == src for bed, v in p["bed_voi"].items())
            if not pts:
                continue
            x = [q[0] for q in pts]
            kw = dict(color=SERIES[k], marker=SRC_MARK[src], markersize=4.5, linestyle="none", markeredgecolor="white",
                      markeredgewidth=0.5)
            ax_b.plot(x, [q[1] for q in pts], **kw)
            y = np.array([q[2] if q[2] is not None else np.nan for q in pts], float)
            if np.isfinite(y).any():
                ax_s.plot(x, y, **kw)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=SERIES[k], marker="o", linestyle="none", markersize=4.5, label=f"{n} stops")
            for k, n in enumerate(stop_counts)]
    if len(srcs) > 1:
        keys += [Line2D([], [], color=MUTED, marker=SRC_MARK[x], linestyle="none", markersize=4.5, label=x) for x in srcs]
    for ax in (ax_b, ax_s):                                        # a few round ticks, whatever the range
        ax.xaxis.set_major_locator(FixedLocator(_log_ticks(*ax_b.get_xlim())))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylabel("Largest VOI bias, absolute (%)", fontsize=8)
    ax_s.set_ylabel("Largest VOI noise SD (%)", fontsize=8)
    for ax in (ax_b, ax_s):
        ax.set_ylim(bottom=0)
    ax_b.set_title("Worst VOI bias", fontsize=8, loc="left", color=INK)
    ax_s.set_title("Worst VOI noise", fontsize=8, loc="left", color=INK)
    fig.legend(handles=keys, loc="outside right center", fontsize=6.5, frameon=False)
    fig.suptitle("One point per protocol and bed: the worst hot-spot VOI of the bed against the counts that bed collects. "
                 "Dashed lines: tolerance.", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig4_worst_voi_against_counts")


# ---------------------------------------------------------------------- figure 5: images
def image_panel(out: Path, results: dict, images: dict, max_panels: int = 8) -> str | None:
    if "Reference" not in images:
        return None
    prot = sorted(results["protocols"], key=lambda p: -p["scan_time_total_s"])
    fixed = ["Reference"] + (["Simulated reference"] if "Simulated reference" in images else [])
    if len(prot) > max_panels - len(fixed):              # spread over the range of scan times, keep the shortest
        idx = np.unique(np.round(np.linspace(0, len(prot) - 1, max_panels - len(fixed))).astype(int))
        prot = [prot[i] for i in idx]
    ref = images["Reference"]
    vmax = float(np.percentile(ref, 99.9)) or float(ref.max()) or 1.0
    names = fixed + [p["protocol"] for p in prot if p["protocol"] in images]
    nz, nx = ref.shape
    fig = _fig(min(WIDE, 0.95 * len(names) + 0.3), 0.95 * nz / nx + 0.8)
    axes = np.atleast_1d(fig.subplots(1, len(names)))
    by = {p["protocol"]: p for p in prot}
    for ax, name in zip(axes, names):
        ax.imshow(images[name], cmap="gray_r", vmin=0, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_axis_off()
        if name in fixed:                                 # three short lines: what, from which data, how long
            lines = (name.replace("Simulated reference", "Reference"), "simulated" if name != "Reference" else "measured", "100 % of time")
        else:
            src = _src(by[name])
            lines = (name.replace(f" ({src})", ""), src, f"{by[name]['scan_time_pct_of_reference']:.0f} % of time")
        ax.set_title("\n".join(lines), fontsize=5.5, color=INK)
    fig.suptitle("Coronal maximum-intensity projections, first draw of each protocol, one grey scale "
                 "(white = 0, black = 99.9th percentile of the reference).", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig5_images")


# ---------------------------------------------------------------------- figure 6: the data sources against each other
def source_check(out: Path, results: dict) -> str | None:
    """Combined and simulated protocols against the measured protocol with the same stops and dwell, VOI by VOI."""
    checks = [c for c in (results.get("checks") or []) if c.get("voi_pairs")]
    if not checks:
        return None
    srcs = [x for x in SOURCES[1:] if any(c["source"] == x for c in checks)]
    fig = _fig(WIDE, 3.2)
    ax_b, ax_s = fig.subplots(1, 2)
    lim_b = lim_s = 0.0
    any_sd = False
    for k, src in enumerate(srcs):
        pairs = [q for c in checks if c["source"] == src for q in c["voi_pairs"]]
        xb, yb = [q["bias_measured_pct"] for q in pairs], [q["bias_pct"] for q in pairs]
        kw = dict(color=SERIES[k], marker=SRC_MARK[src], markersize=4, linestyle="none", markeredgecolor="white",
                  markeredgewidth=0.4, alpha=0.9, label=src)
        ax_b.plot(xb, yb, **kw)
        lim_b = max([lim_b] + [abs(v) for v in xb + yb])
        sd = [(q["sd_measured_pct"], q["sd_pct"]) for q in pairs
              if q["sd_measured_pct"] is not None and q["sd_pct"] is not None
              and q["sd_measured_pct"] == q["sd_measured_pct"] and q["sd_pct"] == q["sd_pct"]]
        if sd:
            any_sd = True
            ax_s.plot([a for a, _ in sd], [b for _, b in sd], **kw)
            lim_s = max([lim_s] + [v for pair in sd for v in pair])
    for ax, lo, hi in ((ax_b, -1.08 * max(lim_b, 1.0), 1.08 * max(lim_b, 1.0)), (ax_s, 0.0, 1.08 * max(lim_s, 1.0))):
        _style(ax, grid="both")
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)), zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    ax_b.set_xlabel("VOI bias with measured data (%)", fontsize=8)
    ax_b.set_ylabel("VOI bias with the other data source (%)", fontsize=8)
    ax_s.set_xlabel("VOI noise SD with measured data (%)", fontsize=8)
    ax_s.set_ylabel("VOI noise SD with the other data source (%)", fontsize=8)
    ax_b.set_title("Bias", fontsize=8, loc="left", color=INK)
    ax_s.set_title("Noise" if any_sd else "Noise (no pair with measured noise on both sides)", fontsize=8, loc="left", color=INK)
    ax_b.legend(fontsize=6.5, frameon=False, loc="best")
    fig.suptitle("Check of the data sources: every hot-spot VOI of every protocol that was run both with measured data\n"
                 "and with another source, same stops and dwell. Points on the dashed line agree.",
                 fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig6_check_of_data_sources")


# ---------------------------------------------------------------------- figure 7: VOIs drawn on the short scan itself
OUTLINE_WORD = {"augmented": "drawn on the augmented image", "own": "drawn on the short scan's own image",
                "reference": "VOIs of the reference (fixed)"}
OUTLINE_STYLE = {"augmented": (SERIES[0], "o"), "own": (SERIES[1], "s"), "reference": (MUTED, "D")}


def _short(name: str) -> str:
    return name.replace(" stops x ", " x ")


def outline_check(out: Path, results: dict) -> str | None:
    o = results.get("outline")
    if not o:
        return None
    rows = [r for r in o["protocols"] if r["protocol"] != "Reference"]
    names = list(dict.fromkeys(r["protocol"] for r in rows))             # longest scan first, as in the tables
    if not names:
        return None
    by = {(r["protocol"], r["outline_on"]): r for r in rows}
    x = np.arange(len(names), dtype=float)
    n_iso = o.get("isolated_vois", 0)
    pre = "isolated_" if n_iso else ""                    # the isolated hot spots when there are any: they are lesion-like
    panels = [(pre + "found_pct", "Reference VOIs found (%)", ("augmented", "own")),
              (pre + "dice_mean", "Overlap with the reference VOI (Dice)", ("augmented", "own")),
              (pre + "workflow_bias_maxabs_pct", "Largest error of a VOI total (%)", ("augmented", "own", "reference"))]
    fig = _fig(WIDE, 3.1)
    axes = fig.subplots(1, 3)
    for ax, (key, title, methods) in zip(axes, panels):
        _style(ax)
        dodge = np.linspace(-0.2, 0.2, len(methods))
        for d, m in zip(dodge, methods):
            y = np.array([v if (v := by.get((n, m), {}).get(key)) is not None else np.nan for n in names], float)
            color, marker = OUTLINE_STYLE[m]
            ax.plot(x + d, y, color=color, marker=marker, markersize=4.5, linestyle="none", markeredgecolor="white",
                    markeredgewidth=0.5)
        for v in x[:-1] + 0.5:
            ax.axvline(v, color=GRID, linewidth=0.4)
        ax.set_xticks(x, [_short(n) for n in names], rotation=45, ha="right")
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(0, 1.02)
    axes[2].axhline(results["settings"]["study"]["tol_bias_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=OUTLINE_STYLE[m][0], marker=OUTLINE_STYLE[m][1], linestyle="none",
                               markersize=4.5, label=OUTLINE_WORD[m]) for m in ("augmented", "own", "reference")],
               loc="outside lower center", ncols=3, fontsize=6.5, frameon=False)
    which = (f"the {n_iso} isolated hot-spot VOI{'' if n_iso == 1 else 's'} of the reference" if n_iso
             else f"all {o['vois']} reference VOIs (none is an isolated hot spot)")
    fig.suptitle("VOIs drawn anew on every short scan, numbers taken from the short scan inside them, compared with\n"
                 f"{which} and the reference totals.\nProtocols from the longest scan (left) to the shortest. "
                 "Dashed line: bias tolerance.", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig7_outline_check")


# ---------------------------------------------------------------------- figure 8: short scans and their augmented images
def augmented_panel(out: Path, results: dict, images: dict, max_panels: int = 7) -> str | None:
    tag = " [augmented]"
    prot = [p for p in sorted(results["protocols"], key=lambda p: -p["scan_time_total_s"])
            if p["protocol"] in images and p["protocol"] + tag in images]
    if not prot or "Reference" not in images or "Simulated reference" not in images:
        return None
    if len(prot) > max_panels - 1:
        prot = [prot[i] for i in np.unique(np.round(np.linspace(0, len(prot) - 1, max_panels - 1)).astype(int))]
    ref = images["Reference"]
    vmax = float(np.percentile(ref, 99.9)) or float(ref.max()) or 1.0
    cols = [("Reference", "Reference", "Simulated reference", 100.0)] + \
           [(_short(p["protocol"]), p["protocol"], p["protocol"] + tag, p["scan_time_pct_of_reference"]) for p in prot]
    nz, nx = ref.shape
    fig = _fig(min(WIDE, 0.95 * len(cols) + 0.5), 2 * 0.95 * nz / nx + 0.8)
    axes = np.atleast_2d(fig.subplots(2, len(cols)))
    for k, (label, plain, aug, pct) in enumerate(cols):
        for row, name in enumerate((plain, aug)):
            ax = axes[row, k]
            ax.imshow(images[name], cmap="gray_r", vmin=0, vmax=vmax, aspect="equal", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0, k].set_title(f"{label}\n{pct:.0f} % of time", fontsize=5.5, color=INK)
    axes[0, 0].set_ylabel("Reconstruction", fontsize=6.5, color=INK)
    axes[1, 0].set_ylabel("Augmented", fontsize=6.5, color=INK)
    fig.suptitle("Coronal maximum-intensity projections of the first draw: the reconstruction (top) and the augmented "
                 "image\nof the same scan (bottom), one grey scale (white = 0, black = 99.9th percentile of the reference).",
                 fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig8_augmented_images")


CAPTIONS = {
    "fig1_protocol_grid.png": "Each tested protocol against the reference, by number of gantry stops and seconds per stop: "
                              "mean bias of the hot-spot VOI totals, the largest absolute VOI bias, the median VOI noise "
                              "standard deviation (corrected for the shared data), and the voxel NRMSE in the active region.",
    "fig2_bias_by_intensity_band.png": "Bias of the total reconstructed counts in bands of reference intensity. The low "
                                       "bands hold the low-count voxels. One panel per number of gantry stops; error bars "
                                       "are the standard error over the thinning realizations.",
    "fig3_voi_bias_and_noise_by_level.png": "Bias and noise standard deviation of each hot-spot VOI total, with the VOIs "
                                            "ordered by their peak in the reference image, for the largest number of "
                                            "gantry stops tested.",
    "fig4_worst_voi_against_counts.png": "Largest absolute VOI bias and largest VOI noise standard deviation in each bed "
                                         "of each protocol against the photopeak counts per projection of that bed. "
                                         "Colour gives the number of gantry stops and marker shape the data source.",
    "fig5_images.png": "Coronal maximum-intensity projections of the reference and of the first realization of the "
                       "protocols, on a common grey scale.",
    "fig6_check_of_data_sources.png": "Agreement of the combined-stop and simulated data with the measured data for "
                                      "protocols that were run with both: bias and noise standard deviation of each "
                                      "hot-spot VOI total. Each source is expressed relative to its own reference.",
}
CAPTIONS.update({
    "fig7_outline_check.png": "Outline check for the isolated hot-spot VOIs of the reference (all VOIs when none was "
                              "isolated). Hot-spot VOIs were drawn on the augmented image or on the own image of every "
                              "realization of each measured protocol, and the total of that realization inside the drawn VOI "
                              "was compared with the reference total of the paired reference VOI. Left: share of the "
                              "reference VOIs that a drawn VOI overlapped. Centre: mean Dice coefficient of the pairs. "
                              "Right: largest absolute mean error of a VOI total, with the VOIs of the reference applied "
                              "unchanged for comparison.",
    "fig8_augmented_images.png": "Coronal maximum-intensity projections of the first realization of the measured protocols "
                                 "(top) and of the augmented image reconstructed from the smoothed projections of the same "
                                 "realization (bottom), on a common grey scale.",
})
SOURCE_CAPTION = {
    "combined": " Protocols made by combining the counts of neighbouring gantry stops, compared with the reference.",
    "simulated": " Protocols simulated as Poisson draws from the smoothed projections, compared with the simulated "
                 "reference; the standard deviation is that of independent draws.",
}


def caption(name: str) -> str:
    for src, extra in SOURCE_CAPTION.items():
        if name.endswith(f"_{src}.png"):
            return CAPTIONS.get(name.replace(f"_{src}.png", ".png"), "") + extra
    return CAPTIONS.get(name, "")


def make_all(out, results: dict, images: dict) -> list[str]:
    out = Path(out)
    srcs = sources_in(results)
    figs = [f(out, results, x) for f in (protocol_grid, band_bias, voi_by_level) for x in srcs]
    figs += [versus_counts(out, results), image_panel(out, results, images), source_check(out, results),
             outline_check(out, results), augmented_panel(out, results, images)]
    return [f for f in figs if f]
