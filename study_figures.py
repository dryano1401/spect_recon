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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

SERIES = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]     # fixed order, never cycled
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#1A1A1A", "#5F5F5F", "#D9D9D9"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#F4F8FC", "#9CC3E4", "#2F6FAE", "#0B2F5B"])
DIV = LinearSegmentedColormap.from_list("div_blue_orange", ["#1F5FA8", "#8FB4DB", "#EDEDED", "#E0A45A", "#A8560A"])
WIDE, NARROW = 7.2, 3.6          # inches: double and single journal column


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
def protocol_grid(out: Path, results: dict) -> str | None:
    prot = [p for p in results["protocols"] if p["kind"] == "even"]
    if not prot:
        return None
    ref = results["reference"]
    full = ref["seconds_per_stop"]
    col = lambda p: full if p["dwell_fraction"] >= 1.0 else p["seconds_per_stop"]      # noqa: E731
    stops = sorted({p["stops"] for p in prot} | {ref["stops"]}, reverse=True)
    secs = sorted({col(p) for p in prot} | {full}, reverse=True)
    by = {(p["stops"], col(p)): p for p in prot}
    panels = [("voi_bias_mean_pct", "Mean VOI bias (%)", DIV, True, "{:+.1f}"),
              ("voi_bias_maxabs_pct", "Largest VOI bias, absolute (%)", SEQ, False, "{:.1f}"),
              ("voi_sd_corr_median_pct", "Median VOI noise SD (%)", SEQ, False, "{:.1f}"),
              ("nrmse_pct", "Voxel NRMSE in the active region (%)", SEQ, False, "{:.0f}")]
    fig = _fig(WIDE, 1.1 + 0.42 * len(stops) * 2)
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
                if (s, t) == (ref["stops"], ref["seconds_per_stop"]):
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
    fig.suptitle("Each protocol against the reference (all stops, full dwell). Empty cells were not run; "
                 "n/a: noise is not measured at the full dwell.", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig1_protocol_grid")


# ---------------------------------------------------------------------- figure 2: bias by intensity band
def band_bias(out: Path, results: dict) -> str | None:
    bands = [r for r in results["regions"] if r["kind"] == "band"]
    prot = [p for p in results["protocols"] if p["kind"] == "even"]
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
    fig.suptitle("Bias against the reference by image intensity: low bands are the low-count part of the image.\n" + note,
                 fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig2_bias_by_intensity_band")


# ---------------------------------------------------------------------- figure 3: VOIs by their count level
def voi_by_level(out: Path, results: dict) -> str | None:
    vois = [r for r in results["regions"] if r["kind"] == "voi" and r.get("peak_pct")]
    prot = [p for p in results["protocols"] if p["kind"] == "even"]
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
    fig.suptitle(f"Each hot-spot VOI at {n} stops. Grey band and dashed line: tolerance "
                 f"(+/-{tol['tol_bias_pct']:g} % bias, {tol['tol_sd_pct']:g} % SD).", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig3_voi_bias_and_noise_by_level")


# ---------------------------------------------------------------------- figure 4: bias and noise against counts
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
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.supxlabel("Photopeak counts per projection in the bed that holds the VOIs", fontsize=8)
    ax_b.axhline(tol["tol_bias_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    ax_s.axhline(tol["tol_sd_pct"], color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    for k, n in enumerate(stop_counts):
        pts = sorted((p["counts_per_proj_bed"][bed], v["bias_maxabs_pct"], v["sd_corr_max_pct"])
                     for p in prot if p["stops"] == n for bed, v in p["bed_voi"].items())
        x = [q[0] for q in pts]
        kw = dict(color=SERIES[k], marker=MARKERS[k], markersize=4.5, linestyle="none", markeredgecolor="white",
                  markeredgewidth=0.5, label=f"{n} stops")
        ax_b.plot(x, [q[1] for q in pts], **kw)
        y = np.array([q[2] if q[2] is not None else np.nan for q in pts], float)
        if np.isfinite(y).any():
            ax_s.plot(x, y, **kw)
    ax_b.set_ylabel("Largest VOI bias, absolute (%)", fontsize=8)
    ax_s.set_ylabel("Largest VOI noise SD (%)", fontsize=8)
    for ax in (ax_b, ax_s):
        ax.set_ylim(bottom=0)
    ax_b.set_title("Worst VOI bias", fontsize=8, loc="left", color=INK)
    ax_s.set_title("Worst VOI noise", fontsize=8, loc="left", color=INK)
    ax_b.legend(fontsize=6.5, frameon=False, loc="best")
    fig.suptitle("One point per protocol and bed: the worst hot-spot VOI of the bed against the counts that bed collects. "
                 "Dashed lines: tolerance.", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig4_worst_voi_against_counts")


# ---------------------------------------------------------------------- figure 5: images
def image_panel(out: Path, results: dict, images: dict, max_panels: int = 8) -> str | None:
    if "Reference" not in images:
        return None
    prot = sorted(results["protocols"], key=lambda p: -p["scan_time_total_s"])
    if len(prot) > max_panels - 1:                       # spread over the range of scan times, keep the shortest
        idx = np.unique(np.round(np.linspace(0, len(prot) - 1, max_panels - 1)).astype(int))
        prot = [prot[i] for i in idx]
    ref = images["Reference"]
    vmax = float(np.percentile(ref, 99.9)) or float(ref.max()) or 1.0
    names = ["Reference"] + [p["protocol"] for p in prot if p["protocol"] in images]
    nz, nx = ref.shape
    fig = _fig(min(WIDE, 0.95 * len(names) + 0.3), 0.95 * nz / nx + 0.7)
    axes = np.atleast_1d(fig.subplots(1, len(names)))
    by = {p["protocol"]: p for p in prot}
    for ax, name in zip(axes, names):
        ax.imshow(images[name], cmap="gray_r", vmin=0, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_axis_off()
        sub = "100 % of scan time" if name == "Reference" else f"{by[name]['scan_time_pct_of_reference']:.0f} % of scan time"
        ax.set_title(f"{name}\n{sub}", fontsize=6, color=INK)
    fig.suptitle("Coronal maximum-intensity projections, first draw of each protocol, one grey scale "
                 "(white = 0, black = 99.9th percentile of the reference).", fontsize=7, color=MUTED, x=0.01, ha="left")
    return _save(fig, out, "fig5_images")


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
                                         "of each protocol against the photopeak counts per projection of that bed.",
    "fig5_images.png": "Coronal maximum-intensity projections of the reference and of the first realization of the "
                       "protocols, on a common grey scale.",
}


def make_all(out, results: dict, images: dict) -> list[str]:
    out = Path(out)
    figs = [protocol_grid(out, results), band_bias(out, results), voi_by_level(out, results), versus_counts(out, results),
            image_panel(out, results, images)]
    return [f for f in figs if f]
