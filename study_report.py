"""REPORT.md of a protocol study: summary, methods text, result tables, figure captions, limitations."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import study_figures


def _f(x, fmt="{:.1f}"):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else fmt.format(x)


def _time(s: float) -> str:
    return f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


def _commit() -> str:
    here = Path(__file__).resolve().parent
    try:
        r = subprocess.run(["git", "-c", f"safe.directory={here.as_posix()}", "rev-parse", "--short", "HEAD"], cwd=here,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def best_protocol(results: dict) -> dict | None:
    """Shortest scan whose hot-spot VOIs are all within the tolerance (noise must have been measured)."""
    ok = [p for p in results["protocols"] if p["all_vois_within_tolerance"] and p["noise_measured"]]
    return min(ok, key=lambda p: p["scan_time_total_s"]) if ok else None


def methods_text(results: dict) -> str:
    s, st = results["settings"], results["settings"]["study"]
    ref = results["reference"]
    n_bed, n_prot = len(s["beds"]), len(results["protocols"])
    corr = ", ".join(s["corrections"]) if s["corrections"] else "no corrections"
    pp = s["energy_windows"][0]["kev"] if s["energy_windows"] else None
    window = f" The photopeak window was {pp[0]:g} to {pp[1]:g} keV." if pp else ""
    draws = max(p["draws"] for p in results["protocols"])
    paras = [
        f"Projection data were acquired with {s['heads']} detector head{'s' if s['heads'] != 1 else ''} at "
        f"{s['stops_acquired']} gantry stops and {s['dwell_acquired_s']:.2f} s per stop for each of {n_bed} bed "
        f"position{'s' if n_bed != 1 else ''}, on a {s['matrix'][0]} x {s['matrix'][1]} matrix with {s['voxel_mm']:.2f} mm "
        f"pixels.{window} Reduced acquisitions were generated from the acquired projections. Gantry stops that a protocol "
        f"did not use were removed, and shorter dwell times were produced by binomial thinning, in which each recorded "
        f"count was retained with a probability equal to the ratio of the reduced dwell to the acquired dwell. Thinning "
        f"of Poisson-distributed counts yields Poisson-distributed counts, so the reduced data have the count statistics "
        f"of a scan acquired at the shorter dwell. All energy windows were thinned together so that the scatter estimate "
        f"carried the noise of the reduced acquisition.",

        f"All data were reconstructed with OSEM ({s['osem']['iterations']} iterations, {s['osem']['subsets']} subsets) "
        f"with {corr}, followed by a {s['postfilter']} post-filter. Each bed position was reconstructed separately on a "
        f"{s['voxel_mm']:.2f} mm grid and the beds were joined into a single volume of {s['slices']} slices, with "
        f"overlapping slices cross-faded. The reference image was the reconstruction of all {s['stops_acquired']} stops at "
        f"the acquired dwell ({_time(ref['scan_time_bed_s'])} per bed).",

        f"{n_prot} reduced protocol{'s were' if n_prot != 1 else ' was'} evaluated (Table 1). For protocols with a reduced "
        f"dwell, {draws} independent thinning realization{'s were' if draws != 1 else ' was'} reconstructed. Regions were "
        f"defined once on the reference image after smoothing with a {st['region_smooth_mm']:g} mm Gaussian filter and were "
        f"applied unchanged to every reconstruction. Volumes of interest (VOIs) were grown around local maxima of the "
        f"smoothed reference that reached at least {st['voi_min_peak_pct']:g}% of the image maximum, and included the "
        f"connected voxels at or above {100 * st['voi_peak_frac']:g}% of the local peak within {st['voi_radius_mm']:g} mm "
        f"(at most {st['voi_max']} VOIs, each at least {st['voi_min_ml']:g} mL). Intensity bands were defined as ranges of "
        f"the smoothed reference relative to its maximum in order to separate the low-count from the high-count parts of "
        f"the image. The active region comprised the voxels at or above {st['active_pct']:g}% of the maximum.",

        f"For each region the total reconstructed counts were compared with the reference. Bias was calculated as the mean "
        f"percent difference from the reference over the realizations. The standard deviation over the realizations was "
        f"divided by sqrt(1 - p), where p is the ratio of the reduced dwell to the acquired dwell, because realizations "
        f"drawn from one measured data set share its noise and under-report the variability of independent acquisitions by "
        f"that factor. Voxel-wise agreement with the reference was summarized by the normalized root-mean-square error "
        f"(NRMSE, relative to the mean of the reference) and the Pearson correlation coefficient in the active region. A "
        f"VOI was considered within tolerance when its absolute bias did not exceed {st['tol_bias_pct']:g}% and its "
        f"standard deviation did not exceed {st['tol_sd_pct']:g}%.",
    ]
    return "\n\n".join(paras)


LIMITATIONS = (
    "Limitations exist with this analysis. Firstly, the reference image contains the noise of the acquired scan, and bias "
    "is expressed relative to that image and not to a known activity. Secondly, every reduced data set is a subset of the "
    "same acquisition, so the protocols are not independent of the reference, and the correction applied to the standard "
    "deviation is a first-order one. Thirdly, the regions were defined automatically from the reference image and are not "
    "anatomical organ or lesion contours. Fourthly, protocols that keep the full acquired dwell have a single realization, "
    "so their noise was not measured. Fifthly, scan times are the number of stops multiplied by the dwell and exclude "
    "gantry motion between stops and bed moves. Sixthly, no dead-time or decay correction was applied, and the results "
    "describe one acquisition; they should be repeated on further scans before a protocol is changed."
)


def write(out, results: dict, figures: list[str]) -> Path:
    out = Path(out)
    s, st, ref = results["settings"], results["settings"]["study"], results["reference"]
    prot = results["protocols"]
    L = ["# Protocol study: acquisition time and number of projections against the full acquisition", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} with spect_recon (commit {_commit()}). "
         f"Beds: {', '.join(s['beds'])}. No patient-identifying information is contained in this folder's files.", ""]

    # ---- summary
    L += ["## Summary", ""]
    best = best_protocol(results)
    tol = f"absolute bias at most {st['tol_bias_pct']:g}% and standard deviation at most {st['tol_sd_pct']:g}%"
    n_voi = prot[0]["vois"] if prot else 0
    if best:
        L.append(f"The shortest tested protocol that kept all {n_voi} hot-spot VOIs within tolerance ({tol}) was "
                 f"**{best['protocol']}**: {_time(best['scan_time_bed_s'])} per bed, "
                 f"{best['scan_time_pct_of_reference']:.0f}% of the reference scan time, with a largest absolute VOI bias of "
                 f"{_f(best['voi_bias_maxabs_pct'])}% and a largest VOI standard deviation of {_f(best['voi_sd_corr_max_pct'])}%.")
    else:
        L.append(f"No tested protocol with measured noise kept all {n_voi} hot-spot VOIs within tolerance ({tol}). "
                 f"Table 1 lists how many VOIs each protocol kept within it.")
    lows = sorted(prot, key=lambda p: p["counts_per_proj_min_bed"])
    if lows:
        lo = lows[0]
        L.append(f"The lowest-count protocol was {lo['protocol']}, with {lo['counts_per_proj_min_bed']:,.0f} photopeak counts "
                 f"per projection in the lowest-count bed; its whole-image total differed from the reference by "
                 f"{_f(lo['whole_image_bias_pct'], '{:+.1f}')}% and its largest absolute VOI bias was "
                 f"{_f(lo['voi_bias_maxabs_pct'])}%.")
    L.append("")

    # ---- table 1
    L += ["**Table 1.** Protocols, longest scan first. Counts are photopeak counts summed over all beds. Bias is relative "
          "to the reference; SD is the standard deviation over the realizations, corrected for the shared data.", ""]
    hdr = ["Protocol", "Scan time per bed", "% of reference time", "Photopeak counts", "Counts per projection, lowest bed",
           "Whole-image bias %", "Mean VOI bias %", "Largest abs. VOI bias %", "Median VOI SD %", "Largest VOI SD %",
           "NRMSE %", "VOIs within tolerance"]
    rows = [["Reference", _time(ref["scan_time_bed_s"]), "100", f"{ref['counts_total']:,.0f}",
             f"{ref['counts_per_proj_min_bed']:,.0f}", "0", "0", "0", "n/a", "n/a", "0", "n/a"]]
    for p in prot:
        rows.append([p["protocol"], _time(p["scan_time_bed_s"]), f"{p['scan_time_pct_of_reference']:.0f}",
                     f"{p['counts_total']:,.0f}", f"{p['counts_per_proj_min_bed']:,.0f}",
                     _f(p["whole_image_bias_pct"], "{:+.1f}"), _f(p["voi_bias_mean_pct"], "{:+.1f}"),
                     _f(p["voi_bias_maxabs_pct"]), _f(p["voi_sd_corr_median_pct"]), _f(p["voi_sd_corr_max_pct"]),
                     _f(p["nrmse_pct"], "{:.0f}"), f"{p['vois_within_tolerance']} of {p['vois']}"])
    L += [_table(hdr, rows), ""]

    # ---- methods
    L += ["## Methods", "", methods_text(results), ""]

    # ---- results by region
    L += ["## Results by region", ""]
    names = [p["protocol"] for p in prot]
    by = {(x["protocol"], x["region"]): x for x in results["summary"]}

    def cell(pn, rn, sd=True):
        x = by[(pn, rn)]
        b = _f(x["bias_pct"], "{:+.1f}")
        return b if not sd or x["sd_corr_pct"] is None or x["sd_corr_pct"] != x["sd_corr_pct"] else f"{b} ({x['sd_corr_pct']:.1f})"

    for kind, title, lead in (
            ("band", "Table 2. Intensity bands of the reference (% of its maximum)", "Reference total"),
            ("voi", "Table 3. Hot-spot VOIs, strongest first", "Peak, % of max"),
            ("bed", "Table 4. Bed positions", "Reference total")):
        regs = [r for r in results["regions"] if r["kind"] == kind]
        if not regs:
            continue
        L += [f"**{title}.** Bias % of the region total, with the corrected SD % in parentheses where it was measured.", ""]
        hdr = ["Region", "Volume, mL", lead] + names
        rows = []
        for r in regs:
            lead_v = f"{r['peak_pct']:.1f}" if kind == "voi" and r.get("peak_pct") is not None else f"{r['ref_total']:,.0f}"
            rows.append([r["region"], f"{r['volume_ml']:,.0f}", lead_v] + [cell(n, r["region"]) for n in names])
        L += [_table(hdr, rows), ""]
    whole = [r for r in results["regions"] if r["kind"] in ("whole", "active")]
    if whole:
        L += ["**Table 5.** Whole image and active region.", "",
              _table(["Region", "Volume, mL", "Reference total"] + names,
                     [[r["region"], f"{r['volume_ml']:,.0f}", f"{r['ref_total']:,.0f}"] + [cell(n, r["region"]) for n in names]
                      for r in whole]), ""]

    # ---- figures
    if figures:
        L += ["## Figures", "", "Each figure is saved as a 300 dpi PNG and a vector PDF with the same name.", ""]
        for i, f in enumerate(figures, 1):
            L += [f"![Figure {i}]({f})", "", f"**Figure {i}.** {study_figures.CAPTIONS.get(f, '')}", ""]

    # ---- limitations and files
    L += ["## Limitations", "", LIMITATIONS, ""]
    if s.get("plan_notes"):
        L += ["Notes from joining the beds: " + "; ".join(s["plan_notes"]) + ".", ""]
    L += ["## Files", "",
          "- `protocols.csv`: one row per protocol (Table 1 with all columns, counts per bed).",
          "- `regions.csv`: the regions, their size and reference values.",
          "- `region_results.csv`: bias, SD, corrected SD and total error of every region for every protocol.",
          "- `draws.csv`: the value of every region in every realization.",
          "- `results.json`: everything above with the settings (seed "
          f"{st['seed']}, {st['realizations']} realizations), for reproduction.",
          "- `images.npz`: the coronal projections shown in the image figure.",
          "- `cache/`: finished reconstructions' measurements, so the study can be continued or extended.", ""]
    path = out / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
