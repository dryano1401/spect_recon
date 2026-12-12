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
    measured = [p for p in ok if p.get("source", "measured") == "measured"]
    if any(p.get("source", "measured") == "measured" for p in results["protocols"]):
        ok = measured                       # the other data sources support the measured result, they do not replace it
    return min(ok, key=lambda p: p["scan_time_total_s"]) if ok else None


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


def source_paragraphs(results: dict) -> list[str]:
    """Methods text for the data sources other than thinning that the study used."""
    s, st = results["settings"], results["settings"]["study"]
    srcs = s.get("sources") or ["measured"]
    lo, hi = st.get("sim_smooth_min_mm", 0.0), st.get("sim_smooth_mm", 20.0)
    kernel = (f"At each pixel the narrowest Gaussian kernel that gathered at least {st.get('sim_knee_counts', 25):g} counts was "
              f"used, from {'no smoothing' if lo <= 0 else f'{lo:g} mm'} to {hi:g} mm full width at half maximum, together "
              f"with a Gaussian of {st.get('sim_smooth_stops', 0.5):g} gantry steps (standard deviation) across "
              f"neighbouring views") if lo < hi else (
              f"A Gaussian kernel of {hi:g} mm full width at half maximum was used, together with a Gaussian of "
              f"{st.get('sim_smooth_stops', 0.5):g} gantry steps (standard deviation) across neighbouring views")
    out = []
    if "combined" in srcs:
        corr = (" The expected difference between the counts of the neighbouring views and those of the retained view was "
                "estimated from smoothed projections and was included in the reconstruction as a known additive term, in "
                "the same manner as the scatter estimate. " + kernel + "." if st.get("combine_correct", True) else
                " No correction was applied for the difference in angle between the combined views.")
        out.append(
            "Protocols with fewer gantry stops and a dwell longer than the acquired dwell were generated from the acquired "
            "counts by combining neighbouring stops. Each acquired view was assigned to the retained view nearest in angle, "
            "and a view midway between two retained views was divided between them by a binomial draw with a probability "
            "of 0.5. Every recorded count was therefore used once, and the combined views remained independent Poisson "
            "data assigned to the angle and radius of the retained stop." + corr + " Combined protocols with a dwell below "
            "their maximum were produced by thinning, and their standard deviation was corrected for the share of all "
            "acquired counts that each realization held. Combined protocols were compared with the reference image.")
    if "simulated" in srcs:
        out.append(
            "Acquisitions were additionally simulated from the acquired projections, including dwell times longer than "
            "the acquired dwell. The measured projections of every energy window were smoothed and taken as the expected "
            "counts at the acquired dwell. " + kernel + ". Each simulated acquisition was an independent Poisson draw from "
            "the expected counts multiplied by the ratio of the simulated dwell to the acquired dwell, so that the "
            "scatter window carried the noise of the simulated acquisition. Simulated acquisitions were compared with the "
            "simulated reference, defined as the reconstruction of the smoothed projections at all stops and the acquired "
            "dwell without added noise. Because the realizations are independent, no correction was applied to their "
            "standard deviation.")
    if results.get("outline"):
        intro = ("" if "simulated" in srcs else
                 "An augmented image was reconstructed from smoothed projections. " + kernel + ". ")
        out.append(
            intro + "The use of an augmented image for the delineation of lesions was evaluated for every realization of "
            "the protocols generated by thinning. The projections of the realization, restricted to the gantry stops of "
            "the protocol, were smoothed as described and reconstructed with the same settings, which produced the "
            "augmented image of that realization. Hot-spot VOIs were then drawn on the augmented image with the rule "
            "applied to the reference image, and, for comparison, on the reconstruction of the realization itself. Each "
            "reference VOI was paired with the drawn VOI that shared the most voxels with it, provided that this drawn VOI "
            "shared more voxels with it than with any other reference VOI; otherwise the reference VOI was counted as not "
            "found. A reference VOI was classed as an isolated hot spot when it comprised all voxels connected to its peak "
            "at or above the threshold, in contrast to a VOI cut out of a larger region of similar uptake, whose border "
            "depends on the noise. For each pair, the total of the reconstruction of the "
            "realization inside the drawn VOI was compared with the reference total of the reference VOI. This "
            "difference was separated into the effect of the outline (reference image inside the drawn VOI against "
            "the reference VOI) and the effect of the reduced acquisition (reconstruction of the realization against the "
            "reference image, both inside the drawn VOI). Agreement of the outlines was expressed as the Dice coefficient "
            "and the ratio of the VOI volumes. No values were taken from the augmented image.")
    if results.get("checks"):
        out.append(
            "The combined and simulated data were checked against the measured data for every protocol that could be "
            "generated in more than one way, with the same stops and dwell. Bias and standard deviation of the VOI totals "
            "were compared between the data sources, each relative to its own reference.")
    organs = results.get("organs") or []
    if organs:
        out.append(
            f"Organ VOIs were taken from the RT structure set drawn on the CT ({', '.join(organs)}). The contours were "
            "placed on the grid of the reconstruction, which is the grid the attenuation map from the same CT is sampled "
            "on; a voxel was assigned to an organ when at least half of it lay inside the contours. The organ VOIs were "
            "evaluated like the hot-spot VOIs and counted with them against the tolerance. In addition, the spread of the "
            "voxel values inside each organ (standard deviation in percent of the organ mean) and the root-mean-square "
            "voxel difference from the reference inside the organ were recorded as measures of voxel noise.")
    return out


def limitations_text(results: dict) -> str:
    srcs = results["settings"].get("sources") or ["measured"]
    text, nth = LIMITATIONS, ["Seventhly", "Eighthly", "Ninthly"]
    if "combined" in srcs:
        text += (f" {nth.pop(0)}, combined stops hold counts that were acquired at neighbouring angles and detector radii; "
                 "the correction for this was estimated from smoothed projections and does not resolve detail finer than "
                 "the smoothing.")
    if results.get("outline"):
        text += (f" {nth.pop(0) if nth else 'In addition'}, the outline check used automatic VOIs drawn by a threshold "
                 "rule on a single source distribution. A reader identifies lesions differently, and the detection of "
                 "small or low-contrast lesions in patients was not tested.")
    if results.get("organs"):
        text += (f" {nth.pop(0) if nth else 'In addition'}, the organ VOIs follow the CT contours without a margin, so "
                 "activity that the limited resolution spreads across the organ boundary is not recovered, and they are "
                 "valid only as far as the SPECT and the CT are aligned. The spread of the voxel values inside an organ "
                 "contains its uptake pattern and its edge as well as the noise.")
    if "simulated" in srcs:
        text += (f" {nth.pop(0) if nth else 'Finally'}, simulated acquisitions are scans of the smoothed measured projections and not of the true "
                 "activity distribution. They contain no information beyond the acquired data, the smoothing lowers the "
                 "resolution where counts are low, and effects of a longer or more active acquisition on the detector, "
                 "such as dead time, were not simulated.")
    return text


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
    return "\n\n".join(paras[:3] + source_paragraphs(results) + paras[3:])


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
         f"Beds: {', '.join(s['beds'])}. No patient-identifying information is contained in this folder's files"
         + (", with one exception: the DICOM volumes in `volumes_dicom/` carry the header of the scan, including the "
            "patient's identity. Leave that subfolder out of anything that is shared."
            if (results.get("volumes") or {}).get("dicom") else "."), ""]

    # ---- summary
    L += ["## Summary", ""]
    best = best_protocol(results)
    tol = f"absolute bias at most {st['tol_bias_pct']:g}% and standard deviation at most {st['tol_sd_pct']:g}%"
    n_voi = prot[0]["vois"] if prot else 0
    n_org = len(results.get("organs") or [])
    vois_txt = (f"{n_voi} VOIs ({_n(n_voi - n_org, 'hot-spot VOI')} and {_n(n_org, 'organ')})" if n_org
                else f"{n_voi} hot-spot VOIs")
    if best:
        L.append(f"The shortest tested protocol that kept all {vois_txt} within tolerance ({tol}) was "
                 f"**{best['protocol']}**: {_time(best['scan_time_bed_s'])} per bed, "
                 f"{best['scan_time_pct_of_reference']:.0f}% of the reference scan time, with a largest absolute VOI bias of "
                 f"{_f(best['voi_bias_maxabs_pct'])}% and a largest VOI standard deviation of {_f(best['voi_sd_corr_max_pct'])}%.")
    else:
        L.append(f"No tested protocol with measured noise kept all {vois_txt} within tolerance ({tol}). "
                 f"Table 1 lists how many VOIs each protocol kept within it.")
    lows = sorted(prot, key=lambda p: p["counts_per_proj_min_bed"])
    if lows:
        lo = lows[0]
        L.append(f"The lowest-count protocol was {lo['protocol']}, with {lo['counts_per_proj_min_bed']:,.0f} photopeak counts "
                 f"per projection in the lowest-count bed; its whole-image total differed from the reference by "
                 f"{_f(lo['whole_image_bias_pct'], '{:+.1f}')}% and its largest absolute VOI bias was "
                 f"{_f(lo['voi_bias_maxabs_pct'])}%.")
    sr = results.get("simulated_reference")
    has_sim = "simulated" in (results["settings"].get("sources") or [])
    sr_name = "simulated reference" if has_sim else "augmented image of the full scan"
    if sr:
        L.append(f"The {sr_name} (the smoothed projections, reconstructed) differed from the measured reference "
                 f"by {_f(sr['whole_diff_pct'], '{:+.1f}')}% in the whole image and by {_f(sr['voi_diff_mean_pct'], '{:+.1f}')}% "
                 f"on average in the hot-spot VOIs (largest absolute difference {_f(sr['voi_diff_maxabs_pct'])}%). This is the "
                 f"effect of smoothing the projections"
                 + ("; simulated protocols are expressed relative to the simulated reference." if has_sim else
                    ", and the reason why no values are taken from an augmented image."))
    ol = results.get("outline")
    if ol:
        rows = {(r["protocol"], r["outline_on"]): r for r in ol["protocols"]}
        short = [p for p in sorted(prot, key=lambda p: p["scan_time_total_s"]) if (p["protocol"], "augmented") in rows]
        if short:
            name = short[0]["protocol"]
            a, o, f0 = rows[(name, "augmented")], rows[(name, "own")], rows[(name, "reference")]
            n_iso = ol.get("isolated_vois", 0)
            pre = "isolated_" if n_iso else ""
            what = (f"the {n_iso} isolated hot-spot VOI{'' if n_iso == 1 else 's'} of the reference" if n_iso
                    else f"the {ol['vois']} reference VOIs")
            L.append(f"Outline check for {what}: with the VOIs drawn on the augmented image of each short scan and the "
                     f"totals taken from the short scan, the shortest protocol ({name}) found "
                     f"{_f(a.get(pre + 'found_pct'), '{:.0f}')}% of them (mean Dice {_f(a.get(pre + 'dice_mean'), '{:.2f}')}) "
                     f"with a largest absolute error of a VOI total of {_f(a.get(pre + 'workflow_bias_maxabs_pct'))}%. Drawn "
                     f"on the short scan's own image the figures were {_f(o.get(pre + 'found_pct'), '{:.0f}')}%, "
                     f"{_f(o.get(pre + 'dice_mean'), '{:.2f}')} and {_f(o.get(pre + 'workflow_bias_maxabs_pct'))}%; with the "
                     f"VOIs of the reference applied unchanged the largest error was "
                     f"{_f(f0.get(pre + 'workflow_bias_maxabs_pct'))}% (Table 8)."
                     + (f" Of the {ol['vois']} reference VOIs, {ol['vois'] - n_iso} were pieces of a larger region of similar "
                        f"uptake; their outlines follow the noise with any of the methods (Table 9)."
                        if 0 < n_iso < ol["vois"] else ""))
    for src in ("combined", "simulated"):
        ch = [c for c in (results.get("checks") or []) if c["source"] == src]
        if ch:
            mean = sum(c["voi_bias_diff_mean_pct"] for c in ch) / len(ch)
            worst = max(c["voi_bias_diff_maxabs_pct"] for c in ch)
            rat = [c["voi_sd_ratio_median"] for c in ch if c["voi_sd_ratio_median"] is not None
                   and c["voi_sd_ratio_median"] == c["voi_sd_ratio_median"]]
            L.append(f"Check of the {src} data: over {_n(len(ch), 'protocol')} that {'was' if len(ch) == 1 else 'were'} also "
                     f"run with measured data, the VOI bias differed from that of the measured data by "
                     f"{_f(mean, '{:+.1f}')} percentage points on average and by at most {_f(worst)} in a single VOI"
                     + (f"; the VOI standard deviation was {sum(rat) / len(rat):.2f} times that of the measured data "
                        f"(median over the VOIs, mean over {_n(len(rat), 'protocol')})" if rat else "") + " (Table 6).")
    above = [p for p in prot if p["dwell_fraction"] > 1.005]
    if above:
        top = max(above, key=lambda p: p["counts_per_proj_max_bed"])
        L.append(f"{_n(len(above), 'protocol')} used a longer dwell than the acquired one. The highest-count one was "
                 f"{top['protocol']} ({top['seconds_per_stop']:g} s per stop), with a largest absolute VOI bias of "
                 f"{_f(top['voi_bias_maxabs_pct'])}%"
                 + (f" and a largest VOI standard deviation of {_f(top['voi_sd_corr_max_pct'])}%." if top["noise_measured"]
                    else " (one realization, so its noise was not measured)."))
    L.append("")

    # ---- table 1
    L += ["**Table 1.** Protocols, longest scan first. Counts are photopeak counts summed over all beds. Bias is relative "
          "to the reference (simulated protocols: to the simulated reference); SD is the standard deviation over the "
          "realizations, corrected for the shared data where the realizations share measured counts.", ""]
    hdr = ["Protocol", "Data", "Draws", "Scan time per bed", "% of reference time", "Photopeak counts",
           "Counts per projection, lowest bed",
           "Whole-image bias %", "Mean VOI bias %", "Largest abs. VOI bias %", "Median VOI SD %", "Largest VOI SD %",
           "NRMSE %", "VOIs within tolerance"]
    rows = [["Reference", "measured", "1", _time(ref["scan_time_bed_s"]), "100", f"{ref['counts_total']:,.0f}",
             f"{ref['counts_per_proj_min_bed']:,.0f}", "0", "0", "0", "n/a", "n/a", "0", "n/a"]]
    for p in prot:
        rows.append([p["protocol"], p.get("source", "measured"), str(p["draws"]), _time(p["scan_time_bed_s"]),
                     f"{p['scan_time_pct_of_reference']:.0f}",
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
        regs = [r for r in results["regions"] if r["kind"] == kind and not r.get("organ")]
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

    checks = results.get("checks") or []
    if checks:
        L += ["**Table 6. Check of the combined and simulated data against the measured data, same stops and dwell.** "
              "VOI bias and SD are those of the hot-spot VOI totals, each data source relative to its own reference; "
              "the difference is the other source minus measured, in percentage points.", "",
              _table(["Protocol", "Measured: mean VOI bias %", "Other: mean VOI bias %", "Mean difference", "Largest abs. difference",
                      "Measured: median VOI SD %", "Other: median VOI SD %", "SD ratio (median)"],
                     [[c["protocol"], _f(c["voi_bias_measured_mean_pct"], "{:+.1f}"), _f(c["voi_bias_mean_pct"], "{:+.1f}"),
                       _f(c["voi_bias_diff_mean_pct"], "{:+.1f}"), _f(c["voi_bias_diff_maxabs_pct"]),
                       _f(c["voi_sd_measured_median_pct"]), _f(c["voi_sd_median_pct"]), _f(c["voi_sd_ratio_median"], "{:.2f}")]
                      for c in checks]), ""]
    if sr:
        regs = [r for r in sr["regions"] if r["kind"] in ("whole", "active", "voi", "band")]
        L += [f"**Table 7. {sr_name[0].upper() + sr_name[1:]} against the measured reference.** Difference of the region total, %. "
              f"Voxel NRMSE in the active region {_f(sr['nrmse_pct'], '{:.0f}')}%, Pearson r {_f(sr['pearson_r'], '{:.3f}')}.", "",
              _table(["Region", "Difference %"], [[r["region"], _f(r["diff_pct"], "{:+.1f}")] for r in regs]), ""]

    if ol:
        word = {"augmented": "augmented image", "own": "own image", "reference": "reference (fixed VOIs)"}
        n_iso = ol.get("isolated_vois", 0)
        legend = ("Found: share of the reference VOIs paired with a drawn VOI, over all realizations. Extra: drawn VOIs per "
                  "scan that overlap no reference VOI. Volume: drawn VOI volume relative to the reference VOI (median). "
                  "Error of the VOI total: drawn VOI on the short scan against the reference VOI on the reference, mean over "
                  "the VOIs and largest absolute value; it combines the outline effect (reference image, drawn VOI against "
                  "reference VOI) and the effect of the short scan inside the drawn VOI. SD: over the realizations, corrected "
                  "for the shared data. Mean concentration: largest absolute error of total divided by volume.")

        def outline_table(pre):
            return _table(["Protocol", "VOIs drawn on", "Found %", "Extra per scan", "Dice", "Volume ratio", "Mean error %",
                           "Largest abs. error %", "Outline effect %", "Short-scan effect %", "Median SD %",
                           "Mean concentration, largest abs. error %"],
                          [[r["protocol"], word[r["outline_on"]], _f(r.get(pre + "found_pct"), "{:.0f}"),
                            _f(r.get("extra_per_scan")), _f(r.get(pre + "dice_mean"), "{:.2f}"),
                            _f(r.get(pre + "volume_ratio_median"), "{:.2f}"),
                            _f(r.get(pre + "workflow_bias_mean_pct"), "{:+.1f}"), _f(r.get(pre + "workflow_bias_maxabs_pct")),
                            _f(r.get(pre + "outline_effect_mean_pct"), "{:+.1f}"),
                            _f(r.get(pre + "measure_effect_mean_pct"), "{:+.1f}"), _f(r.get(pre + "workflow_sd_median_pct")),
                            _f(r.get(pre + "concentration_bias_maxabs_pct"))] for r in ol["protocols"]])

        if n_iso:
            L += [f"**Table 8. Outline check, isolated hot spots.** The {n_iso} reference VOI{'' if n_iso == 1 else 's'} that "
                  f"{'is an' if n_iso == 1 else 'are'} isolated hot spot{'' if n_iso == 1 else 's'} "
                  f"({', '.join(ol.get('isolated_names', []))}), with VOIs drawn on each short scan (its augmented image or "
                  "its own image) and the totals taken from the reconstruction of the short scan. " + legend, "",
                  outline_table("isolated_"), ""]
        L += [f"**Table {9 if n_iso else 8}. Outline check, all {ol['vois']} reference VOIs.** "
              + ("Includes the VOIs that are pieces of a larger region of similar uptake, whose outline depends on the noise "
                 "in every image. Columns as in Table 8." if n_iso else
                 "None of them is an isolated hot spot, so every outline depends on the noise. VOIs drawn on each short scan "
                 "(its augmented image or its own image), with the totals taken from the reconstruction of the short scan. "
                 + legend), "", outline_table(""), ""]

    organs = [r for r in results["regions"] if r.get("organ")]
    if organs:
        def val(pn, rn, key, fmt="{:.1f}"):
            return _f(by[(pn, rn)].get(key), fmt)

        ref_cov = {r["region"]: next((x.get("ref_voxel_cov_pct") for x in results["summary"] if x["region"] == r["region"]
                                      and x.get("source") != "simulated"), None) for r in organs}
        L += [f"**Table 10. Organ VOIs from the structure set.** The {_n(len(organs), 'organ')} outlined on the CT, placed "
              "on the SPECT grid. Bias % of the organ total (equal to the bias of the mean activity concentration, the "
              "VOI being fixed), with the corrected SD % in parentheses where it was measured.", "",
              _table(["Organ", "Volume, mL", "Reference mean"] + names,
                     [[r["region"], f"{r['volume_ml']:,.0f}", f"{r['ref_mean']:.3g}"] + [cell(n, r["region"]) for n in names]
                      for r in organs]), "",
              "**Table 11. Voxel noise inside the organs.** First value: spread of the voxel values inside the organ, SD "
              "in % of the organ mean, mean over the realizations; it holds the image noise, the uptake pattern of the "
              "organ and its edge, so compare it with the reference column. Second value, in parentheses: RMS voxel "
              "difference from the reference inside the organ, in % of the organ mean, which holds only what the short "
              "scan adds (its extra noise and any bias).", "",
              _table(["Organ", "Reference"] + names,
                     [[r["region"], _f(ref_cov[r["region"]])]
                      + [f"{val(n, r['region'], 'voxel_cov_pct')} ({val(n, r['region'], 'voxel_diff_rms_pct')})" for n in names]
                      for r in organs]), ""]

    # ---- figures
    if figures:
        L += ["## Figures", "", "Each figure is saved as a 300 dpi PNG and a vector PDF with the same name.", ""]
        for i, f in enumerate(figures, 1):
            L += [f"![Figure {i}]({f})", "", f"**Figure {i}.** {study_figures.caption(f)}", ""]

    # ---- limitations and files
    L += ["## Limitations", "", limitations_text(results), ""]
    if s.get("plan_notes"):
        L += ["Notes from joining the beds: " + "; ".join(s["plan_notes"]) + ".", ""]
    vol = results.get("volumes") or {}
    vol_lines = []
    if vol.get("numpy"):
        vol_lines.append(f"- `volumes/`: {vol['numpy']} reconstructed volumes as NumPy files (float32, slices x rows x columns, "
                         "counts per view per voxel on the scale of the acquired dwell): the reference and the first "
                         "realization of each protocol.")
    if vol.get("dicom"):
        vol_lines.append(f"- `volumes_dicom/`: the same {vol['dicom']} volumes as DICOM for an image viewer, with "
                         "`volumes_index.csv`. These files carry the header of the scan, including the patient's identity.")
    L += ["## Files", "",
          "- `protocols.csv`: one row per protocol (Table 1 with all columns, counts per bed).",
          "- `regions.csv`: the regions, their size and reference values.",
          "- `region_results.csv`: bias, SD, corrected SD and total error of every region for every protocol.",
          "- `draws.csv`: the value of every region in every realization.",
          "- `checks.csv`: combined and simulated protocols against the measured protocol with the same stops and dwell "
          "(only when such pairs were run).",
          "- `outline_protocols.csv`, `outline_vois.csv`: the outline check per protocol and per reference VOI (only when "
          "it was run).",
          "- `results.json`: everything above with the settings (seed "
          f"{st['seed']}, {st['realizations']} realizations), for reproduction.",
          "- `images.npz`: the coronal projections shown in the image figure.",
          "- `cache/`: finished reconstructions' measurements, so the study can be continued or extended."]
    if results.get("organs"):
        L += ["- Organ VOIs are the rows with `organ` set in `regions.csv` and `region_results.csv`; the latter holds "
              "`voxel_cov_pct`, `ref_voxel_cov_pct` and `voxel_diff_rms_pct` for every region."]
    L += vol_lines + [""]
    path = out / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
