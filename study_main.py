"""Batch protocol study from the command line.

    python study_main.py DATA_FOLDER --out RESULTS --dwell 4,2,1 --stops 48,24,12 --draws 5
    python study_main.py DATA_FOLDER --out RESULTS --dwell 32,16,8,4 --stops 48,24 --sources measured,combined,simulated

DATA_FOLDER holds the projection files of all beds and the CT series.  See README, "Batch protocol study".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import ct as ctmod
import pipeline as pl
import protocol_study as st
from recon import ReconConfig
from spect_io import ProjectionSet, scan_for_projections


def _floats(text):
    return tuple(float(x) for x in text.replace(";", ",").split(",") if x.strip())


def _pairs(text):
    out = []
    for tok in text.replace(";", ",").split(","):
        if tok.strip():
            a, b = tok.lower().split("x")                  # "4x48" = 4 s per stop, 48 stops
            out.append((float(a), int(b)))
    return tuple(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Batch protocol study: acquisition time and gantry stops against the full scan.")
    ap.add_argument("data", nargs="*", help="projection files or folders (all beds; the CT series is found in the same folders)")
    ap.add_argument("--out", required=True, help="folder for the results")
    ap.add_argument("--dwell", default="4,2,1", help="seconds per stop to test, e.g. 4,2,1")
    ap.add_argument("--stops", default="48,24", help="numbers of evenly spaced stops to test, e.g. 48,24,12")
    ap.add_argument("--pairs", default="", help="only these combinations, as seconds x stops: 4x48,2x48,8x24")
    ap.add_argument("--custom", action="append", default=[], help='own stop set, "name=1-7,11-20,31-48" (repeatable)')
    ap.add_argument("--draws", type=int, default=5, help="independent draws per protocol")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--subsets", type=int, default=8)
    ap.add_argument("--filter-mm", type=float, default=4.0, help="Gaussian post-filter FWHM")
    ap.add_argument("--scatter-k", type=float, default=0.5)
    ap.add_argument("--no-ac", action="store_true")
    ap.add_argument("--no-scatter", action="store_true")
    ap.add_argument("--no-psf", action="store_true")
    ap.add_argument("--ct", default="", help="folder with the CT series, if it is not with the projections")
    ap.add_argument("--tol-bias", type=float, default=5.0)
    ap.add_argument("--tol-sd", type=float, default=10.0)
    ap.add_argument("--labels", default="", help=".npy of integer VOI labels on the whole-body grid")
    ap.add_argument("--save-volumes", action="store_true",
                    help="write the reference and the first realization of each protocol as NumPy volumes (volumes/)")
    ap.add_argument("--rtstruct", default="",
                    help="RT structure set (DICOM file) drawn on the CT: its organs become VOIs (needs the CT)")
    ap.add_argument("--organs", default="",
                    help="comma-separated ROI names to use from the structure set (default: every organ in it)")
    ap.add_argument("--save-dicom", action="store_true",
                    help="write those volumes also as DICOM for a viewer (volumes_dicom/); DICOM files carry the header "
                         "of the scan, including the patient's identity")
    ap.add_argument("--sources", default="measured",
                    help="where protocol data come from, comma separated: measured (thinning, up to the acquired dwell), "
                         "combined (neighbouring stops added onto fewer stops), simulated (Poisson draws from the smoothed "
                         "projections, any dwell)")
    ap.add_argument("--no-overlap-check", action="store_true",
                    help="run combined and simulated protocols only above the acquired dwell, not also where measured "
                         "data exist")
    ap.add_argument("--sim-smooth-mm", type=float, default=20.0, help="widest smoothing of the projections, FWHM")
    ap.add_argument("--sim-smooth-min-mm", type=float, default=0.0, help="finest smoothing of the projections, FWHM")
    ap.add_argument("--sim-smooth-stops", type=float, default=0.5, help="smoothing across neighbouring stops, sigma in steps")
    ap.add_argument("--sim-knee-counts", type=float, default=25.0, help="counts a smoothing kernel must gather")
    ap.add_argument("--outline-check", action="store_true",
                    help="also draw the VOIs on the augmented image and on the own image of every measured short scan and "
                         "compare the short scan's totals inside them with the reference VOIs (doubles the work of the "
                         "measured protocols)")
    ap.add_argument("--no-combine-correction", action="store_true",
                    help="do not correct combined stops for the change between the neighbouring angles")
    ap.add_argument("--config", default="", help="JSON file with StudyConfig fields; overrides the options above")
    ap.add_argument("--redraw", action="store_true", help="only redraw figures and the report of a finished study in --out")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if a.redraw:
        results, images = st.load_results(out)
        results["raw"] = []
        import study_figures
        import study_report
        study_report.write(out, results, study_figures.make_all(out, results, images))
        print(f"Figures and report redrawn in {out}")
        return 0
    if not a.data:
        ap.error("give the projection files or the folder that holds them")

    study = st.StudyConfig(dwell_s=_floats(a.dwell), stops=tuple(int(x) for x in _floats(a.stops)),
                           pairs=_pairs(a.pairs) or None,
                           custom=tuple((c.split("=", 1)[0].strip(), c.split("=", 1)[1]) if "=" in c else ("", c) for c in a.custom),
                           realizations=a.draws, seed=a.seed, tol_bias_pct=a.tol_bias, tol_sd_pct=a.tol_sd,
                           label_file=a.labels, save_volumes=a.save_volumes, save_dicom=a.save_dicom, organs=bool(a.rtstruct),
                           sources=tuple(x.strip().lower() for x in a.sources.split(",") if x.strip()),
                           overlap_check=not a.no_overlap_check, sim_smooth_mm=a.sim_smooth_mm,
                           sim_smooth_min_mm=a.sim_smooth_min_mm, sim_smooth_stops=a.sim_smooth_stops,
                           sim_knee_counts=a.sim_knee_counts, combine_correct=not a.no_combine_correction,
                           outline_check=a.outline_check)
    if a.config:
        for k, v in json.loads(Path(a.config).read_text(encoding="utf-8")).items():
            if not hasattr(study, k):
                ap.error(f"unknown setting in {a.config}: {k}")
            setattr(study, k, tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
    cfg = ReconConfig(iterations=a.iterations, subsets=a.subsets, attenuation=not a.no_ac, scatter=not a.no_scatter,
                      psf=not a.no_psf, postfilter_fwhm=a.filter_mm, scatter_k=a.scatter_k)

    found, _skipped = scan_for_projections([Path(p) for p in a.data])
    if not found:
        print("No projection data found.", file=sys.stderr)
        return 2
    sets = [ProjectionSet(f) for f in found]
    ct_files = None
    if cfg.attenuation or a.rtstruct:                  # organ contours are placed through the CT they were drawn on
        groups = ctmod.find_ct_series([a.ct] if a.ct else sorted({ps.path.parent for ps in sets}))
        if not groups:
            print("No CT series found; give --ct FOLDER" + ("." if a.rtstruct else " or --no-ac."), file=sys.stderr)
            return 2
        ct_files = sorted(max(groups.values(), key=len))
    ctx = pl.ReconContext(ct_files)
    if a.rtstruct:
        import rtstruct
        ss = rtstruct.load_structure_set(a.rtstruct)
        want = [x.strip() for x in a.organs.split(",") if x.strip()] or None
        missing = [n for n in want or [] if n not in ss.names(organs_only=False)]
        if missing:
            print(f"Not in the structure set: {', '.join(missing)}. It holds: {', '.join(ss.names(organs_only=False))}",
                  file=sys.stderr)
            return 2
        ctx.set_structures(ss, want)
        print(f"Structure set: {len(want or ss.names())} organ ROI(s).")
    protocols = st.build_protocols(study, sets[0])
    print(f"{len(sets)} bed(s), {len(protocols)} protocol(s), about {st.work_units(protocols, study, sets[0].n_view):.1f} "
          f"whole-body reconstructions of work.")
    last = [0.0, ""]

    def progress(d, t, m):
        if time.time() - last[0] > 15 or (d == t and m != last[1]):
            last[0], last[1] = time.time(), m
            print(f"  {100 * d / max(t, 1):5.1f} %  {m}", flush=True)

    try:
        res = st.run_study(ctx, sets, cfg, study, out, progress=progress, log=lambda m: None)
    finally:
        ctx.close()
    print(f"Done in {res['elapsed_s'] / 60:.1f} min. Open {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
