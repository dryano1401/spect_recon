"""Batch protocol study from the command line.

    python study_main.py DATA_FOLDER --out RESULTS --dwell 4,2,1 --stops 48,24,12 --draws 5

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
    ap.add_argument("--save-volumes", action="store_true")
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
                           label_file=a.labels, save_volumes=a.save_volumes)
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
    if cfg.attenuation:
        groups = ctmod.find_ct_series([a.ct] if a.ct else sorted({ps.path.parent for ps in sets}))
        if not groups:
            print("No CT series found; give --ct FOLDER or --no-ac.", file=sys.stderr)
            return 2
        ct_files = sorted(max(groups.values(), key=len))
    ctx = pl.ReconContext(ct_files)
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
