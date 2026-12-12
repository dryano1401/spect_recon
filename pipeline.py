"""Glue between thinning, reconstruction and analysis (used by the GUI worker and usable headlessly)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import ct as ctmod
import filters as flt
from recon import PsfParams, ReconConfig, ReconSystem, to_bq_per_ml
from spect_io import ProjectionSet


@dataclass
class ReconPlan:
    """Everything the recon part of a study needs."""
    cfg: ReconConfig = field(default_factory=ReconConfig)
    voi_thresholds: tuple = (0.4,)
    largest_component: bool = False
    cps_per_mbq: float = 0.0           # 0 = no calibration -> results in counts/s per voxel
    save_volumes: bool = False
    compare_filters: tuple = ()        # extra FilterSpecs evaluated on the same reconstructions (batch study)

    def filter_specs(self) -> list:
        """The reconstruction's own post-filter first, then the comparison filters (duplicates removed)."""
        out = [self.cfg.filter_spec()]
        for s in self.compare_filters:
            if s not in out:
                out.append(s)
        return out

    @property
    def unit(self) -> str:
        return "Bq/mL" if self.cps_per_mbq > 0 else "cps/voxel"


class ReconContext:
    """Lazy CT, mu-map cache and a one-slot ReconSystem cache (the attenuation cache is large)."""

    def __init__(self, ct_files: list[Path] | None = None, conv: ctmod.CtToMu | None = None,
                 shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.ct_files, self.conv, self.shift = ct_files, conv or ctmod.CtToMu(), shift_mm
        self._ct: ctmod.CtVolume | None = None
        self._mu: dict = {}
        self.structures = None                 # rtstruct.StructureSet: organ contours drawn on the CT
        self.organ_names: tuple[str, ...] | None = None        # the ROIs in use (None: every organ of the set)
        self._organs: dict = {}
        self._system: tuple | None = None
        self._lock = threading.Lock()

    def ct(self, log=None) -> ctmod.CtVolume:
        with self._lock:
            if self._ct is None:
                if not self.ct_files:
                    raise RuntimeError("attenuation correction needs a CT series; none loaded")
                if log:
                    log("Loading CT ...")
                self._ct = ctmod.load_ct(self.ct_files)
            return self._ct

    def mu(self, ps: ProjectionSet, log=None):
        key = (ps.key, self.shift)
        if key not in self._mu:
            c = self.ct(log)
            z0 = float(ps.header.DetectorInformationSequence[0].ImagePositionPatient[2])
            self._mu[key] = ctmod.mu_on_spect_grid(c, ps.rows, ps.cols, ps.cols, float(ps.header.PixelSpacing[0]), z0,
                                                   shift_mm=self.shift, conv=self.conv)
        return self._mu[key]

    def set_structures(self, ss, names=None):
        """Use the organ contours of an RT structure set (None: no organs).  `names`: the ROIs to use."""
        self.structures = ss
        self.organ_names = tuple(names) if names is not None else None
        self._organs = {}

    def organ_digest(self) -> str:
        return self.structures.digest(self.organ_names) if self.structures is not None else ""

    def organ_masks(self, ps: ProjectionSet, rows: tuple[int, int], log=None) -> dict[str, np.ndarray]:
        """{organ: mask} on the reconstruction grid of `ps`, detector rows `rows` (which may run past the detector: a
        whole-body volume in the row numbering of its head-most bed).  The grid is the one the attenuation map is
        sampled on, so the organs lie where the CT puts them in the reconstruction.  {} without a structure set."""
        if self.structures is None:
            return {}
        if not self.ct_files:
            raise RuntimeError("organ contours need the CT they were drawn on; no CT is loaded")
        key = (ps.key, tuple(int(r) for r in rows), self.shift, self.organ_names)
        if key not in self._organs:
            import rtstruct
            c = self.ct(log)
            if log:
                log("Placing the organ contours on the SPECT grid ...")
            x, y, z = rtstruct.bed_axes(c.center_xy, float(ps.header.PixelSpacing[0]), ps.cols,
                                        float(ps.header.DetectorInformationSequence[0].ImagePositionPatient[2]),
                                        rows, self.shift)
            if len(self._organs) > 8:
                self._organs.clear()
            self._organs[key] = rtstruct.masks_on_grid(self.structures, x, y, z, self.organ_names, slab_mm=c.dz)
        return self._organs[key]

    def default_rows(self, ps: ProjectionSet, attenuation: bool, log=None) -> tuple[int, int]:
        if not attenuation:
            return 0, ps.rows
        covered = np.flatnonzero(self.mu(ps, log)[1])
        if covered.size == 0:
            raise RuntimeError("the CT does not overlap this bed's axial range")
        return int(covered.min()), int(covered.max()) + 1

    def system(self, ps: ProjectionSet, cfg: ReconConfig, psf: PsfParams | None = None, log=None) -> ReconSystem:
        rows = cfg.rows or self.default_rows(ps, cfg.attenuation, log)
        key = (ps.key, cfg.attenuation, cfg.psf, rows, cfg.subsets, cfg.rotation_sign, cfg.flip_columns, cfg.threads,
               self.shift, repr(psf))
        if self._system is None or self._system[0] != key:
            if self._system is not None:
                self._system[1].close()
            if log:
                log("Building projector ...")
            run_cfg = ReconConfig(**{**cfg.__dict__, "rows": rows})
            mu = self.mu(ps, log)[0] if cfg.attenuation else None
            self._system = (key, ReconSystem(ps, run_cfg, mu=mu, psf=psf))
        s = self._system[1]
        s.cfg = ReconConfig(**{**cfg.__dict__, "rows": s.cfg.rows})
        return s

    def close(self):
        if self._system is not None:
            self._system[1].close()
            self._system = None


def seconds_per_view(ps: ProjectionSet, retain: float) -> float | None:
    return ps.frame_duration_ms / 1000.0 * retain if ps.frame_duration_ms else None


def to_rate(f: np.ndarray, ps: ProjectionSet, retain: float, plan: ReconPlan) -> np.ndarray:
    """Recon (counts/view/voxel of the thinned data) -> counts/s/voxel, or Bq/mL with a calibration."""
    t = seconds_per_view(ps, retain)
    if t is None:
        return f / retain                      # fall back to full-count-equivalent counts per view
    if plan.cps_per_mbq > 0:
        return to_bq_per_ml(f, t, plan.cps_per_mbq, float(ps.header.PixelSpacing[0]))
    return f / t


def reconstruct(ctx: ReconContext, ps: ProjectionSet, counts: np.ndarray, retain: float, plan: ReconPlan,
                progress=None, cancel=None, log=None) -> np.ndarray:
    """OSEM of `counts` for one bed; returns the volume (reconstructed rows only) in rate units."""
    system = ctx.system(ps, plan.cfg, log=log)
    f = system.reconstruct(counts, progress=progress, cancel=cancel)
    return to_rate(f, ps, retain, plan)


def reconstruct_filtered(ctx: ReconContext, ps: ProjectionSet, counts: np.ndarray, retain: float, plan: ReconPlan,
                         specs: list, progress=None, cancel=None, log=None) -> list[np.ndarray]:
    """One unfiltered OSEM, then each post-filter in `specs` applied to it (rate units)."""
    raw_plan = replace(plan, cfg=replace(plan.cfg, postfilter=flt.FilterSpec("none")))
    raw = reconstruct(ctx, ps, counts, retain, raw_plan, progress=progress, cancel=cancel, log=log)
    dx = float(ps.header.PixelSpacing[0])
    return [flt.apply(raw, s, dx) for s in specs]


def run_study(
    sets: list[ProjectionSet], levels_pct: list[float], n_real: int, seed: int, windows, out_dir,
    scale_duration: bool = True, write_dicom: bool = True, plan: ReconPlan | None = None,
    ctx: ReconContext | None = None, progress=None, cancel=None, log=None,
) -> dict:
    """Thin every (level x realization x bed); optionally write DICOM and/or reconstruct + measure VOIs.

    Returns {"message", "cancelled", "rows", "summary", "files"}; also writes a manifest and (with `plan`) metrics CSVs.
    """
    import csv
    import json
    from datetime import datetime

    from analysis import make_vois, measure, summarize, voi_bbox_rows  # noqa: F401
    from spect_io import build_output_dataset, write_dataset
    from thinning import spawn_rng, thin_frames

    out_dir = Path(out_dir)
    windows = sorted(windows)
    cancel = cancel or (lambda: False)
    log = log or (lambda m: None)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    do_recon = plan is not None
    if do_recon and plan.cfg.attenuation and (ctx is None or not ctx.ct_files):
        raise RuntimeError("attenuation correction is on but no CT is loaded")
    total = len(levels_pct) * n_real * len(sets) + (len(sets) if do_recon else 0)
    done = 0
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed,
                "windows_thinned_1based": [w + 1 for w in windows], "frame_duration_scaled": scale_duration,
                "dicom_written": write_dicom, "files": []}
    specs = plan.filter_specs() if do_recon else []

    def vname(voi: str, i: int) -> str:
        """VOI label; with several filters the filter is part of the label so each is summarised separately."""
        return voi if len(specs) <= 1 else f"{voi} | {specs[i].label()}"

    rows: list[dict] = []
    ref_totals: dict = {}
    refs: dict = {}
    cancelled, message = False, ""

    def tick(msg):
        nonlocal done
        done += 1
        if progress:
            progress(done, total, msg)

    try:
        if do_recon:
            for ps in sets:
                if cancel():
                    raise InterruptedError
                log(f"Reference reconstruction: {ps.name}")
                vols = reconstruct_filtered(ctx, ps, ps.counts, 1.0, plan, specs, cancel=cancel, log=log)
                vox_ml = (float(ps.header.PixelSpacing[0]) / 10.0) ** 3
                vois = make_vois(vols[0], plan.voi_thresholds, plan.largest_component)
                if ctx is not None and ctx.structures is not None:           # organs of the structure set
                    rows_used = plan.cfg.rows or ctx.default_rows(ps, plan.cfg.attenuation, log)
                    vois.update({k: m for k, m in ctx.organ_masks(ps, rows_used, log).items() if m.shape == vols[0].shape})
                refs[ps.key] = (vols, vois, vox_ml)
                for i, vol in enumerate(vols):
                    for name, m in vois.items():
                        ref_totals[(ps.name, vname(name, i))] = float(vol[m].sum())
                        rows.append({"bed": ps.name, "voi": vname(name, i), "retain": 1.0,
                                     "time_per_view_s": seconds_per_view(ps, 1.0),
                                     "realization": 0, "total": float(vol[m].sum()), "nrmse_pct": 0.0,
                                     "mean": float(vol[m].mean()), "max": float(vol[m].max()), "voxels": int(m.sum()),
                                     "volume_ml": float(m.sum() * vox_ml), "cov_pct": measure(vol, vol, m, vox_ml)["cov_pct"]})
                tick(f"reference {ps.name}")

        for pct in levels_pct:
            p = pct / 100.0
            for r in range(n_real):
                d0 = sets[0].frame_duration_ms
                tag = f"{pct:g}pct" + (f"_{d0 / 1000.0 * p:.2f}s" if d0 else "")
                folder = out_dir / f"thin_{tag}_r{r + 1:02d}"
                used: set[str] = set()
                for ps in sets:
                    if cancel():
                        raise InterruptedError
                    valid = [w for w in windows if w < ps.n_win]
                    th = thin_frames(ps.counts, p, spawn_rng(seed, p, r, ps.key), ps.frame_mask(valid))
                    entry = {"source": str(ps.path), "series": ps.name, "retain_fraction": p, "realization": r + 1,
                             "original_time_per_view_s": ps.frame_duration_ms / 1000.0 if ps.frame_duration_ms else None,
                             "equivalent_time_per_view_s": seconds_per_view(ps, p),
                             "rng": {"seed": seed, "retain_key": int(round(p * 1e6)), "realization_index": r, "dataset_key": ps.key},
                             "counts_before_per_window": ps.window_totals(ps.frame_sums).tolist(),
                             "counts_after_per_window": ps.window_totals(th.reshape(ps.n_frames, -1).sum(axis=1, dtype=np.int64)).tolist()}
                    if write_dicom:
                        ds = build_output_dataset(ps, th, retain=p, realization=r, seed=seed, windows_thinned=valid,
                                                  scale_duration=scale_duration)
                        name, k = ps.path.name, 1
                        while name in used:
                            k += 1
                            name = f"{ps.path.stem}_{k}{ps.path.suffix}"
                        used.add(name)
                        write_dataset(ds, folder / name)
                        entry["output"] = str(folder / name)
                    if do_recon:
                        log(f"Reconstructing {ps.name} at {pct:g}% (realization {r + 1})")
                        ref_vols, vois, vox_ml = refs[ps.key]
                        vols = reconstruct_filtered(ctx, ps, th, p, plan, specs, cancel=cancel, log=log)
                        for i, vol in enumerate(vols):
                            for name_v, m in vois.items():
                                ms = measure(vol, ref_vols[i], m, vox_ml)
                                rows.append({"bed": ps.name, "voi": vname(name_v, i), "retain": p,
                                             "time_per_view_s": seconds_per_view(ps, p), "realization": r + 1,
                                             "total": ms["total"], "mean": ms["mean"], "max": ms["max"],
                                             "nrmse_pct": ms["nrmse_pct"], "voxels": ms["voxels"], "volume_ml": ms["volume_ml"],
                                             "cov_pct": ms["cov_pct"]})
                        if plan.save_volumes:
                            folder.mkdir(parents=True, exist_ok=True)
                            np.save(folder / f"{ps.path.stem}_recon.npy", vols[0].astype(np.float32))
                    manifest["files"].append(entry)
                    tick(f"{folder.name}/{ps.path.name}")
        message = f"Finished {done} of {total} step(s); output in {out_dir}"
    except InterruptedError:
        cancelled, message = True, f"Cancelled after {done} of {total} step(s)"
    except Exception as exc:
        cancelled, message = True, f"ERROR after {done} of {total} step(s): {exc}"
        log(message)

    summary = summarize([x for x in rows if x["retain"] < 1.0], ref_totals) if do_recon else []
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest["files"]:
        (out_dir / f"thinning_manifest_{stamp}.json").write_text(json.dumps(manifest, indent=2))
        message += f"\nManifest: thinning_manifest_{stamp}.json"
    if rows:
        unit = plan.unit
        with open(out_dir / f"recon_metrics_{stamp}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["bed", "voi", "retain_pct", "time_per_view_s", "realization", f"voi_total_{unit}x_voxels",
                        f"voi_mean_{unit}", f"voi_max_{unit}", "nrmse_vs_full_pct", "voxels", "volume_mL",
                        "voxel_cov_in_voi_pct"])
            for x in rows:
                w.writerow([x["bed"], x["voi"], x["retain"] * 100, x["time_per_view_s"], x["realization"], x["total"],
                            x["mean"], x["max"], x["nrmse_pct"], x["voxels"], x["volume_ml"], x.get("cov_pct", "")])
        message += f"\nMetrics: recon_metrics_{stamp}.csv"
    if summary:
        with open(out_dir / f"recon_summary_{stamp}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        message += f"\nSummary: recon_summary_{stamp}.csv"
    return {"message": message, "cancelled": cancelled, "rows": rows, "summary": summary, "ref_totals": ref_totals,
            "unit": plan.unit if plan else ""}
