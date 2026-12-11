# SPECT Poisson Thinning + Reconstruction

Simulate shorter acquisitions from real Siemens (Symbia Intevo) NM projection DICOMs, reconstruct them, and measure
how VOI activity changes with scan time, so you can judge how fast you can acquire and still get usable dosimetry.

## Run

```
pip install -r requirements.txt
python main.py                       # or double-click run.bat
python main.py path\to\IMG-0002-00001.dcm ...
python angles_main.py                # projection-angle tool (run_angles.bat), see below
```

Load projections with **File > Add**, **Add folder** (only multi-frame NM `TOMO` projection sets are picked up),
or drag and drop. A CT series in the same folder is detected automatically.

## Workflow

1. **Thin** (section 2): set the retained fraction or the equivalent time per view; the projections, sinogram and
   per-window statistics update live.
2. **Reconstruct** (section 3): *Reconstruct reference* (100 %), then *Reconstruct preview* for the current thinning.
   The Reconstruction tab shows both with the VOI outlined and prints VOI total, bias and voxel NRMSE.
3. **Study** (section 4): enter levels (as % or seconds per view), realizations per level, tick *Reconstruct each +
   compute VOI metrics*, run. The **Dose study** tab plots bias, noise and total error against scan time and reports the
   shortest time meeting your tolerances. Outputs: thinned DICOMs (optional), `recon_metrics_*.csv` (every realization),
   `recon_summary_*.csv`, `thinning_manifest_*.json`, optional `.npy` volumes.

## Thinning method

Every recorded count is kept with probability *p* (binomial draw per pixel). If a pixel is Poisson(lambda) the kept
counts are exactly Poisson(p x lambda): a valid shorter scan at the same count rate. Frames are indexed from the DICOM
vectors (window -> detector -> view); each energy window can be included or excluded. Noise is reproducible from
(seed, level, realization, dataset).

Output DICOMs are the source header with new SOP/Series UIDs, series description suffixed `[thin 25% r01]`, uncompressed
pixel data, and (by default) `ActualFrameDuration` scaled by *p* so count rate and quantitation are preserved.

## Reconstruction method

3D OSEM for parallel-hole SPECT, own implementation (NumPy/SciPy, multi-threaded, no GPU):

* **Geometry** from the DICOM: per-view detector angle (from the detector orientation, rotation direction and step),
  per-view radius of rotation, rows placed at `z = IPP_z - pixel * row`. The rotation axis is placed at the centre of
  the CT matrix, where hybrid scanners put it.
* **Attenuation**: CT resampled onto the SPECT grid (same Frame of Reference), bilinear HU -> mu at 208 keV
  (`ct.CtToMu`, NIST-based defaults, editable). Rows outside the CT's z range are not reconstructed.
* **Scatter**: dual-energy window, `S = k * (width_photopeak / width_scatter) * counts_W2`, smoothed (default 15 mm).
  The multiplier `k` is a setting in both tools (**Scatter multiplier k**) and defaults to **0.5**, the
  triple-energy-window formula with an empty upper window; with the 20 % photopeak and 10 % lower window that is
  1 x the lower-window counts. Until December 2026 the code used k = 1.0 (2 x the lower-window counts). That
  over-subtracts: on a patient pelvis it made the scatter estimate 71 % of the photopeak counts, which removed the
  body background round the bladder. On the source test (BED1) k = 0.5 raises the source VOI total by 8.8 % compared
  with k = 1.0 and agrees better with the scanner's own image (voxel correlation 0.970 vs 0.946; 0.979 with no scatter
  correction at all, so the scanner may subtract less still). Results made with the old default are not comparable
  with new ones; the multiplier is written in the image comment of saved volumes.
* **Resolution recovery**: depth-dependent Gaussian from hole length / diameter / intrinsic resolution read from the
  Siemens private tags, with a lead mu of 1.07 /mm at 208 keV (assumed).
* Defaults mirror the vendor recon in this study: 12 iterations x 8 subsets, 4 mm Gaussian post-filter.
* **Post-filters** (`filters.py`): Gaussian (FWHM), 3-D **Butterworth** (cut-off in cycles/cm, order; amplitude 1/sqrt(2)
  at the cut-off; zero-padded so nothing wraps), **non-local means** (3-D, h = strength x noise SD estimated from the
  volume), or none. Gaussian and Butterworth are linear and keep the total; non-local means is non-linear, so its VOI bias
  can change with count level. The Reconstruction tab has a **Display** selector that filters the unfiltered OSEM for
  viewing only; the VOI numbers always use the reconstruction's own post-filter. In the batch study, **Also compare
  filters** applies the ticked filters to the same reconstructions (no extra OSEM); each appears as its own VOI line
  (`VOI>=40%max | Butterworth 0.5 c/cm o5`) in the Dose study tab and CSVs.
* Output is counts/s per voxel, or **Bq/mL** if you enter the photopeak sensitivity (cps/MBq) for your collimator.
  The DICOM files do not contain a calibration, so there is no default.

### What was validated (BED1 of the supplied study)

* Projector and back-projector are an adjoint pair (ratio 0.9997); noise-free phantom data is recovered to within 1.5 %
  with attenuation correction, while without it the warm region comes back at only 0.47 of the truth.
* Against the vendor's 3D-OSEM recon (IMG-0005): voxel correlation **0.975**, peak on the same voxel, hot-VOI total
  within 1.7 %. Reversing the rotation direction or mirroring columns drops the correlation to about -0.1, and omitting
  resolution recovery drops it to 0.60, so the geometry and PSF model are doing real work.
* Not validated: **absolute quantitation**. The vendor recon has no rescale slope or units tag. Its values are about
  1000x this reconstruction's counts/view/voxel, which would imply a Bq/mL scaling with a sensitivity far above a
  typical medium-energy collimator, so its units are unknown. Calibrate against your own phantom/sensitivity.
* The PSF parameters beyond the tags (lead mu, collimator-to-crystal gap) are assumptions; check with a point source.

## Statistics

Realizations are all thinned from one measured dataset, so their spread under-reports the noise of independent scans
by a factor sqrt(1 - p). The summary reports both the raw SD and the corrected "true SD estimate" (verified against
simulation in `tests/test_analysis.py`). The 100 % reference carries its own noise, which no thinning study removes.
Use 10 or more realizations per level; 3 to 4 give only rough SDs.

**Known low-count effect** (measured with the old scatter multiplier k = 1.0): an unsmoothed DEW scatter estimate (twice the lower-window counts) biased the VOI total upward
as counts fell (+6 % at 4 s, +22 % at 1 s per view in BED1) when combined with resolution recovery; smoothing the
estimate by 10 to 20 mm removed it (within 2 %). The default is therefore 15 mm. Keep the same reconstruction settings
at every count level when comparing.

## Caveats

* Thinning only removes counts from stored integers; if the vendor altered them (e.g. scaling) the result is only
  approximately Poisson.
* `RadionuclideTotalDose` is 0 and no half-life or injection time is stored; decay correction and activity calibration
  must come from your own records.
* Beds are reconstructed individually (no stitching).
* Reconstruction takes about 4 s per full pass over all views and rows (about 1.5 s for 50 rows); a 12 x 8 reconstruction
  of 104 rows takes about 1 minute, so limit the axial rows around the VOI for large studies.
* For final dosimetry conclusions, confirm the chosen scan time with your vendor reconstruction on a few of the thinned
  DICOM outputs, since low-count behaviour depends on the reconstruction method.

## Projection-angle tool (separate window)

```
python angles_main.py [projection.dcm | folder]     # or run_angles.bat
```

Asks which gantry angles are needed to measure a target VOI: can a subset of the acquired angles, evenly spaced or
chosen, reproduce the full acquisition? It shares the reader, projector and OSEM with the thinning tool but has its own
window. Code: `angle_info.py`, `angle_suggest.py` and `projstats.py` (analysis), `angle_gui.py`, `angle_sel_gui.py`,
`angle_sug_gui.py` and `angle_stats_gui.py` (window).

**Projection statistics** (tab on the right, filled as soon as data are loaded, no reconstruction needed): for every
bed and energy window the total counts, counts per head, mean / smallest / largest counts per projection (one head at
one gantry stop), the largest pixel, the count rate, and the total scaled to the seconds per stop set on tab 3. A second
table gives the photopeak counts a scan of each listed selection of stops would hold, for the bed shown and for all
loaded beds at the same gantry angles. Counts are as stored in the file (no decay, dead-time or sensitivity
correction). **Save statistics (CSV)** writes `projection_stats_<time>.csv` and
`projection_stats_selections_<time>.csv`; **Save results (CSV)** writes them too.

**Dead time** (same tab, code in `projstats.py` and `deadtime.py`). The projection files hold no dead-time or
count-rate field, so the loss is estimated: the recorded rate of all energy windows together, per head and
projection, goes through a paralyzable model, `recorded = true * exp(-true * tau)`, with the **Dead-time constant**
`tau` you enter (default 0.55 us, the estimate for this camera; remembered between sessions). A table lists, for every
bed and head, the mean and largest rate, the estimated loss and the correction factor. The windows cover the spectrum
up to the top of the photopeak window only, so the true wide-spectrum rate, and with it the loss, is somewhat higher
than shown.

**Measure effect on the reconstruction** reconstructs every loaded bed twice with the current settings, without and
with the correction, and lists the change of the whole image, of the hot region (largest region above the VOI
threshold) and of its voxels, next to what the counts alone predict. The correction tells OSEM that each projection
counted for only `1/factor` of its dwell (`E[P] = w * A f + S`); the scatter estimate comes from the recorded data,
which lost the same share. The normal reconstructions are **not** corrected. Source test (6 x 8, rows
24-104, tau 0.55 us): bed 1 records about 2,900 counts/s per head, loss 0.16 %, image +0.16 % (hot region +0.17 %);
beds 2 and 3 about 0.01 %. With an exaggerated 20 us constant the image follows the prediction (+6.5 % both).

1. **Reference + information**: reconstructs the bed, thresholds a target VOI, and computes per-view Fisher information
   with the reconstruction's own projector (attenuation, depth-dependent resolution, scatter). Both heads acquire
   together, so everything is per gantry **stop**. Plots: target information by angle and head, the predicted cost of
   skipping each stop, target-collimator distance, and counts.
2. **Angle selection** (main part): a selection is a set of stops; the others are left out as if the camera had skipped
   them. **Seconds per stop** sets the dwell at the used stops: the acquired dwell by default (nothing thinned), or
   shorter, simulated by binomial thinning of the counts (one draw per seed; an extra row *All stops at x s* gives the
   shorter scan with every stop). The comparison is always with all stops at the full acquired dwell. Each selection is reconstructed and compared with the
   reconstruction from all stops. Rules, for any list of stop counts: evenly spaced; highest information; lowest
   Cramer-Rao bound (backward elimination), with or without a limit on consecutive skipped stops; one arc; random
   (baseline); repeating keep/skip; **custom lists** such as `1-7, 11-20, 31-48` or `1-48:2`; and **leave out one
   block** at every position, which shows directly which angles the reconstruction depends on. Reported per selection:
   VOI total, peak, voxel difference in the VOI, whole-image difference, the VOI re-drawn on its own image, the largest
   gap, and scan time. A **noise-free check** repeats each reconstruction with noise-free projections of the reference,
   which isolates the effect of the angular sampling from having fewer counts. Optional **independent pairs** draw
   two independent scans at the chosen seconds per stop (at most half the acquired dwell) to give each selection's noise. The *Selection images* tab shows the
   all-stops image, the selection and the difference.
   **Save reconstructed volumes** writes the images of the selections you tick (and the all-stops reference) to a new
   `angle_volumes_<time>` folder: as **DICOM** (one multi-frame NM reconstruction series per volume, positioned in the
   scan's frame of reference so it opens on the CT and beside the vendor reconstruction) and/or **NumPy** (`.npy`,
   float32, slice i = detector row first row + i). Values are counts per view per voxel, not Bq/mL; all files of one save
   share one pixel scale (RescaleSlope, a real-world value mapping, and the image comment). `volumes_index.csv` lists the
   files with their stops. Only measured-data reconstructions are kept, not the noise-free or pair ones. Volumes
   are saved at the seconds per stop set on the tab (also for the whole-body join, where every bed is thinned alike).
   **Position of the DICOM volumes:** the scanner writes its SPECT/CT alignment (a 0.4 degree tilt on the test data)
   into its own reconstruction but not into the projection files. When a scanner reconstruction of the same study is in
   the projection file's folder (or picked with *Other file...*), the dialog's *Place them as the scanner's own
   reconstruction is placed* option (on by default) gives the volumes that position: same voxel indices, same place, with
   slices matched on the rotation axis. On BED1 the source then lies within 0.5 mm of the vendor image (correlation
   0.94-0.96 through the DICOM geometry). Without it the volumes are placed with the rotation axis on the CT centre and
   no tilt, as this tool's attenuation map assumes: about 7 mm away vertically on BED1 (correlation 0.60-0.80). DICOM
   values are rounded to 1/65535 of the largest voxel: fine for hot regions, but the sum over a mostly empty volume
   reads about 0.2 % low, so use the NumPy files for exact values.
   **All beds joined into one volume** (`wholebody.py`; the same dialog, when every bed of the scan is loaded): each
   bed is reconstructed from the ticked stops with the reference's settings and the beds are joined into one whole-body
   volume, saved as `WB_*.dcm` / `.npy`. Each bed is reconstructed over the detector rows inside the field of view (80
   of 128 on the test data), limited to the CT's range when attenuation correction is on. Stops are matched between beds
   by **gantry angle**, because alternate beds rotate the other way (stop 1 of BED1 is stop 48 of BED2). Beds are placed
   on one grid of slices from their table positions (76 rows apart, so neighbours share 4 slices) and shared slices are
   cross-faded, each bed weighted by the slice's distance from that bed's edge. On the test data the joined volume has
   232 slices (vendor 233), the source lies within 0.5 mm of the vendor image and the whole-volume correlation is 0.94;
   the joints could not be compared because the source test has no activity there. Three beds at 12 x 8 OSEM with all
   stops take about 4 minutes.
3. **Suggest stops** (`angle_suggest.py`): searches for the stops with the lowest predicted error of the VOI total, for
   each stop count you list. Because the information model picks the wrong angles (below), a selection is scored by what
   the *reconstruction* does with it, using a fast stand-in: a box around the target is divided into small patches, each
   forward-projected once with the full projector, and the same OSEM (subsets, updates, start) is run on the few hundred
   patch values using only the selected views (about 0.3 s instead of 10 s). **Bias** is the noise-free result against
   all stops; **noise** is computed exactly to first order by stepping backwards through the OSEM updates (no random
   numbers, so selections are compared without noise in the comparison), for any planned dwell; the search minimises
   sqrt(bias^2 + noise^2). It starts from evenly spaced stops (every offset), spacing that follows the information, and
   the gap-limited bound selection, then moves single stops while the error keeps falling. The winner is checked against
   even spacing on simulated noisy scans, random selections show how much the choice matters, and stop counts can be
   compared at the same dwell per stop or the same total scan time. Suggestions are added to the selection list;
   **Reconstruct the suggestions to confirm** runs the full OSEM, and a *Predictor check* panel compares the fast model
   with the full reconstruction for every selection reconstructed so far. It needs a full acquisition of the same object
   (for example the first time point of a dosimetry series). The fast model is limited to **Max patches** (default 800)
   and 1.5 GB: for a large target or a 1-voxel patch the patches are enlarged automatically (axially first) and the
   status line says so; limiting the rows around the target keeps it fine and quick to build.
4. **Dwell time per angle** (last tab on the left, uses thinning): designs with the same total time (uniform; dwell
   proportional to information^gamma; CRB-optimal; fewer stops) are applied by per-stop thinning and reconstructed with
   OSEM that models the per-view dwell. Pairs of scans come from **disjoint** shares of the counts, so they are
   independent Poisson scans (requires every dwell <= half the acquired dwell). **Pilot mode** simulates an adaptive
   acquisition whose design is computed from a short uniform pilot alone.

**Findings on the supplied BED1** (48 stops x 2 heads over 180 degrees, 8 s, 6 x 8 OSEM, rows 24-56; one dataset):

| Selection | Stops | VOI total vs all stops | Noise-free |
|---|---|---|---|
| Evenly spaced | 36 / 24 / 16 / 12 | +0.4 / +0.3 / -0.2 / +2.7 % | +0.2 / +0.1 / -0.4 / +0.3 % |
| Random (3 each) | 36 / 24 / 16 / 12 | within 2 / 3.2 / 1.5 / 9.5 % | within 1.8 / 3.9 / 2.2 / 2.5 % |
| Lowest bound, limited gaps | 36 / 24 / 16 / 12 | -6.5 / -8.3 / -1.7 / +1.0 % | -2.8 / -4.6 / -1.5 / +0.9 % |
| Lowest bound | 36 / 24 / 16 / 12 | -6 / -16 / -23 / -30 % | -2 / -9 / -16 / -23 % |
| Highest information | 36 / 24 / 16 / 12 | -16 / -41 / -49 / -64 % | -12 / -32 / -42 / -56 % |
| Keep 7 / skip 3 | 35 | -1.4 % | -0.6 % |
| 1-7, 11-20, 31-48 | 35 | -13.1 % | -8.1 % |
| One block of 4 left out (12 positions) | 44 | -4.7 to +2.1 % | -3.1 to +1.3 % |

* Target information per stop varies only 0.78-1.20x, and the most informative stops are neighbours. Selections that
  follow the information therefore leave a wedge of angles unsampled, and the VOI total drops (limited-angle blurring
  moves activity out of the VOI). The same number of stops evenly spaced reproduces the full acquisition.
* What predicts the error is the **widest gap** between used angles, not the information kept: 35 stops with gaps of 3
  give -1.4 %, 35 stops with one gap of 10 give -13 %.
* Leaving out a block of 4 stops costs most at stops 21-32, the stops the information model ranks *lowest*; so the model
  is not a guide to which angles the reconstruction needs.
* The noise-free column shows this is angular sampling, not counts. For evenly spaced stops the noise-free error stays
  below 0.5 % down to 12 stops; the measured values scatter more because fewer stops also means fewer counts.
* At half dwell (4 s per stop, 6 independent pairs, so SDs are rough): all 48 stops SD 2.3 %; 24 evenly spaced SD 2.6 %
  and +0.25 +/- 0.46 % against all stops in the same scan; 16 evenly spaced -0.1 +/- 0.9 %; 12 evenly spaced
  +2.7 +/- 0.9 %; keep 7 / skip 3 -1.4 +/- 0.3 %; 1-7, 11-20, 31-48 -13.2 +/- 0.4 %.
* Dwell redistribution shows the same thing: information-driven dwell designs read 11-16 % low even noise-free, while
  uniform dwell and 24 evenly spaced stops at double dwell stay within 1 %.

**Suggest stops on the same data** (fast model with 320 patches of 2x2x2 voxels, built in 3.5 min; each search about
80 s for six stop counts):

* The fast model reproduces the full noise-free OSEM: over the 47 selections above r = 0.999, RMS difference 0.95 %
  (0.46 % where the error is below 5 %), and within 1.3 % for eight further selections of 4 to 12 stops. Its predicted
  noise for all stops at 4 s (2.25 %) matches independent half-dwell pairs of the real data (2.3 %) and simulated noise.
* **The search does not find anything better than evenly spaced stops for 8 or more stops** (predicted gain at most
  2 %). Noise depends almost only on how many stops are used, not which (1.79-1.82 % across very different 36-stop
  selections), and bias is lowest for even spacing. A typical random selection is clearly worse (24 stops: median
  2.5 % against 2.2 %, worst 5.9 %).
* At 8 s per stop the predicted total error is 1.6 % for 48 stops and 1.8 / 2.2 / 2.8 / 3.3 / 3.9 % for 36 / 24 / 16 /
  12 / 8 evenly spaced stops. At the **same total scan time** (48 x 4 s) it stays at 2.2-2.3 % from 48 down to 8 stops:
  for this source, fewer evenly spaced stops with longer dwell lose nothing and save gantry motion.
* With 6 stops the arrangement starts to matter: plain even spacing is biased -3.9 % (full OSEM: -5.2 %), and the search
  finds stops 8, 18, 24, 32, 40, 48 with -0.2 % (full OSEM: -0.8 %).
* A first version that scored selections on 12 simulated noisy scans chased the noise (it won on its search scans and
  lost on fresh ones); the exact noise calculation removed that.

This is one point-like source, which needs few angles; extended or multi-organ distributions will need more. Repeat on
patient-like data before changing a protocol.

## Batch protocol study

Runs a chosen mix of acquisition times and numbers of gantry stops through the whole chain and compares every
whole-body reconstruction with the full acquisition (all stops, full dwell), with the low-count behaviour in front.
Code: `protocol_study.py` (engine), `study_figures.py`, `study_report.py`, `study_main.py` (command line),
`angle_study_gui.py` (dialog).

```
python study_main.py DATA_FOLDER --out RESULTS --dwell 8,4,2,1 --stops 48,24,16,12 --draws 5
python study_main.py DATA_FOLDER --out RESULTS --pairs 4x48,2x48,8x24      # only these: seconds x stops
python study_main.py --out RESULTS --redraw                                # figures and report again, no reconstruction
```

or **Batch protocol study (times x stops)...** in the angle tool, which uses the reconstruction settings of the left
panel and lets you tick the combinations in a grid.

* **Protocols.** Evenly spaced stops at a dwell per stop, plus optional own stop sets. A shorter dwell is a binomial
  share of every count (all energy windows together); unused stops are dropped. All loaded beds are reconstructed with
  their full row range and joined.
* **Draws.** Each shortened protocol is repeated with independent draws (`--draws`). A protocol at the full acquired
  dwell has nothing to draw, so it runs once and its noise is not measured.
* **Regions**, defined once on the reference after a 10 mm smoothing, the same voxels for every protocol: the whole
  image, the active region, each bed, **intensity bands** (share of the reference maximum; the low bands are the
  low-count part of the image) and **hot-spot VOIs** grown round the local maxima of the reference (at least 2 % of the
  maximum, voxels above half the local peak within 40 mm), so the VOIs span a wide range of count levels. A label
  volume (`--labels file.npy`, whole-body grid) adds your own VOIs.
* **Measures.** Bias of each region total against the reference (mean over the draws), its standard deviation over
  the draws divided by sqrt(1 - dwell/acquired dwell) (the draws share one data set, see Statistics), total error,
  voxel NRMSE and correlation in the active region, photopeak counts in total, per bed and per projection, and
  whether every VOI is within the tolerance (`--tol-bias`, `--tol-sd`; default 5 % and 10 %).
* **Output folder.** `REPORT.md` (summary, methods text, tables, figure captions, limitations), `protocols.csv`,
  `regions.csv`, `region_results.csv`, `draws.csv`, `results.json`, five figures as 300 dpi PNG and vector PDF
  (protocol grid, bias by intensity band, VOI bias and noise by level, worst VOI against counts per projection,
  coronal projections), and `cache/`.
* **Continuing.** Finished reconstructions are remembered in `cache/`. Running again into the same folder with the same
  data and reconstruction settings only computes what is missing, so a study can be stopped, or extended with more
  protocols or draws.
* **Privacy.** The output holds series descriptions and acquisition parameters only: no names, IDs, dates or file
  paths.

The bias is relative to the reference image, which has its own noise; regions are automatic, not organ contours;
scan times are stops x dwell without gantry or bed motion. `REPORT.md` lists the limitations in full.

## Tests

```
python -m unittest discover -s tests -v
```

The tests that use real projections are skipped unless the data are present. No scan data are kept in this
repository: put a study in `SourceTest/` (ignored by git) or point the environment variable `SPECT_TEST_DIR` at a folder
that holds the projection files (`IMG-0002-00001.dcm` ...) and the CT series.
