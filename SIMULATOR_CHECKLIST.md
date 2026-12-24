# Simulator audit and working checklist

Reviewed revision `ee2a889` from scene construction through OME-Zarr writing.
This was a source review of the ten simulator modules, configuration, callers
and upstream implementations. No simulations or numerical tests were run.
Memory figures below are calculated array sizes. Peak GPU usage was not measured.

Work through the sections in order. Record verification alongside completed
items. Preserve the optical model, scientific tolerances and acquisition metadata.

## 1. Scene construction

- [x] [`make_lab_scene()`](src/opm_processing/simulation/lab_scene.py#L120)
  builds density and landmarks together. Removed the second dispatcher
  `specimen_density()` and the unused empty `specimens.points` configuration.
- [x] [`line_pairs()`](src/opm_processing/simulation/lab_scene.py#L207)
  computes subvoxel offsets once for all axes and lines.
- [x] [`SphereGrid`](src/opm_processing/simulation/lab_scene.py#L277)
  shares the outer radius with placement and reuses each sphere's bounds.
- [x] Removed the unused dense `meridian_spheres()` wrapper.
  [Mosaic access](src/opm_processing/simulation/lab_scene.py#L320) remains lazy.
- [x] [Point deposition](src/opm_processing/simulation/lab_scene.py#L172)
  uses `mass` for integrated fluorescence. This replaces the `photons` keyword.
- [x] Shortened the [geometry docstrings](src/opm_processing/simulation/lab_scene.py#L346)
  to describe each target, its axis order and units.

All five GPU geometry tests passed. Against `0a4e05c`, the grids, landmarks
and ROI positions matched exactly for all five targets. Density matched
voxel for voxel in the four dense scenes and in all 63 sphere regions of
the mosaic. The mosaic's ZY occupancy also matched exactly.

## 2. Coordinates and scan planning

Keep the [opm-v2 coordinate transforms](src/opm_processing/simulation/coordinates.py#L17).
For tilt θ, the scan and detector row coordinates are
`s = y − z cot θ` and `r = z / sin θ`. X is unchanged.

- [x] [`scan_axes()`](src/opm_processing/simulation/optics.py#L282) adds
  [`microscope.scan_margin_um`](src/opm_processing/simulation/simulation.json#L17)
  (1.2 µm per end) before rounding outward to whole scan steps. The Cartesian
  PSF extent and the 7.85 µm OPM response half-extent remain independent.

GPU checks matched the scan, row and X axes from `d5213c8` exactly for all
five scenes at 0.4, 0.8 and 1.2 µm. Varying either optical extent left all
15 grids unchanged. Increasing the margin by one step added one plane per
end to the line-pair scan at each spacing.

## 3. Illumination and optical propagation

All five geometries share one OPM renderer. Keep the size-based Ryomen selection,
the full response overlap and the separate Cartesian reference and O1/O2 diagnostic.

| Operation | Mathematical definition |
| --- | --- |
| Excited Cartesian fluorescence | $F_s = \rho L_x I_s$ |
| Coherent point response through pyOTF | $E_1 \to E_{\mathrm{DM}} \to E_2 \to E_3$ with mirror phase applied at the conjugate pupil |
| Detector intensity response after O3 | $h = \sum_c \lvert E_{3,c}\rvert^2$, then $H = \mathcal{F}(h)$ on the padded grid |
| Image formation | $G_s = \mathcal{F}^{-1}[\mathcal{F}(F_s) H]$, sampled at the detector coordinates |

- [ ] **High** — [`o3_scan()`](src/opm_processing/simulation/fields.py#L535)
  handles optical setup, FFT sizing, chunking, illumination, convolution,
  sampling and calibration. Keep one scan driver. Give convolution and detector
  sampling clear responsibilities, such as `convolve_fluorescence()` and
  `sample_detector()`.
- [ ] **High** — Remove the circular dependency between
  [`fields.py`](src/opm_processing/simulation/fields.py#L28) and
  [`optics.py`](src/opm_processing/simulation/optics.py#L398).
  The point reference also [imports back into fields](src/opm_processing/simulation/optics.py#L195).
- [ ] **Medium** — Move [`_row_frequency()` and `_glass_index()`](src/opm_processing/simulation/optics.py#L107)
  next to their only consumers in the O3 implementation.
- [ ] **Medium** — Distinguish the [lateral profile applied to the ROI](src/opm_processing/simulation/optics.py#L241)
  from the [sheet or widefield irradiance](src/opm_processing/simulation/fields.py#L332)
  in function names and docstrings.
- [ ] **Medium** — Reuse the fixed detector row geometry across
  [scan steps and sections](src/opm_processing/simulation/fields.py#L571).
- [ ] **Medium** — Review the repeated photon calibration in the
  [renderer](src/opm_processing/simulation/fields.py#L569) and
  [point reference](src/opm_processing/simulation/optics.py#L204).
  Preserve independent point sampling for the analytical comparison.

## 4. GPU memory

- [ ] [`o3_scan()`](src/opm_processing/simulation/fields.py#L584) retains the
  original rates while [`render_scan()`](src/opm_processing/simulation/optics.py#L387)
  collects calibrated planes. Keep one calibrated volume and release completed
  intermediates promptly.

For a mosaic ROI, `145 × 594 × 4408` float32 samples occupy 1.41 GiB.
Two equivalent arrays occupy 2.83 GiB before the OTF and FFT workspaces.

## 5. Camera

For binned rate R, exposure t, relative column gain gₓ, Gaussian read noise ε,
offset b and conversion k in electrons per ADU, the camera draws
`N ~ Poisson(tR)` and records `clip(round(b + (gₓN + ε) / k))`.

- [ ] Consolidate static calibration checks from [`digitize()`](src/opm_processing/simulation/camera.py#L144)
  and [`camera_log_likelihood()`](src/opm_processing/simulation/camera_likelihood.py#L95)
  in `Camera.__post_init__()`. Keep input-specific checks at their call sites.
- [ ] Review [`pixel_weights()`](src/opm_processing/simulation/camera.py#L68).
  It creates a dense identity before sparse conversion. The 4,408-column float64
  identity alone occupies 148 MiB. Preserve fractional photon integration.
- [ ] Review whether [`bin_photon_rate()`](src/opm_processing/simulation/camera.py#L88)
  adds enough value over `bin_sensor_pixels()` to keep both interfaces.
- [ ] [Batch acquisition](src/opm_processing/simulation/__init__.py#L136)
  repeats sensor binning for multiple exposures of the same optical planes.
  Keep shot noise and read noise specific to each exposure.

## 6. File writing

Keep opm-v2 responsible for event creation, frame validation, storage and
completion. Preserve the signed stage step and recorded XYZ trajectory.

- [ ] [`camera_events()`](src/opm_processing/simulation/saving.py#L22)
  combines acquisition configuration and event generation. Separate these
  responsibilities and build the XYZ dictionary once per position.
- [ ] [`simulation_writer()`](src/opm_processing/simulation/saving.py#L152)
  materializes `scene.positions` three times. Reuse the position sequence.
- [ ] [`save_simulation()`](src/opm_processing/simulation/saving.py#L103)
  recalculates the scan grid for precomputed acquisitions. Reuse the original
  scan coordinates when available.
- [ ] Review the identical frame loops in `save_simulation()` and
  [`save_acquisition()`](src/opm_processing/simulation/saving.py#L204).
  Both already share `_frame_writer()`.

## 7. Scientific decision pending

- [ ] [`isolated_point_windows()`](src/opm_processing/simulation/metrics.py#L103)
  uses the historical Cartesian PSF half-extents of (2.4, 1.2, 1.2) µm in ZYX.
  The OPM response now has a 7.85 µm half-extent. The current windows have
  not been shown to contain complete isolated OPM responses. Agree on the
  appropriate measurement window before changing the MTF calculation or tests.
