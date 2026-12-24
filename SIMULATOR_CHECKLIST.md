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

Keep the [shared oblique coordinate transforms](src/opm_processing/simulation/coordinates.py#L17).
For tilt θ, the scan and detector row coordinates are
`s = y − z cot θ` and `r = z / sin θ`. X is unchanged.

- [x] [`scan_axes()`](src/opm_processing/simulation/scan.py#L41) adds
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

- [x] [`o3_scan()`](src/opm_processing/simulation/fields.py#L593) builds one
  transfer per scan and calls [`convolve_fluorescence()`](src/opm_processing/simulation/fields.py#L561)
  and [`sample_detector()`](src/opm_processing/simulation/fields.py#L578).
- [x] `optics.py` imports `fields.py` in one direction. Both use
  [`scan.py`](src/opm_processing/simulation/scan.py) for sampling and illumination.
- [x] [`_glass_index()`](src/opm_processing/simulation/fields.py#L383) and
  [`_row_frequency()`](src/opm_processing/simulation/fields.py#L410) sit with O3.
- [x] [`apply_lateral_profile()`](src/opm_processing/simulation/scan.py#L99)
  applies L(x) to the ROI. [`excitation_zy()`](src/opm_processing/simulation/scan.py#L167)
  supplies the sheet or widefield irradiance.
- [x] The driver computes [detector rows](src/opm_processing/simulation/fields.py#L623)
  once for all positions and sections. Interpolation uses the image origin and pitch.
- [x] The renderer and [point reference](src/opm_processing/simulation/optics.py#L87)
  share [`opm_photon_scale()`](src/opm_processing/simulation/fields.py#L480).
  The reference still samples each emitter directly without a specimen FFT.

All 13 selected GPU optics tests passed. Against `452d430`, the line-pair
rates matched exactly at −2.8, 0 and +2.8 µm for all three sheet profiles
and uniform widefield. Both modes also matched in a four-section Ryomen
check on an 80 × 320 region of the fine grid. The direct O3 and Cartesian
point references matched exactly at 488 and 637 nm.

## 4. GPU memory

- [x] [`o3_scan()`](src/opm_processing/simulation/fields.py#L661) releases the OTF
  and irradiance before calibration. It releases each float32 plane as
  [`render_scan()`](src/opm_processing/simulation/optics.py#L228) collects the
  float64 output. [pyOTF fields](src/opm_processing/simulation/fields.py#L242)
  are released after each component contributes to the intensity.

For a `145 × 594 × 4408` mosaic ROI, the calculated raw and calibrated sizes
are 1.41 and 2.83 GiB. Only one plane overlaps during conversion.

All 13 selected GPU optics tests passed. Light-sheet and widefield rates
matched `bfb62a5` exactly with and without Ryomen. For three full-detector
line-pair planes at 488 nm, live CuPy memory at the last yield fell from
523 to 60 MiB. Peak live memory stayed at 1,685 MiB during optical setup.
Four consecutive scans returned to baseline after releasing each result.

## 5. Camera

For binned rate R, exposure t, relative column gain gₓ, Gaussian read noise ε,
offset b and conversion k in electrons per ADU, the camera draws
`N ~ Poisson(tR)` and records `clip(round(b + (gₓN + ε) / k))`.

- [x] [`Camera.__post_init__()`](src/opm_processing/simulation/camera.py#L33)
  validates gain, read noise and ADC depth once. Digitization and likelihood
  retain their input checks.
- [x] [`pixel_weights()`](src/opm_processing/simulation/camera.py#L73) integrates
  between fine-cell and sensor edges to build sparse weights directly.
- [x] [`bin_sensor_pixels()`](src/opm_processing/simulation/camera.py#L84)
  is the single binning interface for photon-rate arrays.
- [x] [Batch acquisition](src/opm_processing/simulation/__init__.py#L136) uses
  [`capture_exposures()`](src/opm_processing/simulation/camera.py#L123) to bin
  each image once and draw shot and read noise separately for each exposure.

All 13 GPU camera units and eight 488 nm, 0.4 µm line-pair integration cases
passed. Weights matched `a5960a0` exactly at five axis sizes. Peak CuPy
allocation for 4,408 → 1,900 weights fell from 593 MiB to 302 KiB.
Three planes at two exposures used three binning calls. Seeded frames
matched exactly with and without column gain.

## 6. File writing

Keep opm-v2 responsible for event creation, frame validation, storage and
completion. Preserve the signed stage step and recorded XYZ trajectory.

- [x] [`_event_config()`](src/opm_processing/simulation/saving.py#L22) builds
  the shared acquisition settings. [`camera_events()`](src/opm_processing/simulation/saving.py#L60)
  creates one XYZ dictionary per position for all planes and timepoints.
- [x] [`simulation_writer()`](src/opm_processing/simulation/saving.py#L156)
  reuses the scene's [ROI indices](src/opm_processing/simulation/lab_scene.py#L36)
  and passes stage coordinates directly to the event planner.
- [x] [`save_simulation()`](src/opm_processing/simulation/saving.py#L119)
  accepts the original scan coordinates. Only mirror and stage acquisitions
  without supplied coordinates need a new grid.
- [x] Both save functions use [`_write_frames()`](src/opm_processing/simulation/saving.py#L250)
  to stream frames through the same opm-v2 handler.

All 78 saving units and five 488 nm, 0.4 µm line-pair integrations passed.
Across all three modes, saved calibration frames and metadata matched
`ac65704` exactly for the 16-position layout and a two-channel, two-timepoint
series. Supplied scan coordinates and projections required no grid calculation.

## 7. Point windows for MTF measurements

- [x] [`point_response_geometry()`](src/opm_processing/simulation/metrics.py#L106)
  encloses each emitter's sheet-weighted O3 response at 0.1% of its peak.
  The common window includes the deposition and interpolation margins.
- [x] [`isolated_point_windows()`](src/opm_processing/simulation/metrics.py#L138)
  retains the same complete, isolated emitters on both grids and reserves one
  outer voxel for background.

The GPU geometry check selected the same nine emitters in all seven 488 nm
acquisition and reconstruction pairs. Window sizes including the background
shell were 111, 31, 17 and 13 scan samples at 0.1, 0.4, 0.8 and 1.2 µm,
respectively, with 107 rows and 51 columns.
