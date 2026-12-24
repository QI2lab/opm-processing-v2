# Simulator audit · 2026-12-24

Source review of `63f9e70` from Cartesian scene construction through OME-Zarr
writing, including the simulator tests, shared fixtures and installed upstream
packages. The initial review ran no simulations.

## Follow-up review · 2026-12-24

All ten findings are addressed.

| # | Change | Verification |
|---|---|---|
| 1 | The geometry test reads `pixel_size_um`. [`load_config()`](src/opm_processing/simulation/__init__.py) owns the relay magnification and rounding. | A source search found no second calculation in simulator tests or fixtures. The mosaic geometry test passed. |
| 2 | For fresh acquisitions the [recording fixture](tests/simulator/test_integration.py) observes the real renderer's output. The reference runs `capture_scan()` independently of the writer's `capture_exposures()`. Projection runs `sum_projection()` independently on the same optical planes. | The five line-pair comparisons passed without setting up a second optical volume. All five passed again in a new process that read the stores and rendered a fresh reference. |
| 3 | [`camera_events()`](src/opm_processing/simulation/saving.py) supplies the shared scene origin as `scan_reference_z_um = 0`. opm-v2 calculates laboratory Z. Its depth planner would also move stage X, so the writer keeps the supplied physical commands. | The [mosaic writer test](tests/simulator/test_saving.py) reopened three frames per position across 16 ROIs. All 48 physical XYZ commands and both laboratory depths (±6.682 µm) matched the scene. |
| 4 | [`detection_psf()`](src/opm_processing/simulation/optics.py) uses pyOTF’s `HanserPSF.PSFi` one depth at a time. It retains the central crop and normalizes it using the full focal plane. | Both Cartesian point-image tests passed. The scan and point kernel share this function. Only the OPM relay and O1/O2 diagnostics still propagate individual complex pupils. |
| 5 | [`o3_psf()`](src/opm_processing/simulation/fields.py) now returns the calibrated specimen axis, intensity cube and focal sum. The scan, point response and MTF measurement all use that axis. | No caller supplies a cube shape. Both wavelengths passed the centering and normalization tests. |
| 6 | [Cartesian sampling](src/opm_processing/simulation/scan.py), [Z summation](src/opm_processing/simulation/optics.py) and [reference capture](tests/fixtures/optics.py) are shared. The MTF test uses the detector illumination fixture. | All 64 Z coordinates, three illumination fields, projected kernels and digitized line-pair projections matched `7e8f578` exactly at the tested settings. |
| 7 | The [writer](src/opm_processing/simulation/saving.py) records the simulator configuration through opm-v2. Generation and reuse both call [`open_simulation()`](tests/fixtures/optics.py). | Both paths accepted five matching stores. The check rejected an older unverified store and changes to optics, target, mode, step, profile, wavelength or exposure. |
| 8 | [`pixel_weights()`](src/opm_processing/simulation/camera.py) uses `xp.diff(edges)`. Projection still integrates spatially varying rates. | The sparse weights and indices matched `7e8f578` exactly for 594 → 256, 4,408 → 1,900 and 64 → 16 samples. |
| 9 | [`_capture_frames()`](src/opm_processing/simulation/camera.py) bins each plane once for single and multiple exposures. | Both exposures matched `7e8f578` pixel for pixel in a batch and individually with default seeds and seeds 0 and 1. |
| 10 | Collection uses [scene metadata](src/opm_processing/simulation/lab_scene.py). The reader uses the recorded position count and OME series order. | The 16-position writer check passed. Collection retained 390 generation cases, 1,440 saved-volume comparisons and 120 saved projections. |

For findings 1–3, seven geometry and saving tests passed on the GPU. Five
integration tests passed on both fresh and reused stores. The line-pair cases used 488 nm, uniform
illumination and 0.4 µm steps. Mirror and stage used 0.5 and 10 ms. Projection
used 0.5 ms. The full optical mosaic and column-gain integrations were outside
this focused run. Existing files on disk retain their original metadata.

### 4. Cartesian detection

At each wavelength, direct pyOTF matched the axes and all 232,897 returned
float32 voxels from `6bbd2fe` exactly. This held for a single 97-plane call,
16-plane groups and individual planes. Peak live CuPy allocations on the
RTX 3090 were measured without a memory limit.

| Wavelength | `6bbd2fe` | All 97 planes at once | 16 at a time, retaining full planes | One at a time, retaining only the crop |
|---|---:|---:|---:|---:|
| 488 nm | 1,698 MiB | 9,016 MiB | 1,756 MiB | 136 MiB |
| 637 nm | 2,888 MiB | 15,341 MiB | 2,988 MiB | 230 MiB |

### 5. O3 grid

At 488 and 637 nm, the full 315³ response, focal sum, oblique axes, 32 emitter
positions and common MTF window extent matched `3d20de5` exactly on the GPU.
The centered 488 nm line-pair frame also matched pixel for pixel. The scan
still determines FFT padding separately from the calibrated optical grid.

### 6–10. Shared references, saved acquisitions and camera

The final GPU selections passed 32 tests on fresh inputs and 11 on reused
stores. The saved line-pair cases used 488 nm, uniform illumination and
0.4 µm steps. One 10 ms mirror scan ran through `process()` with deskew.
The Cartesian projection comparison used 488 and 637 nm with the tapered
profile and central dip. The full matrix was collected only.

## Findings

| # | Priority | Finding at the reviewed revision | Recommended action |
|---|---|---|---|
| 1 | High | [Mosaic test](tests/simulator/test_lab_scene.py) derives pitch from refractive indices. The simulator uses the relay focal lengths. Both round to 116 nm today. | Read the calibrated specimen pitch from `load_config()`. |
| 2 | High | [Integration tests](tests/simulator/test_integration.py) and [saved acquisition fixtures](tests/fixtures/optics.py) can render the same optical volume twice for one comparison. | Share the optical input between the camera reference and serialization. Preserve independent checks of the saved pixels and the complete acquisition path. |
| 3 | High | [Event setup](src/opm_processing/simulation/saving.py) provides bare XYZ positions. opm-v2 uses each tile's Z as its own reference, making every laboratory Z zero even though the physical Z values differ. | Review upstream depth planning and supply a common scene reference while preserving the signed stage trajectory. |
| 4 | Medium | [Cartesian detection](src/opm_processing/simulation/optics.py) extracts and propagates six O1 components individually. | Check direct pyOTF `HanserPSF.PSFi` against this independent reference at both wavelengths, including peak GPU memory, before simplifying. |
| 5 | Medium | [Fields](src/opm_processing/simulation/fields.py), [optics](src/opm_processing/simulation/optics.py) and [metrics](src/opm_processing/simulation/metrics.py) assemble O3 grid dimensions separately. | Give the PSF generator ownership of the calibrated grid. |
| 6 | Medium | [Shared fixtures](tests/fixtures/optics.py) and callers repeat Cartesian sampling, detector illumination and Z summation. | Share the reference setup and Cartesian projection operations. |
| 7 | Medium | [Generation](tests/simulator/generate.py) and [reuse](tests/fixtures/optics.py) can accept an existing store by name without verifying the optical configuration. | Verify acquisition identity and optics before reuse. |
| 8 | Low | [Camera binning](src/opm_processing/simulation/camera.py) integrates a constant array of ones to obtain interval widths. | Use `xp.diff(edges)` for these widths. Keep integration for varying rates. |
| 9 | Low | [Camera capture](src/opm_processing/simulation/camera.py) iterates separately for single and multiple exposures. | Share the iteration while preserving seeded noise streams and one binning pass per plane. |
| 10 | Low | [Fixture setup](tests/fixtures/optics.py) identifies multi-position acquisitions by the target name. | Derive position counts from scene or acquisition metadata. |

## Shared implementations

All five scenes use one OPM renderer. pyOTF supplies coherent propagation,
the vectorial response and Zernikes. CuPy and SciPy supply FFTs, interpolation
and sparse binning. Ryomen selects overlapping sections. The opm-v2 event
factory and `OpmDataHandler` supply event metadata and storage through ome-writers.

Keep the independent Cartesian microscope, the O1/O2 diagnostic relay and
direct point sampling for verification. The O3 intensity response needs a
padded real FFT for linear convolution. pyOTF's `OTFi` uses the unpadded grid.
