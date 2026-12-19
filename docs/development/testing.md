# Running tests

Run the unit and integration suites from the repository root using an installed development environment:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python -m pytest tests/cpu --strict-markers -q
$env:CUDA_VISIBLE_DEVICES = "0"
uv run --no-sync python -m pytest tests/gpu --strict-markers -q
```

GitHub Actions runs the selected CPU numerical core, three projection-writer
routes, restored projection/color/sequence/AO units and resume/restart checks.
BaSiC fitting tests run only in the GPU suite;
cached-field correction and metadata checks remain on CPU.
The manual Science validation workflow provides the larger science selections
and full CPU/GPU suites on a qualified runner. GPU tests skip when CuPy or CUDA
hardware is unavailable; numerical and allocation failures remain errors.
BaSiC fitting additionally requires PyTorch CUDA; missing hardware skips these
tests before expensive fixture setup.
The existing GPU environment does not need to be synchronized to run tests.

Numerical sample sweeps live in focused units. The 24 noisy RLGC cases cover
line pairs and spheres at three photon budgets, native and coarse scan spacing,
and whole 50-plane or tiled 200-plane acquisitions. Illumination profiles and
the two tiled core sizes are balanced across those cases. Eight noisy deskew
cases retain whole/tiled layouts, specimen types and scan spacings.

The camera and reconstruction tests share 120 full-sensor cases. They cross
point sources and an 8 µm meridian sphere with the five channel PSFs (405, 488,
561, 637 and 730 nm), uniform and edge-tapered excitation, 0.4, 0.8 and 1.2 µm
scan steps and 0.5 and 10 ms exposures. The tests measure raw ADUs in fluorescent
regions selected before camera noise. Both exposures use the same photon rate.
The detector uses the recorded 100 ADU offset and 0.24 electrons/ADU conversion
and the [ORCA-Fusion BT Fast scan specification](https://www.hamamatsu.com/us/en/product/cameras/cmos-cameras/C15440-20UP)
of 1.6 electrons RMS. The 1900 × 256 frames span the complete source and PSF.
The separate historical 10 µm sphere needs 384 rows to include both poles.

Each behavior has one primary test family; integrations check the interaction
of those components against the same original physical truth.

| Behavior | Primary owner |
| --- | --- |
| Reconstruction recovery and noise | GPU `test_rlgc_physics.py::test_tiled_gc_recovers_noisy_extended_objects_without_rl_noise` (24 cases) |
| Known object, fluorescence, localization and missing planes | GPU `test_rlgc_undersampled.py`; actual saved objects in `test_acquisition_deconvolution.py` |
| Points, dim backgrounds, camera noise and planar recovery | GPU `test_rlgc_recovery.py` |
| Directional Rayleigh pairs and independent camera likelihood | Focused GPU `test_rlgc_physics.py` units |
| Full physical specimen matrix | `physical_camera_sample`: points, line pairs, meridian sphere and Siemens star; CPU `test_physical_forward_model.py` camera statistics and sampling; GPU `test_physical_specimens_reconstruct_independent_camera_data` |
| RL updates, consensus, KL and continuation | Focused GPU RLGC units; scalar FFT/KL operators in `test_gpu_processing.py` |
| Count splitting | GPU `test_photon_splitting.py` |
| Detector response and allocation fallback | GPU `test_rlgc_detector_response.py` units |
| Deskew interpolation and boundaries | CPU `test_opmtools.py`, including eight noisy physical cases |
| Illumination estimation and sample selection | GPU `test_illumination.py` |
| Pair correlation, aliases and retries | GPU registration units; CPU registration units own geometry and graph solving |
| Metadata, time, ROI selection and checkpoint decisions | Focused CPU units; corresponding workflows own persistence and recovery |
| ROI crop planning and local registration context | CPU `test_roi.py` geometry units |
| Physical projection scale, brightness and color | CPU `test_export_projections.py` and `test_depth_color.py` |
| Video pixels, frame order and calibrated color | CPU `test_encode_projections.py` and `test_cli_helpers.py`; GPU NVENC units and `test_cli_video.py` |
| ROI AO coverage and recorded depths | CPU `test_roi_ao.py` |

The main writer-backed integrations exercise representative processing routes.

| Route | Time × position × channel | Reconstruction |
| --- | --- | --- |
| Native stage with fitted illumination | 2 × 1 × 2 | Whole |
| Native mirror with lines and a known placement error | 1 × 2 × 1 | Explicit scan chunks |
| Live sparse stage with a sphere and supplied illumination | 1 × 1 × 1 | Whole |
| Native stage adjacent mosaic | 1 × 2 × 1 | Disabled |
| Native stage adjacent mosaic with content-aware fusion | 1 × 2 × 1 | Disabled |
| Sparse stage adjacent mosaic | 1 × 2 × 1 | Automatically planned chunks |

The calibrated route owns time/channel reconstruction routing. The native tiled
pair owns placement-error recovery and full-volume coincident blending. The
adjacent mosaics own overlap and block-boundary behavior. Focused stage placement,
combined-channel and cropped-reconstruction cases retain their distinct geometry
and optical metadata contracts.
The live-resume integration delivers a later tile and completion event only after
the first output is durable. Streaming decisions remain in the CPU lifecycle
units; the live sphere route covers their composition with actual reconstruction.
Storage and checkpoint checks use CPU processing; GPU command checks exercise
illumination, deconvolution or fusion, including registration. The manual GPU
science selection includes the BaSiC fitting tests, all 24
noisy RLGC units and the five main numerical integrations; the full suite also
runs the focused workflow checks.

The restored planar and scan-object workflows retain source-error, photon-count,
localization, time/channel, stage-direction and saved-coordinate checks. They use
the real acquisition writer and generate inverse PSFs inside processing. Full
camera fields provide complete optical context around the restored sources.
The existing pipeline fixture checks every persisted block against the actual
formatted pixels and requires each channel PSF to be generated once per run.
The restoration map and deliberate API adaptations are recorded in
[`docs/test-refactor-audit/RESTORATION.md`](../test-refactor-audit/RESTORATION.md).

Shared fixtures provide controlled metadata, file structures and pixel arrays.
Tests use production algorithms and installed packages. Synthetic acquisitions
share production optics through the forward model in `tests/simulation/`.
Bounded session caches retain only immutable optical expectations and fixed camera
realizations. Writable acquisitions, outputs, checkpoints and observers remain
function-scoped. Small-array thread limits apply only to analytical unit fixtures.
The CUDA fixture caps the CuPy pool at 8 GiB, preserves any smaller existing cap,
and releases module work buffers. Individual allocation tests set smaller limits.
This is a CuPy allocation cap, not a limit on independent library allocators.
Coverage can be recorded during these same runs with `-p pytest_cov --cov
--cov-branch --cov-context=test`. Keep CPU and GPU coverage data separately before
combining results from the same commit; test contexts distinguish unit ownership
from integration execution. Numerical assertions remain necessary for compiled
Numba and CUDA kernels, which Python line coverage cannot measure.
See [test contribution rules](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/CONTRIBUTING.md)
for adding or changing cases.

Run repository checks before submitting:

```powershell
uv run --no-sync prek run --all-files
```
