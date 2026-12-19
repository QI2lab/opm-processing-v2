# Running tests

Run the unit and integration suites from the repository root using an installed development environment:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python -m pytest tests/cpu --strict-markers -q
$env:CUDA_VISIBLE_DEVICES = "0"
uv run --no-sync python -m pytest tests/gpu --strict-markers -q
```

GitHub Actions runs selected CPU numerical, geometry, optics, camera, metadata
and storage checks. The manual CPU science selection runs optics and camera units.
BaSiC fitting tests run only in the GPU suite;
cached-field correction and metadata checks remain on CPU.
The manual Science validation workflow provides the larger science selections
and full CPU/GPU suites on a qualified runner. GPU tests skip when CuPy or CUDA
hardware is unavailable; numerical and allocation failures remain errors.
BaSiC fitting additionally requires PyTorch CUDA; missing hardware skips these
tests before expensive fixture setup.
The existing GPU environment does not need to be synchronized to run tests.

## Geometry, optics and camera simulation

[Targets and optical settings](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/README.md)

```powershell
uv run --no-sync python -m pytest tests/cpu/test_lab_scene.py tests/cpu/test_optics.py tests/cpu/test_camera_simulation.py -q
```

## Test ownership

| Behavior | Primary owner |
| --- | --- |
| Cartesian fluorescent targets and ROI layout | CPU `test_lab_scene.py` |
| Light sheet, detection PSFs and fine-grid photon images | CPU `test_optics.py` |
| Camera binning, exposure and digitization | CPU `test_camera_simulation.py` |
| RL updates, consensus, KL and continuation | Focused GPU RLGC units; scalar FFT/KL operators in `test_gpu_processing.py` |
| Count splitting | GPU `test_photon_splitting.py` |
| Detector response and allocation fallback | GPU `test_rlgc_detector_response.py` units |
| Deskew interpolation and boundaries | CPU `test_opmtools.py` |
| Illumination estimation and sample selection | GPU `test_illumination.py` |
| Pair correlation, aliases and retries | GPU registration units; CPU registration units own geometry and graph solving |
| Metadata, time, ROI selection and checkpoint decisions | Focused CPU units |
| ROI crop planning and local registration context | CPU `test_roi.py` geometry units |
| Physical projection scale, brightness and color | CPU `test_export_projections.py` and `test_depth_color.py` |
| Video pixels, frame order and calibrated color | CPU `test_encode_projections.py`, `test_cli_helpers.py` and GPU NVENC units |
| ROI AO coverage and recorded depths | CPU `test_roi_ao.py` |

Shared fixtures provide controlled metadata, file structures and pixel arrays.
Tests use production algorithms and installed packages. Writable acquisitions,
outputs, checkpoints and observers remain function-scoped.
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
