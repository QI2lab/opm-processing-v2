# Camera correction tests

| Test file | Coverage |
| --- | --- |
| `tests/cpu/test_camera.py` | Offset, gain, clipping, rounding, read noise and detector coordinates |
| `tests/cpu/test_camera_correction.py` | Calibrated counts on fluorescent features in simulated scans |

[Specimens and acquisition settings](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/README.md)

```powershell
uv run --no-sync python -m pytest tests/cpu/test_camera.py -q
uv run --no-sync python -m pytest tests/cpu/test_camera_correction.py -q
```

The simulation runs in memory using CuPy when CUDA is available and NumPy
otherwise. Set `CUDA_VISIBLE_DEVICES=-1` to select the CPU.

Hosted CI runs the camera calibration checks. The manual Science validation
workflow runs the simulated scans on a qualified CPU or GPU runner.

[Test conventions](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/CONTRIBUTING.md)
