# Camera correction tests

| Test file | Coverage |
| --- | --- |
| `tests/processing/test_camera_correction.py` | Corrected mean and variance at 24 and 240 photons, clipping at 1 photon |

[Specimens and acquisition settings](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/README.md)

```powershell
uv run --no-sync python -m pytest tests/processing/test_camera_correction.py -q
```

The simulation runs in memory using CuPy when CUDA is available and NumPy
otherwise. Set `CUDA_VISIBLE_DEVICES=-1` to select the CPU.

Hosted CI runs camera correction on CPU. The manual Science validation
workflow runs the same tests on a qualified CPU or GPU runner.

[Test conventions](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/CONTRIBUTING.md)
