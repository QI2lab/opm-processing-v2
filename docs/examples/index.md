# Simulation and deconvolution

## Generate a simulated acquisition

Install the simulator and the opm-v2 writer from a checkout.

```bash
uv sync --extra simulation
uv pip install --no-deps "opm-v2 @ git+https://github.com/QI2lab/opm-v2@c36b5209899ab9e097c1f24229358d2f3445e165"
```

Run the following with `uv run --no-sync python` to write one complete 3D scan.
Use `"spheres"` for the 4 × 4 mosaic and `"stage"` for stage acquisition order.

```python
from pathlib import Path
from opm_processing.simulation import simulate_acquisition

simulate_acquisition(
    Path("points.ome.zarr"),
    "points",
    wavelength_nm=488,
    profile="uniform",
    scan_step_um=0.8,
    exposure_ms=0.5,
    mode="mirror",
)
```

For in-memory images, use `load_config()` from `opm_processing.simulation`
with `lab_scene.make_lab_scene`, `optics.render_scan` and `camera.capture_scan`.

## Deconvolution usage

The example processes an OME-Zarr using its recorded acquisition calibration:

```bash
uv run python scripts/deconvolve.py "/path/to/acquisition.ome.zarr" --output "/path/to/processed"
```

Its Python call is:

```python
from pathlib import Path
from opm_processing.process import process

process(
    root_path=Path("/path/to/acquisition.ome.zarr"),
    deconvolve=True,
    save_float32=True,
    output=Path("/path/to/processed"),
)
```

The pipeline selects each channel, timepoint and position using the stored axes.
Camera calibration and scan geometry come from the OME-Zarr; missing read-noise
calibration selects the no-read-noise model. Theoretical PSFs use the processing
defaults for the silicone objective and channel wavelengths unless optical
calibration and emission wavelengths are recorded. Measured PSFs can be supplied
instead with `decon_psf_paths=[Path(...), ...]`, in channel order.

See [deconvolution parameters and metadata](../methods/deconvolution.md) for the
array API, units, required optical fields, illumination handling and FFT tiling.
