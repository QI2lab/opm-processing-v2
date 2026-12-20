# Geometry, optics and camera

| Geometry | Fluorescent target |
| --- | --- |
| Points | 32 distributed emitters |
| Sphere | 10 µm diameter, 12 meridians, 1 µm tube diameter |
| Sphere mosaic | 49 spheres across 4 × 4 ROIs, 15% lateral and 20% depth overlap |
| Siemens star | 100 cycles, 50 nm thick |
| Line pairs | 0.15, 0.23, 0.35, 0.53, 0.8 and 1.2 µm spacing |

| Optical setting | Values |
| --- | --- |
| Grid and field | 50 nm pitch, 1900 × 256 sensor at 115 nm per pixel |
| Excitation and emission | 488 and 637 nm, acquired separately |
| Moving Gaussian sheet | 30°, NA 0.3 |
| Detection | Vectorial PSF, NA 1.35 |
| Immersion and sample index | 1.4 |
| X profiles | Uniform, cosine² taper to 25% at edges, same taper with a 50% central Gaussian dip (FWHM 20% of field width) |
| Scan steps | 0.4, 0.8 and 1.2 µm |
| Detectable rate | 10,000 photons/ms per unit of integrated fluorescence at peak excitation |

| Camera setting | Values |
| --- | --- |
| Sensor | 1900 × 256, 6.5 µm pixels, ≈56.5× magnification |
| Exposure | 0.5 and 10 ms |
| Readout | 100 ADU offset, 0.24 e⁻/ADU, 16-bit unsigned |
| Noise | Poisson shot noise and 1.6 e⁻ RMS Gaussian read noise |
| Saved acquisitions | Mirror and stage, opm-v2 OME-Zarr |

## Run tests

```powershell
$run = Join-Path 'F:\temp' ("opm-simulation-" + [guid]::NewGuid())
uv run --no-sync python -m pytest tests/cpu/test_lab_scene.py tests/cpu/test_optics.py tests/cpu/test_camera_simulation.py tests/cpu/test_saving.py tests/cpu/test_datastore.py tests/cpu/test_camera_correction.py --basetemp $run -q

# GPU deconvolution at 0.4 µm. Save one independent camera repeat and report all three distances per ROI.
$repeat = Join-Path 'F:\temp' ("opm-repeat-" + [guid]::NewGuid())
uv run --no-sync python -m pytest tests/gpu/test_oblique_deconvolution.py --simulation-dir $run --basetemp $repeat --junitxml "$repeat.xml" -q -s

# Reuse both saved draws.
uv run --no-sync python -m pytest tests/gpu/test_oblique_deconvolution.py --simulation-dir $run --repeat-dir $repeat -q -s
```
