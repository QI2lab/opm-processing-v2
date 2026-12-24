# Simulator and processing tests

| Geometry | Fluorescent target |
| --- | --- |
| Points | 32 distributed emitters |
| Sphere | 10 µm diameter, 12 meridians, 1 µm tube diameter |
| Sphere mosaic | 63 spheres across 4 X × 2 scan Y × 2 Z ROIs, 10% overlap on each axis |
| Siemens star | 100 cycles, 350 nm thick |
| Line pairs | 0.15, 0.23, 0.35, 0.53, 0.8 and 1.2 µm spacing |

| Optical setting | Values |
| --- | --- |
| Grid and field | 50 nm pitch, 1900 × 256 sensor at 116 nm per specimen pixel |
| Excitation and emission | 488 and 637 nm, acquired separately |
| Gaussian sheet | 30°, NA 0.3 |
| OPM detection | pyOTF vectorial O1 (NA 1.35) → DM → O2 (NA 0.95) → 30° O3 (NA 1.0) |
| Immersion and sample index | 1.4 |
| X profiles | Uniform, cosine² taper to 25% at edges, same taper with a 50% central Gaussian dip (FWHM 20% of field width) |
| Mirror and stage scan steps | 0.4, 0.8 and 1.2 µm |
| Projection scan step | 0.4 µm |
| Detectable rate | 10,000 photons/ms per unit of integrated fluorescence at peak excitation |

| Camera setting | Values |
| --- | --- |
| Sensor | 1900 × 256, 6.5 µm pixels, 56× magnification |
| Exposure | 0.5 and 10 ms |
| Readout | 100 ADU offset, 0.24 e⁻/ADU, 16-bit unsigned |
| Noise | Poisson shot noise and 1.6 e⁻ RMS Gaussian read noise |
| Camera correction | 200 × 200 uniform exposures at 1, 24 and 240 expected photons per pixel |

## Run the hosted CI selection

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python -m pytest -m cpu "@tests/ci.txt" -q
```
