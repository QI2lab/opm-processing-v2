# Geometry and optics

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
| Excitation and emission | 405, 488, 561, 637 and 730 nm |
| Moving Gaussian sheet | 30°, NA 0.3 |
| Detection | Vectorial PSF, NA 1.35 |
| Immersion and sample index | 1.4 |
| X profiles | Uniform, cosine² taper to 25% at edges, same taper with a 50% central Gaussian dip (FWHM 20% of field width) |
| Scan steps | 0.4, 0.8 and 1.2 µm |
| Test dose | 10,000 photons per unit of integrated fluorescence at peak excitation |
| Noise | Poisson photon counts only |

## Run tests

```powershell
uv run --no-sync python -m pytest tests/cpu/test_lab_scene.py tests/cpu/test_optics.py -q
```
