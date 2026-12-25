# Simulator and processing tests

| Hosted CPU checks | Coverage |
| --- | --- |
| Simulator units | Point geometry, illumination, moving sheet, oblique point response, photon binning and camera statistics |
| Processing units | Stage and projection metadata, camera correction, clipping, column gain and illumination correction |
| Integration | One 488 nm mirror scan of 32 points at 0.4 µm and 10 ms with edge taper and a central dip. Run `process()` on the saved OME-Zarr and compare deskewed peaks with the Cartesian reference. |

[Specimens and acquisition settings](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/README.md)

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python -m pytest -m cpu "@tests/ci.txt" -q
```

Hosted CI runs `tests/ci.txt` on Ubuntu and Windows. The manual Science
validation workflow runs camera correction on a qualified CPU or GPU runner.

[Test conventions](https://github.com/qi2lab/opm-processing-v2/blob/main/tests/CONTRIBUTING.md)
