# export-ome-tiff

Export the highest-resolution volume and its maximum-Z OME-Zarr to OME-BigTIFF
with channel and spatial metadata. Uses zlib level 8 and prediction.
Accepts an acquisition/output directory or an explicit full-volume store and
writes beside the source stores. Directory selection prefers fused data, then
deconvolved deskewed data, then deskewed data. Unfused processed stores must contain
exactly one position; multi-position data must be fused first. For single-position
data, the corresponding `*_max_z_decon_deskewed.ome.zarr` or
`*_max_z_deskewed.ome.zarr` is exported alongside the volume.

| Option | Description |
| --- | --- |
| `--output PATH` | Set the destination directory. |
| `--workers VALUE` | Set compression workers; default 4. |
| `--overwrite` | Replace existing TIFF exports. |
| `--metadata-only` | Repair existing exports' OME XML encoding without rewriting pixels. |

```bash
uv run export-ome-tiff "/path/to/acquisition" --overwrite
uv run export-ome-tiff "/path/to/sample_decon_deskewed.ome.zarr"
```

Append `--help` to list all options and defaults.
