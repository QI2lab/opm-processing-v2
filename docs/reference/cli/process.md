# process

Calibrate and deskew an acquisition, optionally deconvolving it. Saves uint16
output beside the acquisition by default.

With `--deconvolve`, 3D scan refinement is inferred from recorded spacing toward
0.4 micrometers. For example, a 1.2 micrometer acquisition uses factor 3. Already
finer acquisitions retain their spacing; coarser steps must be integer multiples
of 0.4 micrometers.
Measured PSFs must be sampled at the inferred reconstruction spacing.

| Option | Description |
| --- | --- |
| `--batch` | Recursively process raw acquisitions beneath the parent directory, in sorted folder order. Other options apply to every acquisition. Zarr contents and processed stores are excluded. |
| `--deconvolve` | Apply RLGC deconvolution before deskewing. |
| `--flatfield-correction` | Divide the camera-corrected image by the flatfield before optional deconvolution. |
| `--estimate-detector-gain` | Use the recorded camera offset and scalar gain without a column map. Apply BaSiC flatfield correction, then divide by one residual profile per channel estimated from the same full-resolution frames. Use when fluorescence averages evenly across columns. |
| `--save-float32` | Preserve fractional intensities in float32 output. |
| `--skip-empty-below VALUE` | Zero channel tiles with insufficient signal above this intensity. |
| `--skip-empty-min-signal-fraction VALUE` | Required fraction above the cutoff; default 0.01. |
| `--resume` | Continue compatible completed tiles. If omitted, partial outputs offer Resume / Overwrite / Cancel (default: Cancel); completed outputs are overwritten. |
| `--output PATH` | Set the output directory. In batch mode, preserve each acquisition folder's path beneath this directory. |
| `--live PATH` | Process during acquisition using a supplied CYX illumination TIFF; pass the acquisition directory. |
| `--live-wait` | Wait for successful live completion and all raw tiles, then process offline. Combine with `--flatfield-correction` to estimate missing illumination. Mutually exclusive with `--live`; pass the acquisition directory. |
| `--time-range START STOP` | Select timepoints. |
| `--pos-range START STOP` | Select positions. |
| `--z-downsample-level VALUE` | Deskewed Z reduction factor; default 2. |
| `--crop-after-deskew` | Crop Y to the region supported across all Z planes. |
| `--no-max-projection` | Disable per-tile and stage-placed maximum-Z images. |
| `--no-create-fused-max-projection` | Disable the stage-placed maximum-Z mosaic. |
| `--write-fused-max-projection-tiff` | Also save that mosaic as OME-TIFF. |
| `--decon-crop-scan VALUE` | Set retained reconstruction scan planes per deconvolution chunk; default automatic. |
| `--decon-gpu-id VALUE` | Select the CUDA device; default 0. |
| `--decon-verbose VALUE` | Opt-in solver diagnostics: default 0 (off); 1 reports chunk geometry, iterations and termination reason. |
| `--decon-fallback-step-scan VALUE` | Set chunk reduction after GPU allocation failure. |
| `--decon-psf-paths PATH` | Supply channel-ordered PSFs; repeat for each channel. |
| `--eager-mode` | Retained for compatibility; has no effect on current KL stopping. |

```bash
uv run process "/path/to/acquisition" --deconvolve --flatfield-correction
```

Process every acquisition beneath a parent directory with the same options:

```bash
uv run process "/path/to/parent" --batch --deconvolve --flatfield-correction --resume
```

Add `--output "/path/to/processed"` to mirror the source folder tree there.
Runs are sequential and stop on the first processing error. Resume and partial
output prompts behave as in a single-acquisition run.

Start before acquisition finishes, without a precomputed illumination file:

```bash
uv run process "/path/to/acquisition-directory" --live-wait --flatfield-correction --deconvolve
```

See the [live acquisition guide](../../guides/live.md) for required controller
sidecars and completion behavior.

Append `--help` to list all options and defaults.

Nonempty deconvolution chunks terminate through KL divergence by default: both
prediction-to-half divergences must increase, and the preceding reconstruction
is restored. Fraction/change thresholds do not preempt KL. All-zero calibrated
chunks return zero without iterations. Each overlapping scan chunk reaches its
first local KL stop and retains its iteration state in system memory. Chunks
then continue to the latest first local KL stop across the volume, without
repeating completed iterations.

Sparse reconstruction uses zero boundaries with detector Y/X padding to prevent
edge wraparound. This padding remains enabled even if the array solver's native
`pad_yx` compatibility setting is disabled.

The photon-GC solver revision is recorded with the processing configuration.
Resume rejects incompatible solver configurations; start a fresh output or
intentionally overwrite instead.
