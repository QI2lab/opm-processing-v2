# Interactive ROI processing and export

`export-rois` opens an existing deskewed maximum-Z preview in napari. Draw
multiple XY rectangles and close napari to reconstruct the corresponding raw
regions. Each ROI retains full Z, every channel, and every timepoint.

## Prepare a preview

Create the preview first; the ROI command does not create one automatically:

```bash
uv run process "/path/to/acquisition" --no-deconvolve
```

For multiple positions, processing creates a stage-placed maximum-Z mosaic.
If you have already run `fuse`, its registered maximum-Z projection is used
instead. A single-position timelapse can use its per-position maximum-Z store;
napari retains the time slider.

Keep the raw acquisition, preview source collection, and processing journal accessible. The preview,
recorded camera calibration, scan geometry, and tile placements determine
which raw data correspond to each rectangle.

## Select and process

```bash
uv run export-rois "/path/to/processed" --registration-channel 1
```

You can also pass the raw acquisition store or the exact preview path:

```bash
uv run export-rois "/path/to/sample_max_z_fused.ome.zarr" --deconvolve --registration-channel 1
uv run export-rois "/path/to/sample_max_z_deskewed.ome.zarr" --registration-channel 1 --deconvolve --tiff
```

1. Inspect channels and, for timelapses, move the time slider.
2. In the `export ROIs` Shapes layer, draw any number of axis-aligned rectangles.
   Move, resize, or delete rectangles using napari's Shapes tools.
3. Close napari. Selections are saved before processing starts.

Selections refer to the full-resolution grid regardless of the displayed
pyramid level. Every rectangle applies to all timepoints; the displayed
channel and timepoint do not restrict the output. Closing without rectangles
creates no exports.

Rectangles that cross the preview edge are clipped to the image. Every rectangle
keeps its original number in `roi_exports/selections.json` and has a saved
`roi.json`. If a rectangle falls entirely outside the preview or in a gap between
tiles, the exporter reports its number and skips it on both the initial run and
resume. Later rectangles keep the same folder and TIFF numbers.

Raw data are camera-calibrated, optionally deconvolved with RLGC, and
orthogonally deskewed. Raw reads are restricted to the selected region plus
registration context and discarded PSF halos before deconvolution. Registration
context follows the search envelope and SSIM support. Larger raw crops use the
standard sequential, overlapping scan-chunk deconvolution. A `decon` bar tracks the
chunks. Set `--decon-verbose 1` to report chunk geometry, iterations and stopping
reasons; diagnostics are off by default.
Multi-position ROIs retain overlap for a fresh local
registration and fusion, including when the preview was already registered.
The final image is cropped to the requested physical XY bounds. Single-position
ROIs are assembled across time without measuring pairwise registration links.
`--flatfield-correction` enables the same illumination handling as `process`.
ROIs share the flatfield beside the preview's linked processing journal, falling
back to the raw acquisition directory when no journal is available. A missing
field is estimated from the full acquisition; ROI-local fields are ignored.

To fit a fresh field directly from the raw acquisition and rebuild the saved
ROIs in place, run

```bash
uv run export-rois "/path/to/processed" --registration-channel 1 --deconvolve --tiff --fit-flatfield-without-fixed-gain --overwrite
```

This runs BaSiC on the CUDA device selected by `--decon-gpu-id` (default 0)
using full camera frames from the first timepoint before any ROI processing.
For multi-ROI mirror sweeps it fits each mirror position and channel across
all acquisition ROIs. Other acquisitions use one fit per channel with up to
32 positions per depth and 10 planes per position.
It fits the combined response with the automatic camera gain disabled.
The resulting `<stem>_flatfield_no_fixed_gain.ome.tif` in the export directory
is cropped for each raw tile. This mode ignores existing flatfields and
leaves the acquisition's shared TIFF untouched.

When a full-acquisition BaSiC field already includes the camera response, use
`--flatfield-without-fixed-gain PATH` to apply that TIFF directly. It must have
the current estimator tag without a gain hash and positive, finite fields
in the [acquisition's flatfield layout](processing.md#choose-corrections-and-output).
The exporter crops each field to the ROI and disables the automatic
stage-camera gain for this run. It
rejects an explicitly recorded detector gain and leaves the shared TIFF and
raw metadata unchanged. Both options enable correction automatically.
Deconvolution is disabled unless `--deconvolve` is supplied.
`--registration-channel` is required and uses zero-based indices; choose 0 for
single-channel data. Saved full-volume transforms, displaced for the raw and
deskew crops, initialize the local registration.

If local refinement fails, overlapping tiles keep their relative placement
from the registered preview. The optimizer uses the saved spacing for failed
links and local measurements for successful ones. Where the full registration
connects two groups through tiles outside the ROI, it can also supply their
relative placement. The ROI journal records these as `inherited_pairs`
separately from local measurements. Stage-only previews and disconnected
parts of the full registration supply no such links.

Contributing tiles are combined by acquisition depth inside the ROI, using
recorded stage positions to identify layers. For each channel and timepoint,
each combined cropped depth layer is histogram-matched to the first acquired
layer of that ROI, after flatfield correction, optional deconvolution, and
deskewing. Geometric padding is excluded; valid zero-intensity pixels are
retained. cuCIM is preferred, with scikit-image used when GPU memory is
insufficient. An unexpectedly missing first acquired layer raises an error.
Matching provenance is saved in `<stem>_depth_histograms.json`. Processed
source stacks remain unchanged.

If a bright object occurs only in the reference layer, histogram matching can
amplify background in the other layers and create bright bands at their edges.
Use `--no-normalize-depth-intensity` to blend the processed intensities directly.
This leaves flatfield correction, registration and geometric feathering unchanged.

## Outputs and resume

The default destination is `roi_exports` beside the preview. Use `--output`
to choose another directory. Each `roi_001`, `roi_002`, ... subdirectory contains
its saved ROI, processing checkpoints, processed tiles, final
`<stem>_fused.ome.zarr`, and maximum-Z projection. The final OME-Zarr uses NGFF
v0.5 and retains global spatial coordinates and recorded temporal calibration.
The default Z binning factor is one; `--z-downsample-level` changes it explicitly.

`--tiff` additionally writes `<stem>_roi_001.ome.tiff` in each ROI directory.
These are lossless zlib-compressed OME-BigTIFF files with global origins,
per-plane positions, channel metadata, and processing provenance. OME-Zarr
outputs are retained.

`--figures` also saves `roi_overview.jpg` beside the ROI folders. It retains
the displayed timepoint and napari's visible channel order,
colors, contrast, gamma and blending. Rendering uses the native maximum-Z
projection. The tissue and ROI annotations are then isotropically reduced with
Lanczos resampling when its longest side exceeds 65,500 pixels, JPEGli's encoder
limit. ROI outlines scale with the tissue.
The JPEG uses JPEGli quality 100 without chroma subsampling. Displayed
90-degree rotations and flips are preserved. White dashed
ROI outlines have no numbers (20 µm stroke, 20 µm dashes, 10 µm gaps). A horizontal
2 mm scale bar with an 80 µm white stroke and black backing is drawn after rotation,
using the displayed horizontal pixel spacing. Arbitrary-angle rotations and
shears are rejected. The sidecar JSON records the output pixel spacing, native
dimensions, reduction factor and original source-pixel ROI coordinates.
Native blocks are rendered with napari and assembled in RAM, or temporary disk
space beside the output when RAM is insufficient (four bytes per native pixel).
JPEGli currently requires the Windows imagecodecs build.

Add `--ao-grid` to draw the approved Grid-AO layout on the full overview alongside
the ROI boxes. This option implies `--figures`. White dashed lines follow the
registered acquisition-selection polygon and split it into nine equal-area
cells; filled white stars mark their intended area centroids. This uses the same
geometry functions as the SJS plotting script. The outline comes from the saved
acquisition polygon, rather than intensity segmentation or a tile bounding box.
The full-Z overview uses the first AO depth and the latest saved plan at or before
the displayed timepoint. Rotation, flips, JPEG downscaling and the 2 mm scale bar
remain calibrated. The sidecar records the polygon, cells and marker provenance.
On resume, an existing overview can receive the grid without rerendering tissue;
a saved PNG is used as the background when available. `--ao-root` also applies
to this overlay. Missing polygon/AO metadata is reported instead of inventing a grid.

AO figures are exported automatically, including when calling `process_roi`
directly; `--figures` is needed only for the tissue overview. Each ROI folder
receives, for every applicable acquisition time and AO depth:

- `ao_pupil_t###_z###.png`: total correction relative to the saved startup mirror reference.
- `ao_pupil_grid_contribution_t###_z###.png`: accumulated Grid-AO changes relative
  to that grid position's starting state at the first saved AO time and depth.
- `ao_pupil_comparison_t###_z###.png`: the two pupils side by side.
- `ao_colorbar_t###_z###.png`: the shared phase colorbar for both views.

The original starting reference is retained at every depth, including when its
tiles do not intersect the ROI. Both pupils use the same linear phase limits of
±2π. Their coefficient vectors and reference paths are recorded in `ao_corrections.json`.

The selected correction covers the largest area within the requested ROI;
overlapping tiles assigned to the same correction count only once. Recorded tile
assignments in `ao_grid_geometry.json` take precedence and are checked against
the raw stage coordinates. ROI exports and AO tissue overlays share the same
assignment reader and match source coordinates after rounding micrometers to
three decimal places. Older acquisitions without that file use their saved
stage plans; this historical assignment is identified as inferred in
`ao_corrections.json`. Invalid recorded assignments are rejected without falling
back to inference. The pupil uses the full final coefficient state, including
the inherited starting correction, with the validated WaveKit basis and SJS
publication colors and linear phase limits of ±2π. Phase is evaluated at the
recorded AO illumination wavelength. Use `--ao-wavelength-nm` when older metadata
does not identify that wavelength, and `--ao-root` when AO results are elsewhere.
Missing AO results are reported without preventing ROI processing; inconsistent
plans or ambiguous wavelengths require correction before processing continues.

On resume, existing overview images retain the original napari appearance. If
an older selection has no overview, `--figures` reopens its fixed rectangles so
you can choose channels and contrast without redrawing. A new output directory
reuses the existing overview when available. The overview JSON records its
display settings and scale-bar length.
An existing PNG-only overview is resized and converted to JPEG without
rerendering the tissue or reopening napari.

By default, rerunning the command reuses saved selections and compatible
checkpoints without reopening napari. Registration checkpoints belong to the
ROI run. Each ROI has its own final registration.

Use `--overwrite` to keep the saved rectangles and rebuild their outputs from
scratch. It requires `selections.json` in the destination and takes precedence
over the resume setting. Use `--no-resume` alone to draw new rectangles and
restart processing. Resume rejects incompatible settings.

To retain existing outputs while using a different crop layout, choose a new
`--output` directory. With resume enabled, selections from the default
`roi_exports` directory are reused without copying or overwriting its image data.

See the [command reference](../reference/cli/export-rois.md) for options.
