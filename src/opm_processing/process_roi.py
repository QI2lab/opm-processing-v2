"""Deconvolve and fuse a physical ROI selected on a napari max projection."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from opm_processing.dataio.acquisition import (
    AcquisitionMetadata,
    acquisition_stem,
    inspect_acquisition,
)
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.dataio.roi import PhysicalRoi
from opm_processing.imageprocessing.coordinates import STAGE_COORDINATE_VERSION
from opm_processing.imageprocessing.maxtilefusion import (
    regenerate_fused_max_projection,
)
from opm_processing.imageprocessing.opmtools import deskew_shape_estimator
from opm_processing.imageprocessing.tilefusion import (
    DEFAULT_REGISTRATION_DOWNSAMPLE,
    DEFAULT_REGISTRATION_SSIM_WINDOW,
    TileFusion,
    _infer_registration_limits,
)
from opm_processing.process import process_skewed


def roi_with_registration_context(
    roi: PhysicalRoi,
    acquisition: AcquisitionMetadata,
    z_downsample_level: int,
) -> tuple[PhysicalRoi, tuple[int, int, int] | None]:
    """Plan local ROI registration limits before adding their read context.

    Parameters
    ----------
    roi : PhysicalRoi
        Original selection with saved full-acquisition tile placements.
    acquisition : AcquisitionMetadata
        Raw pixel calibration and camera height.
    z_downsample_level : int
        Deskewed Z reduction used by the subsequent ROI fusion.

    Returns
    -------
    tuple
        Expanded processing rectangle and maximum ZYX corrections in output
        pixels. Infer local limits once from the selected region's common
        support and recorded overlap. Added context supplies search and SSIM
        samples; it does not increase the selected region's search allowance.
        Full-acquisition fusion retains its acquisition-wide search policy.
        A single tile has no pairwise registration limits.
    """
    pixel = float(acquisition.pixel_size_um)
    spacing = np.array((pixel * z_downsample_level, pixel, pixel))
    deskew_shape, *_ = deskew_shape_estimator(
        acquisition.shape[-3:],
        theta=acquisition.angle_deg,
        distance=acquisition.scan_axis_step_um,
        pixel_size=pixel,
        downsample_factor=z_downsample_level,
        crop_after_deskew=False,
    )
    z_count = int(deskew_shape[0])
    support = (
        (DEFAULT_REGISTRATION_SSIM_WINDOW // 2 + 1)
        * np.asarray(DEFAULT_REGISTRATION_DOWNSAMPLE[1:])
        * pixel
    )
    bounds = np.asarray(roi.bounds_yx_um, dtype=float)
    footprints = roi.tile_footprints
    times = sorted({tile["time_index"] for tile in footprints})
    envelope = np.zeros(3, dtype=np.int64)
    has_pairs = False
    for time in times:
        group = [tile for tile in footprints if tile["time_index"] == time]
        if len(group) < 2 or all(
            np.array_equal(tile["origin_zyx_um"], group[0]["origin_zyx_um"])
            for tile in group
        ):
            continue
        origins, shapes = [], []
        for tile in group:
            y0, y1, x0, x1 = tile["bounds_yx_um"]
            y0, y1 = max(y0, bounds[0]), min(y1, bounds[1])
            x0, x1 = max(x0, bounds[2]), min(x1, bounds[3])
            if y1 <= y0 or x1 <= x0:
                continue
            origins.append((tile["origin_zyx_um"][0], y0, x0))
            shapes.append(
                (
                    z_count,
                    math.ceil((y1 - y0) / pixel),
                    math.ceil((x1 - x0) / pixel),
                )
            )
        limits = _infer_registration_limits(
            origins,
            shapes,
            spacing,
            DEFAULT_REGISTRATION_DOWNSAMPLE,
            acquisition.angle_deg,
            overlap_zyx_um=acquisition.registration_overlap_zyx_um,
        )
        for limit in limits.values():
            has_pairs = True
            envelope = np.maximum(envelope, limit)
    if not has_pairs:
        return roi, None
    margins = np.ceil((envelope[1:] * pixel + support) / pixel - 1e-9) * pixel
    print(f"ROI registration context: Y={margins[0]:.3f} um, X={margins[1]:.3f} um")
    return (
        replace(
            roi,
            bounds_yx_um=tuple(
                bounds + np.array((-margins[0], margins[0], -margins[1], margins[1]))
            ),
        ),
        tuple(int(value) for value in envelope),
    )


def process_roi(
    root_path: Path,
    roi_json: Path,
    *,
    registration_channel: int,
    deconvolve: bool = False,
    flatfield_correction: bool = False,
    illumination_path: Path | None = None,
    save_float32: bool = False,
    z_downsample_level: int = 2,
    crop_after_deskew: bool = False,
    decon_crop_scan: int | None = None,
    decon_gpu_id: int = 0,
    decon_verbose: int = 0,
    decon_psf_paths: list[Path] | None = None,
    resume: bool = True,
    output: Path | None = None,
    acquisition: AcquisitionMetadata | None = None,
    prepared_psfs: tuple[list[np.ndarray], dict | None] | None = None,
    content_aware: bool = False,
    normalize_depth_intensity: bool = True,
    export_ao: bool = True,
) -> Path:
    """Process a napari-selected world-space ROI and fuse its cropped tiles.

    Parameters
    ----------
    root_path : pathlib.Path
        Raw acquisition path or directory containing its processing state.
    roi_json : pathlib.Path
        Saved physical ROI selection.
    deconvolve : bool
        Deconvolve the selected raw regions before deskewing.
    flatfield_correction : bool
        Estimate or reuse illumination fields for camera-calibrated images.
    illumination_path : pathlib.Path or None
        Explicit full-camera illumination TIFF for the selected detector calibration.
    save_float32 : bool
        Save float32 intensities; False clips final output to uint16.
    z_downsample_level : int
        Integer reduction factor along deskewed Z.
    crop_after_deskew : bool
        General deskew crop option, which must be False for physical ROI crops.
    decon_crop_scan : int or None
        Retained scan planes per deconvolution chunk; None selects automatically.
    decon_gpu_id : int
        Zero-based CUDA device used for deconvolution.
    decon_verbose : int
        Deconvolution diagnostics: zero (default) disables them; one enables them.
    decon_psf_paths : list[pathlib.Path] or None
        Channel-ordered PSF files; None generates theoretical PSFs.
    registration_channel : int
        Channel used to align cropped tiles during fusion.
    resume : bool
        Continue completed tile and channel checkpoints; False overwrites output.
    output : pathlib.Path or None
        Output directory; None uses <acquisition>_roi beside the input.
    acquisition : AcquisitionMetadata or None
        Already inspected acquisition shared by a batch of ROI exports.
    prepared_psfs : tuple or None
        Channel kernels and optical settings returned by load_deconvolution_psfs.
    content_aware : bool
        Use GPU DCT-entropy weighting when fusing cropped overlaps.
    normalize_depth_intensity : bool
        Match each channel's cropped depth histograms during fusion.
    export_ao : bool
        Export total and accumulated Grid-AO pupils automatically. Batch exports
        prepare these together beforehand and disable this repeated work.


    Returns
    -------
    pathlib.Path
        Final TCZYX OME-Zarr image; cropped tiles and checkpoints are retained.
    """
    requested_path = Path(root_path).expanduser().resolve()
    if acquisition is not None:
        context_dir = acquisition.path.parent
    else:
        state_paths = tuple(requested_path.glob("*.processing.json"))
        if state_paths:
            if len(state_paths) != 1:
                raise ValueError(
                    "Pass the raw acquisition path and ROI JSON explicitly when "
                    "the input directory contains multiple processing-state files."
                )
            state = ProcessingState.read(state_paths[0])
            acquisition = inspect_acquisition(state.source_path())
            context_dir = requested_path
        else:
            acquisition = inspect_acquisition(requested_path)
            context_dir = acquisition.path.parent
    if acquisition.is_2d:
        raise ValueError(
            "ROI processing currently targets skewed 3D acquisitions; use process "
            "for native 2D data"
        )
    if not 0 <= registration_channel < len(acquisition.channels):
        raise ValueError("Registration channel is outside the acquired channel range")
    if crop_after_deskew:
        raise ValueError(
            "ROI processing already writes exact physical ROI crops; "
            "--crop-after-deskew is not applicable"
        )
    stem = acquisition_stem(acquisition.path)
    resolved_roi_json = (
        context_dir / f"{stem}_roi.json"
        if roi_json is None
        else Path(roi_json).expanduser().resolve()
    )
    roi = PhysicalRoi.read(resolved_roi_json)
    if (
        "stage" in acquisition.mode.lower()
        and roi.coordinate_version != STAGE_COORDINATE_VERSION
    ):
        raise ValueError(
            "Stage ROI uses earlier image coordinates. Regenerate the preview and export the ROI again."
        )
    output_dir = (
        Path(output).expanduser().resolve()
        if output is not None
        else context_dir / f"{stem}_roi"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if export_ao:
        from opm_processing.export_roi_ao import export_roi_ao

        export_roi_ao(acquisition, roi, output_dir)

    processing_roi, registration_limits = roi_with_registration_context(
        roi, acquisition, z_downsample_level
    )
    state_path = processing_state_path(output_dir, stem)
    if resume and deconvolve and state_path.is_file():
        old_state = ProcessingState.read(state_path)
        old_output = output_dir / f"{stem}_decon_deskewed.ome.zarr"
        old_run = old_state.document["outputs"].get(old_output.name)
        if (
            old_run is not None
            and not old_state.completed_channels(old_output)
            and not old_state.completed_tiles(old_output)
        ):
            print("Rebuilding uncheckpointed ROI output; reusing saved selection.")
            resume = False
    process_skewed(
        root_path=acquisition.path,
        acquisition=acquisition,
        output_dir=output_dir,
        deconvolve=deconvolve,
        save_float32=save_float32,
        max_projection=False,
        flatfield_correction=flatfield_correction or illumination_path is not None,
        illumination_path=illumination_path,
        create_fused_max_projection=False,
        z_downsample_level=z_downsample_level,
        crop_after_deskew=crop_after_deskew,
        decon_crop_scan=decon_crop_scan,
        decon_gpu_id=decon_gpu_id,
        decon_verbose=decon_verbose,
        decon_psf_paths=decon_psf_paths,
        prepared_psfs=prepared_psfs,
        roi_selection=processing_roi,
        resume=resume,
    )

    label = "decon_deskewed" if deconvolve else "deskewed"
    processed_path = output_dir / f"{stem}_{label}.ome.zarr"
    state = ProcessingState.read(processing_state_path(output_dir, stem))
    tile_records = state.roi_series(processed_path)
    selected_positions = tuple(
        dict.fromkeys(int(record["position_index"]) for record in tile_records)
    )
    # The shared fusion writer also assembles independently stored ROI timepoints
    # into TCZYX for one position; there are no pair measurements in that case.
    fusion_roi = replace(roi, position_indices=selected_positions)
    fusion = TileFusion(
        root_path=processed_path,
        channel_to_use=registration_channel,
        registration_context_limit_zyx=registration_limits,
        roi_selection=fusion_roi,
        multiscale_factors=(),
        resolution_multiples=((1, 1, 1),),
        content_aware=content_aware,
        normalize_depth_intensity=normalize_depth_intensity,
    )
    fusion.run()
    fused_path = output_dir / f"{stem}_fused.ome.zarr"
    max_z_path = output_dir / f"{stem}_max_z_fused.ome.zarr"
    regenerate_fused_max_projection(fused_path, max_z_path)
    print(f"ROI processing and fusion complete: {output_dir}")
    return fused_path
