"""Estimate illumination fields for OPM image correction."""

from __future__ import annotations

import gc
import io
from contextlib import redirect_stdout
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from opm_processing.cuda import preload_cuda_libraries
from opm_processing.imageprocessing.camera import (
    camera_correct,
    estimate_detector_gain_x,
    illumination_correct,
)
from opm_processing.imageprocessing.coordinates import stage_z_level_indices

if TYPE_CHECKING:
    from collections.abc import Iterator

    import tensorstore as ts


def _flatfield_sample_indices(
    positions: tuple[int, ...],
    n_scan_planes: int,
    *,
    max_tiles_per_level: int = 32,
    planes_per_position: int = 10,
) -> list[tuple[int, list[int]]]:
    """Choose distributed tiles and reproducible scan samples within one depth.

    Parameters
    ----------
    positions : tuple of int
        Eligible acquisition position indices for this channel and depth.
    n_scan_planes : int
        Acquired scan planes per tile.
    max_tiles_per_level : int
        Maximum spatially distributed tiles sampled per depth.
    planes_per_position : int
        Maximum distinct scan planes sampled from each selected tile.

    Returns
    -------
    list of tuple[int, list[int]]
        Acquisition positions paired with sorted, unique scan-plane indices.
    """
    if min(n_scan_planes, max_tiles_per_level, planes_per_position) < 1:
        raise ValueError("Illumination sampling counts must be positive")
    if len(positions) > max_tiles_per_level:
        relative = np.linspace(
            0, len(positions) - 1, max_tiles_per_level, dtype=np.int64
        )
        positions = tuple(positions[int(index)] for index in relative)
    rng = np.random.default_rng(0)
    return [
        (
            int(position),
            sorted(
                int(index)
                for index in rng.choice(
                    n_scan_planes,
                    size=min(n_scan_planes, planes_per_position),
                    replace=False,
                )
            ),
        )
        for position in positions
    ]


def _resize_image_stack(
    images: np.ndarray,
    output_shape: tuple[int, int],
) -> np.ndarray:
    """Resize an image stack using BaSiCPy's interpolation convention.

    Parameters
    ----------
    images : np.ndarray
        Calibrated float32 image or stack with camera-X as its last axis.
    output_shape : tuple[int, int]
        Requested detector YX working dimensions for the fit.

    Returns
    -------
    np.ndarray
        Float32 image stack resized with the BaSiCPy interpolation convention.
    """
    import torch
    import torch.nn.functional as F

    resized = F.interpolate(
        torch.from_numpy(images[:, np.newaxis, :, :]),
        size=output_shape,
        mode="bilinear",
        align_corners=True,
        antialias=True,
    )
    return resized[:, 0].cpu().numpy()


def estimate_illuminations(
    datastore: ts.TensorStore | np.ndarray,
    camera_offset: float,
    camera_conversion: float,
    stage_positions_zxy: np.ndarray | None = None,
    *,
    detector_gain_x: np.ndarray | None = None,
    signal_mask: np.ndarray | None = None,
    per_mirror_position: bool = False,
) -> np.ndarray:
    """Fit per-channel illumination, optionally at each raw mirror position.

    Parameters
    ----------
    datastore : tensorstore.TensorStore or numpy.ndarray
        Nonempty TPCZYX acquisition, in raw camera ADU. Only time zero is fitted.
    camera_offset : float
        Recorded camera baseline in ADU, subtracted before calibration.
    camera_conversion : float
        Recorded calibrated intensity per ADU; must be finite and positive.
    stage_positions_zxy : numpy.ndarray or None
        Acquisition-ordered stage Z, X and Y coordinates in micrometers.
        Repeated XY visits define depth groups. None uses one group.
    detector_gain_x : numpy.ndarray or None
        Recorded detector-X response divided out before illumination fitting.
    signal_mask : numpy.ndarray or None
        For shared fields, 1 selects a tile and 0 or -1 excludes it.
        Per-mirror fields use all acquisition ROIs.
    per_mirror_position : bool
        Fit each scan plane using that plane from every acquisition ROI.

    Returns
    -------
    numpy.ndarray
        Mirror fields in raw ZCYX order. Shared fields have shape 1CYX with
        stage positions or CYX without them.

    Raises
    ------
    ValueError
        Calibration or dimensions are invalid, fewer than two nonempty images
        constrain a selected fit, or the fitted response is unusable.
    """
    fields = iter_illumination_fields(
        datastore,
        camera_offset,
        camera_conversion,
        stage_positions_zxy,
        detector_gain_x=detector_gain_x,
        signal_mask=signal_mask,
        per_mirror_position=per_mirror_position,
    )
    stack = np.stack(tuple(fields))
    if per_mirror_position or stage_positions_zxy is not None:
        return stack.reshape(-1, datastore.shape[2], *datastore.shape[-2:])
    return stack


def _illumination_samples(
    shape: tuple[int, ...],
    stage_positions_zxy: np.ndarray | None,
    signal_mask: np.ndarray | None,
    per_mirror_position: bool,
) -> Iterator[tuple[int, int, list[tuple[int, list[int]]]]]:
    """Select the same time-zero positions and scan planes for both calibrations."""
    n_positions, n_channels, n_scans = shape[1:4]
    if stage_positions_zxy is None:
        depth_indices = np.zeros(n_positions, dtype=int)
    else:
        positions = np.asarray(stage_positions_zxy, dtype=float)
        if positions.shape != (n_positions, 3) or not np.isfinite(positions).all():
            raise ValueError(
                "Stage positions must contain one finite ZXY coordinate per tile"
            )
        depth_indices = stage_z_level_indices(positions)
    position_groups = tuple(
        tuple(int(value) for value in np.flatnonzero(depth_indices == level))
        for level in range(int(depth_indices.max()) + 1)
    )
    if signal_mask is not None:
        signal_mask = np.asarray(signal_mask)
        if (
            signal_mask.shape != tuple(shape[:3])
            or not np.isin(signal_mask, (-1, 0, 1)).all()
        ):
            raise ValueError(
                "Illumination signal mask must have TPC shape and contain -1, 0 or 1"
            )
        signal_mask = signal_mask > 0

    for scan, channel in np.ndindex(n_scans if per_mirror_position else 1, n_channels):
        if per_mirror_position:
            samples = [(p, [scan]) for p in range(n_positions)]
        else:
            samples = []
            for positions in position_groups:
                eligible = tuple(
                    p
                    for p in positions
                    if signal_mask is None or signal_mask[0, p, channel]
                )
                samples.extend(_flatfield_sample_indices(eligible, n_scans))
        yield scan, channel, samples


def _raw_frames(
    datastore: ts.TensorStore | np.ndarray,
    position: int,
    channel: int,
    scans: list[int],
) -> np.ndarray:
    """Read selected frames at the original detector resolution."""
    selection = datastore[0, position, channel, scans, :, :]
    return (
        selection.read().result()
        if hasattr(selection, "read")
        else np.asarray(selection)
    )


def estimate_residual_detector_gain(
    datastore: ts.TensorStore | np.ndarray,
    flatfields: np.ndarray,
    camera_offset: float,
    camera_conversion: float,
    stage_positions_zxy: np.ndarray | None = None,
    *,
    signal_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate one residual X profile per channel from the full-resolution fit inputs.

    Divide each calibrated frame by its matching ZCYX field before averaging.
    Keep only a running detector image per channel. Excluded channels retain
    unity gain, consistent with the illumination fit.
    """
    samples = _illumination_samples(
        datastore.shape, stage_positions_zxy, signal_mask, flatfields.shape[0] > 1
    )
    totals = np.zeros(flatfields.shape[1:], dtype=np.float64)
    counts = np.zeros(len(totals), dtype=int)
    for scan, channel, selections in samples:
        for position, scans in selections:
            raw = _raw_frames(datastore, position, channel, scans)
            calibrated = camera_correct(raw, camera_offset, camera_conversion)
            corrected = illumination_correct(calibrated, flatfields[scan, channel])
            totals[channel] += corrected.sum(axis=0, dtype=np.float64)
            counts[channel] += len(scans)

    gains = np.ones((len(totals), flatfields.shape[-1]), dtype=np.float32)
    for channel, count in enumerate(counts):
        if count:
            mean_frame = totals[channel] / count
            gains[channel] = estimate_detector_gain_x(mean_frame[None], camera_offset=0)
    return gains


def apply_flatfield(
    calibrated: np.ndarray,
    field: np.ndarray,
    residual_gain_x: np.ndarray | None = None,
) -> np.ndarray:
    """Divide camera-corrected data by its illumination field, then its residual X gain."""
    corrected = illumination_correct(calibrated, field)
    if residual_gain_x is not None:
        corrected /= residual_gain_x
    return corrected


def iter_illumination_fields(
    datastore: ts.TensorStore | np.ndarray,
    camera_offset: float,
    camera_conversion: float,
    stage_positions_zxy: np.ndarray | None = None,
    *,
    detector_gain_x: np.ndarray | None = None,
    signal_mask: np.ndarray | None = None,
    per_mirror_position: bool = False,
) -> Iterator[np.ndarray]:
    """Yield one validated camera field at a time in TIFF scan/channel order."""
    preload_cuda_libraries()
    import torch
    from basicpy import BaSiC

    if len(datastore.shape) != 6 or min(datastore.shape) < 1:
        raise ValueError(
            "Illumination estimation requires a nonempty TPCZYX acquisition"
        )
    if (
        not np.isfinite(camera_offset)
        or not np.isfinite(camera_conversion)
        or camera_conversion <= 0
    ):
        raise ValueError(
            "Camera offset must be finite and conversion finite and positive"
        )
    camera_shape = (datastore.shape[-2], datastore.shape[-1])
    working_shape = tuple(max(1, int(size) // 2) for size in camera_shape)
    n_channels = int(datastore.shape[2])
    n_fields = int(datastore.shape[-3]) if per_mirror_position else 1
    samples = _illumination_samples(
        datastore.shape, stage_positions_zxy, signal_mask, per_mirror_position
    )
    with tqdm(
        total=n_fields * n_channels,
        desc="BaSiC autotune + fit",
        unit="field",
        leave=False,
    ) as progress:
        for scan_idx, chan_idx, sample_indices in samples:
            progress.set_postfix(scan=scan_idx, channel=chan_idx)
            if not sample_indices:
                # All tiles for this channel were excluded by the signal mask.
                yield np.ones(camera_shape, dtype=np.float32)
                progress.update()
                continue
            # A lone tile must retain its scan frames as independent observations.
            single_tile = len(sample_indices) == 1
            n_fit_images = (
                len(sample_indices[0][1]) if single_tile else len(sample_indices)
            )
            fit_images = np.empty((n_fit_images, *working_shape), dtype=np.float32)
            for image_index, (pos_idx, scan_indices) in enumerate(sample_indices):
                raw = _raw_frames(datastore, pos_idx, chan_idx, scan_indices)
                temp_images = camera_correct(
                    raw,
                    camera_offset,
                    camera_conversion,
                    detector_gain_x=detector_gain_x,
                )
                if not np.isfinite(temp_images).all():
                    raise ValueError(
                        "Illumination samples must contain finite calibrated intensities"
                    )
                resized = _resize_image_stack(temp_images, working_shape)
                if per_mirror_position:
                    fit_images[image_index] = resized[0]
                elif single_tile:
                    fit_images[:] = resized
                else:
                    fit_images[image_index] = np.median(resized, axis=0)

            nonempty = np.any(fit_images > 0, axis=(1, 2))
            if np.count_nonzero(nonempty) < 2:
                raise ValueError(
                    "Flatfield estimation requires at least two nonempty sampled images "
                    f"for scan {scan_idx}, channel {chan_idx}"
                )
            if not per_mirror_position:
                fit_images = fit_images[nonempty]
            basic = BaSiC(
                get_darkfield=False,
                working_size=list(working_shape),
            )
            with redirect_stdout(io.StringIO()):
                basic.autotune(fit_images)
                basic.fit(fit_images)
            fitted = np.asarray(basic.flatfield, dtype=np.float32)
            if fitted.shape != working_shape or not np.all(
                np.isfinite(fitted) & (fitted > 0)
            ):
                raise ValueError("BaSiC returned an invalid illumination field")
            field = _resize_image_stack(fitted[np.newaxis, :, :], camera_shape)[0]
            if not np.all(np.isfinite(field) & (field > 0)):
                raise ValueError(
                    "Illumination could not be estimated over the complete detector"
                )
            del basic, fitted, fit_images
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            yield field
            progress.update()
