"""
2D/3D tile fusion for qi2lab OPM data.

This module implements CuPy/cuCIM registration and Numba-accelerated
feather-weighted fusion of TPCZYX stacks, optionally with GPU DCT content weights.

Pipeline summary
----------------
1) For each timepoint independently, register overlapping tile pairs using
   phase cross-correlation + SSIM scoring.
2) For each timepoint independently, solve a robust global least-squares system
   (two-round iterative outlier rejection) with one anchor per connected component.
3) Build a *global* fused coordinate space spanning all timepoints.
4) Fuse each timepoint into the shared global space using weighted accumulation.
5) Build and stream NGFF multiscales through yaozarrs.

Notes
-----
- The output store layout is (t, c, z, y, x).
- Registration requires CuPy/cuCIM; feather fusion uses Numba, content weights use CuPy.
"""

from __future__ import annotations

import gc
import itertools
import json
import math
import warnings
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil
import tensorstore as ts
from numba import njit
from scipy.cluster.hierarchy import DisjointSet
from skimage.exposure import match_histograms as cpu_match_histograms
from skimage.measure import block_reduce as cpu_block_reduce
from tqdm import tqdm
from yaozarrs.write.v05 import prepare_image

from opm_processing.cuda import preload_cuda_libraries
from opm_processing.dataio.acquisition import (
    acquisition_stem,
    inspect_acquisition,
    resolve_acquisition_path,
)
from opm_processing.dataio.ngff import (
    round_spatial_values,
    tczyx_image_metadata,
)
from opm_processing.dataio.position_collection import open_position_collection
from opm_processing.dataio.processing_state import (
    ProcessingState,
    image_processing_state_path,
    processing_state_image_attributes,
    processing_state_path,
    resolve_store_path,
)
from opm_processing.imageprocessing.coordinates import (
    STAGE_COORDINATE_VERSION,
    deskewed_stage_scan_offsets,
    stage_positions_to_image_coordinates,
    stage_z_level_indices,
)
from opm_processing.imageprocessing.opmtools import (
    deskew_coverage,
    deskew_shape_estimator,
)

DEFAULT_REGISTRATION_DOWNSAMPLE = (3, 5, 5)
DEFAULT_REGISTRATION_SSIM_WINDOW = 15

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from opm_processing.dataio.roi import PhysicalRoi

# -----------------------------------------------------------------------------
# Optional imports keep CPU geometry and fusion usable without the CUDA stack.
# -----------------------------------------------------------------------------
USING_GPU = False
GPU_IMPORT_ERROR: Exception | None = None

cp: Any | None = None
ssim_cuda: Any | None = None

match_histograms: Any
block_reduce: Any
phase_cross_correlation: Any
sobel_filter: Any
shift_filter: Any
minimum_filter: Any

xp: Any | None = None


preload_cuda_libraries()

try:
    import cupy as _cp  # type: ignore
    from cucim.skimage.exposure import match_histograms as _mh  # type: ignore
    from cucim.skimage.measure import block_reduce as _br  # type: ignore
    from cucim.skimage.metrics import structural_similarity as _ssim_gpu  # type: ignore
    from cucim.skimage.registration import (
        phase_cross_correlation as _pcc,  # type: ignore
    )
    from cupyx.scipy.ndimage import minimum_filter as _minimum_filter  # type: ignore
    from cupyx.scipy.ndimage import shift as _shift  # type: ignore
    from cupyx.scipy.ndimage import sobel as _sobel  # type: ignore

    cp = _cp
    xp = _cp
    match_histograms = _mh
    block_reduce = _br
    phase_cross_correlation = _pcc
    sobel_filter = _sobel
    shift_filter = _shift
    minimum_filter = _minimum_filter
    ssim_cuda = _ssim_gpu
    USING_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception as error:
    GPU_IMPORT_ERROR = error


def _default_fusion_workers() -> int:
    """Use up to eight physical cores to preserve deep, aligned I/O blocks.

    Returns
    -------
    int
        Concurrent fusion worker count bounded by available resources.
    """
    physical = psutil.cpu_count(logical=False)
    if physical is not None:
        return max(1, min(8, int(physical)))
    logical = psutil.cpu_count(logical=True)
    return max(1, min(8, int(logical or 2) // 2))


def fusion_backend_status(
    max_workers: int | None = None,
    content_aware: bool = False,
) -> dict[str, str | bool | int | None]:
    """Return observable registration and fusion backend information.

    Parameters
    ----------
    max_workers : int | None
        Concurrent fusion workers, or None for the available-memory default.
    content_aware : bool
        Select GPU DCT-entropy fusion with one GPU render worker.

    Returns
    -------
    dict
        Active registration and fusion backends, worker count, and any CUDA import error.
    """
    workers = _default_fusion_workers() if max_workers is None else int(max_workers)
    return {
        "gpu_registration": USING_GPU,
        "registration_backend": "cupy/cucim",
        "fusion_backend": "cupy/dct-entropy"
        if content_aware
        else "threaded-blocks/numba-cpu",
        "fusion_workers": 1 if content_aware else workers,
        "gpu_error": None if GPU_IMPORT_ERROR is None else repr(GPU_IMPORT_ERROR),
    }


def require_gpu_backend() -> None:
    """Raise with the captured initialization error when CUDA is unavailable."""
    if USING_GPU:
        return
    detail = "unknown initialization error"
    if GPU_IMPORT_ERROR is not None:
        detail = f"{type(GPU_IMPORT_ERROR).__name__}: {GPU_IMPORT_ERROR}"
    raise RuntimeError(
        "GPU registration was requested, but the CuPy/cuCIM backend could not "
        f"initialize ({detail}). Install/run the project's gpu extra; on Windows, "
        "also install the local pure-Python cuCIM package described in README.md."
    )


_PROCESSED_SUFFIXES = (
    "_decon_deskewed.ome.zarr",
    "_deskewed.ome.zarr",
    "_decon_projection.ome.zarr",
    "_projection.ome.zarr",
    "_decon_2d.ome.zarr",
    "_2d.ome.zarr",
)


def _processed_store_identity(path: Path) -> tuple[str, str] | None:
    """Return the acquisition stem and processed suffix for a full tile store.

    Parameters
    ----------
    path : Path
        Candidate processed tile collection directory.

    Returns
    -------
    tuple[str, str] | None
        Acquisition name and supported processed suffix, or None for other stores.
    """
    for suffix in sorted(_PROCESSED_SUFFIXES, key=len, reverse=True):
        if path.name.endswith(suffix):
            stem = path.name[: -len(suffix)]
            if stem.endswith("_max_z"):
                return None
            return stem, suffix
    return None


def resolve_fusion_input(
    path: str | Path,
) -> tuple[Path, Path, str, Path | None]:
    """Locate fusion-ready processed data from a source or output directory.

    Returns the output directory, processed collection, acquisition stem, and
    source acquisition path when the latter can be resolved locally. Prefer
    deskewed volumes over planar outputs and deconvolved data within each kind.
    An explicit processed-store path selects that store directly.

    Parameters
    ----------
    path : str | Path
        Acquisition, processed tile store, or directory containing processed outputs.

    Returns
    -------
    tuple[Path, Path, str, Path | None]
        Output directory, tile collection, acquisition name, and locally resolved raw source.
    """
    candidate = Path(path).expanduser().resolve()

    direct_identity = _processed_store_identity(candidate)
    search_dir = candidate.parent if direct_identity is not None else candidate
    if direct_identity is not None:
        matches = [(candidate, *direct_identity)]
    else:
        matches = []
        for item in search_dir.iterdir():
            if not item.is_dir():
                continue
            identity = _processed_store_identity(item)
            if identity is not None:
                matches.append((item, *identity))

    if matches:
        stems = {stem for _, stem, _ in matches}
        if len(stems) != 1:
            found = ", ".join(sorted(stems))
            raise ValueError(
                f"Expected processed data for one acquisition in {search_dir}, "
                f"found: {found}"
            )
        data_path, stem, _ = min(
            matches,
            key=lambda match: _PROCESSED_SUFFIXES.index(match[2]),
        )
        return search_dir, data_path, stem, None

    source_path = resolve_acquisition_path(candidate)
    output_dir = source_path.parent
    stem = acquisition_stem(source_path)
    checked = []
    for suffix in _PROCESSED_SUFFIXES:
        processed_path = output_dir / f"{stem}{suffix}"
        checked.append(processed_path)
        if processed_path.is_dir():
            return output_dir, processed_path, stem, source_path
    raise FileNotFoundError(
        "Processed data store not found. Checked: "
        + ", ".join(str(item) for item in checked)
    )


def _ssim(arr1: Any, arr2: Any, win_size: int, valid_mask: Any | None = None) -> float:
    """Compute SSIM using cuCIM on the GPU.

    Parameters
    ----------
    arr1 : array-like
        Reference image/volume.
    arr2 : array-like
        Comparison image/volume (same shape as `arr1`).
    win_size : int
        SSIM window size.
    valid_mask : array-like or None
        Geometric intersection of the aligned tile supports. Score only windows
        whose samples are all supported; None scores the complete overlap.

    Returns
    -------
    score : float
        Structural similarity index in [-1, 1], or negative infinity when no
        complete supported window is available.
    """
    if valid_mask is not None:
        eligible = minimum_filter(valid_mask, size=win_size, mode="constant", cval=0)
        if not bool(xp.any(eligible)):
            return -math.inf
    data_range = float(xp.ptp(arr1 if valid_mask is None else arr1[valid_mask]))
    if data_range == 0.0:
        data_range = 1.0
    result = ssim_cuda(
        arr1,
        arr2,
        win_size=win_size,
        data_range=data_range,
        full=valid_mask is not None,
    )
    return float(result if valid_mask is None else xp.mean(result[1][eligible]))


def _aligned_registration_views(
    fixed: Any,
    moving: Any,
    shift: Sequence[float],
) -> tuple[Any, Any]:
    """Align the moving patch at the measured shift and exclude padding.

    Parameters
    ----------
    fixed : Any
        Reference overlap patch used for pairwise registration.
    moving : Any
        Neighbor overlap patch to align with the reference.
    shift : Sequence[float]
        Translation applied to the moving patch, in array-axis order. Fractional
        shifts use linear interpolation; integer shifts return array views.

    Returns
    -------
    tuple
        Matching patches clipped to samples supported by both input arrays.

    Raises
    ------
    ValueError
        If the translation leaves no overlapping samples on an array axis.
    """
    offsets = tuple(float(value) for value in shift)
    if any(
        abs(offset) >= length
        for length, offset in zip(fixed.shape, offsets, strict=False)
    ):
        raise ValueError("registration shift leaves no overlapping samples")
    if any(not offset.is_integer() for offset in offsets):
        aligned = shift_filter(moving, offsets, order=1, prefilter=False)
        slices = tuple(
            slice(
                math.ceil(max(0, offset)),
                math.floor(min(length, length + offset)),
            )
            for length, offset in zip(fixed.shape, offsets, strict=False)
        )
        return fixed[slices], aligned[slices]

    fixed_slices: list[slice] = []
    moving_slices: list[slice] = []
    for length, offset_float in zip(fixed.shape, offsets, strict=False):
        offset = int(offset_float)
        if offset >= 0:
            fixed_slices.append(slice(offset, int(length)))
            moving_slices.append(slice(0, int(length) - offset))
        else:
            fixed_slices.append(slice(0, int(length) + offset))
            moving_slices.append(slice(-offset, int(length)))

    return fixed[tuple(fixed_slices)], moving[tuple(moving_slices)]


def _registration_similarity(
    arr1: Any,
    arr2: Any,
    candidate: Any,
    win_size: int,
    masks: tuple[Any, Any] | None = None,
    registration_axis: int | None = None,
) -> float:
    """Evaluate overlap similarity for a candidate registration correction.

    Parameters
    ----------
    arr1 : array-like
        Reference intensity patch.
    arr2 : array-like
        Moving intensity patch on the same grid.
    candidate : sequence of float
        Candidate displacement in patch pixels.
    win_size : int
        Requested odd SSIM window width.
    masks : tuple of array-like or None
        Reference and moving interpolation-support masks.
    registration_axis : int or None
        Axis used to identify directional registration geometry.

    Returns
    -------
    float
        Structural similarity of the translated overlapping patches.
    """
    try:
        fixed_view, moving_view = _aligned_registration_views(
            arr1,
            arr2,
            candidate,
        )
        valid_mask = None
        if masks is not None:
            fixed_mask, moving_mask = _aligned_registration_views(*masks, candidate)
            tolerance = 4 * xp.finfo(xp.float32).eps
            valid_mask = (fixed_mask >= 1 - tolerance) & (moving_mask >= 1 - tolerance)
            # Remove completely unsupported edge planes before selecting
            # the SSIM window; thin depth overlaps often have one.
            bounds = []
            for axis in range(valid_mask.ndim):
                other_axes = tuple(
                    index for index in range(valid_mask.ndim) if index != axis
                )
                supported = xp.flatnonzero(xp.any(valid_mask, axis=other_axes))
                if supported.size == 0:
                    return -math.inf
                bounds.append(slice(int(supported[0]), int(supported[-1]) + 1))
            bounds = tuple(bounds)
            fixed_view = fixed_view[bounds]
            moving_view = moving_view[bounds]
            valid_mask = valid_mask[bounds]
        # Stage-depth overlaps can be thinner than the configured
        # window even without downsampling. Score the valid aligned
        # support with the largest odd window that fits it.
        effective_window = min(win_size, min(fixed_view.shape))
        effective_window -= 1 - effective_window % 2
        score = -math.inf
        if effective_window >= 3:
            score = _ssim(
                fixed_view,
                moving_view,
                win_size=effective_window,
                valid_mask=valid_mask,
            )
        # A thin depth overlap can have many common voxels but no
        # complete 3D SSIM window. Compare XY means of the same valid
        # planes instead, preserving geometric support in both views.
        if (
            not math.isfinite(score)
            and fixed_view.ndim == 3
            and registration_axis == 0
            and fixed_view.shape[0] <= win_size + 2
        ):
            weights = xp.ones_like(fixed_view) if valid_mask is None else valid_mask
            count = xp.sum(weights, axis=0)
            fixed_view = xp.sum(fixed_view * weights, axis=0) / xp.maximum(count, 1)
            moving_view = xp.sum(moving_view * weights, axis=0) / xp.maximum(count, 1)
            window = min(win_size, min(fixed_view.shape))
            window -= 1 - window % 2
            if window >= 3:
                score = _ssim(
                    fixed_view,
                    moving_view,
                    win_size=window,
                    valid_mask=count > 0,
                )
            valid_mask = count > 0
            effective_window = window
        # A cropped oblique footprint can have a large bounding box but no
        # complete SSIM window of that size. Retain the same score and gate,
        # using the largest odd window supported by actual acquired samples.
        while (
            not math.isfinite(score) and valid_mask is not None and effective_window > 3
        ):
            effective_window -= 2
            score = _ssim(
                fixed_view,
                moving_view,
                win_size=effective_window,
                valid_mask=valid_mask,
            )
        return score
    except ValueError:
        return -math.inf


def _registration_rejection_messages(
    time_index: int,
    maximum_shift_zyx: Sequence[int],
    threshold: float,
    candidates: Sequence[
        tuple[int, int, tuple[int, int, int], tuple[int, int, int], float]
    ],
) -> list[str]:
    """Describe rejected measurements without conflating bad matches and shift limits.

    Parameters
    ----------
    time_index : int
        Timepoint whose measurements are being reported.
    maximum_shift_zyx : sequence of int
        Maximum current correction envelope across the tile pairs.
    threshold : float
        Required SSIM, or zero when similarity filtering is disabled.
    candidates : sequence of tuple
        Rejected pair indices, measured ZYX correction, pair limits and SSIM.

    Returns
    -------
    list of str
        Separate low-similarity diagnostics and qualifying shift-limit warnings.
        No registration values or acceptance decisions are modified.
    """
    qualifying, low_similarity = [], []
    for candidate in candidates:
        (
            qualifying
            if threshold == 0 or candidate[-1] >= threshold
            else low_similarity
        ).append(candidate)
    messages = []
    if low_similarity:
        messages.append(
            f"Registration: rejected {len(low_similarity)} "
            f"low-similarity out-of-range candidates at time index {time_index} "
            f"(SSIM threshold {threshold:.3f}); these do not trigger shift-limit retries."
        )
        for i, j, correction, _limits, similarity in low_similarity:
            messages.append(
                f"  Low-similarity link ({i}, {j}): "
                f"SSIM {similarity:.3f} < {threshold:.3f}; "
                f"candidate ZYX correction {correction}."
            )
    if qualifying:
        largest = tuple(
            int(value)
            for value in np.max(
                np.abs([candidate[2] for candidate in qualifying]), axis=0
            )
        )
        messages.append(
            f"Registration warning: {len(qualifying)} "
            f"{'pair' if len(qualifying) == 1 else 'pairs'} at "
            f"time index {time_index} exceeded the ZYX shift limits "
            f"(maximum envelope {tuple(maximum_shift_zyx)} pixels); "
            f"largest per-axis absolute candidate corrections were {largest}. "
            "Check --max-registration-shift-zyx if tiles remain misaligned."
        )
        for i, j, correction, limits, similarity in qualifying:
            messages.append(
                f"  Rejected link ({i}, {j}): ZYX correction {correction}, "
                f"limits {limits}, SSIM {similarity:.3f}."
            )
    return messages


def _registration_phase_aliases(
    shift: Sequence[float],
    shape: Sequence[int],
    max_shift: Sequence[float],
    shift_sampling: Sequence[int] | None = None,
) -> list[tuple[float, ...]]:
    """Enumerate physically allowed real-space equivalents of one FFT peak.

    Fourier translations are periodic in the registration patch dimensions,
    including any padding introduced by block reduction. Each axis has at
    most two equivalents with nonempty real-space overlap. Geometry filters
    these equivalents; image similarity must still establish a valid match.
    This does not replace the measured peak with another correlation peak.
    """
    choices = []
    sampling = (None,) * len(shape) if shift_sampling is None else shift_sampling
    for value, length, limit, factor in zip(
        shift, shape, max_shift, sampling, strict=True
    ):
        if not math.isfinite(float(value)):
            return []
        positive = float(value) % int(length)
        equivalents = (positive, positive - int(length))
        if factor is not None:
            # Match retained_shift's float32 rounding at native half-pixel ties.
            equivalents = tuple(
                float(np.rint(np.float32(value * factor))) / factor
                for value in equivalents
            )
        choices.append(
            [
                value
                for value in equivalents
                if abs(value) < length and abs(value) <= limit
            ]
        )
    return sorted(
        itertools.product(*choices),
        key=lambda candidate: sum(value * value for value in candidate),
    )


def _bounded_phase_correlation_peak(
    fixed: Any,
    moving: Any,
    max_shift: Sequence[float],
) -> Any:
    """Return the strongest phase-correlation peak inside physical shift limits.

    Parameters
    ----------
    fixed : Any
        Reference overlap patch used for pairwise registration.
    moving : Any
        Neighbor overlap patch to align with the reference.
    max_shift : Sequence[float]
        Maximum absolute registration correction along each sampled axis.

    Returns
    -------
    np.ndarray
        Best integer phase-correlation correction within the per-axis search limits.
    """
    limits = xp.asarray(max_shift, dtype=xp.float32)

    frequency_product = xp.fft.fftn(fixed) * xp.fft.fftn(moving).conj()
    magnitude = xp.abs(frequency_product)
    epsilon = xp.finfo(magnitude.dtype).eps
    # Match skimage/cuCIM's phase normalization before restricting physical lags.
    frequency_product /= xp.maximum(magnitude, 100 * epsilon)
    cross_correlation = xp.abs(xp.fft.ifftn(frequency_product))

    valid_peak = xp.ones(cross_correlation.shape, dtype=xp.bool_)
    signed_coordinates: list[Any] = []
    for axis, (length, limit) in enumerate(
        zip(cross_correlation.shape, limits, strict=False)
    ):
        coordinates = xp.arange(length)
        signed = xp.where(
            coordinates > length // 2,
            coordinates - length,
            coordinates,
        )
        signed_coordinates.append(signed)
        reshape = [1] * cross_correlation.ndim
        reshape[axis] = length
        valid_peak &= xp.abs(signed.reshape(reshape)) <= limit

    peak_index = xp.unravel_index(
        xp.argmax(xp.where(valid_peak, cross_correlation, -xp.inf)),
        cross_correlation.shape,
    )
    return xp.asarray(
        [signed_coordinates[axis][index] for axis, index in enumerate(peak_index)],
        dtype=xp.float32,
    )


def _refine_depth_candidate(
    fixed: Any,
    moving: Any,
    masks: tuple[Any, Any],
    nominal_z: int,
    phase_shift: Sequence[float],
    z_limit: int,
    win_size: int,
) -> tuple[Any, float]:
    """Search contextual depth samples at the measured lateral displacement.

    Pearson correlation of axial differences measures Z-varying specimen
    agreement, excluding shared XY background that cannot constrain depth.
    Adjacent samples must both have full geometric support. SSIM independently
    gates the selected match on the original intensities.

    Parameters
    ----------
    fixed : array-like
        Reference volume with depth context.
    moving : array-like
        Moving volume with depth context.
    masks : tuple of array-like
        Reference and moving interpolation support.
    nominal_z : int
        Nominal depth displacement in pixels.
    phase_shift : sequence of float
        Phase estimate in the contextual ZYX grid.
    z_limit : int
        Maximum depth search correction.
    win_size : int
        Requested SSIM window width.

    Returns
    -------
    tuple[array-like, float]
        Selected ZYX shift and its structural similarity.
    """
    lateral_shift = phase_shift[1:]
    lateral = tuple(round(value) for value in lateral_shift)
    nominal = (nominal_z, 0, 0)
    nominal_correlation = -math.inf
    min_correlation = 0.3
    best = None
    best_score = -math.inf
    fixed_axial = xp.diff(fixed, axis=0)
    moving_axial = xp.diff(moving, axis=0)
    axial_masks = tuple((mask[:-1] > 0.999) & (mask[1:] > 0.999) for mask in masks)
    # Measure a small guard band as well: a peak beyond the requested limit
    # must be rejected by the caller rather than clamped onto the limit.
    shifts = [(nominal_z + dz, *lateral) for dz in range(-z_limit - 2, z_limit + 3)]
    if nominal not in shifts:
        shifts.append(nominal)
    for shift in shifts:
        try:
            a, b = _aligned_registration_views(fixed_axial, moving_axial, shift)
            ma, mb = _aligned_registration_views(*axial_masks, shift)
        except ValueError:
            continue
        common = ma & mb
        # Two supported adjacent differences require three original planes.
        if int(xp.count_nonzero(xp.any(common, axis=(1, 2)))) < 2:
            continue
        a, b = a[common], b[common]
        if a.size < 3:
            continue
        a = a - xp.mean(a)
        b = b - xp.mean(b)
        denominator = xp.sqrt(xp.sum(a * a) * xp.sum(b * b))
        if float(denominator) <= 0:
            continue
        correlation = float(xp.sum(a * b) / denominator)
        if shift == nominal:
            nominal_correlation = correlation
        if shift[1:] == lateral and correlation > best_score:
            best_score, best = correlation, shift
    # High intensity SSIM or a shared XY illumination pattern does not provide
    # evidence for axial alignment. Require agreement of Z-varying features.
    if best is None or best_score < min_correlation:
        return xp.asarray((nominal_z, *lateral_shift)), -math.inf
    # Preserve the fractional lateral measurement when checking similarity.
    best = (best[0], *lateral_shift)
    matched = match_histograms(moving, fixed)
    score = _registration_similarity(fixed, matched, best, win_size, masks, 0)
    # Only arbitrate a disagreement. A guard-band peak must still be rejected.
    if (
        best[0] != phase_shift[0]
        and best != nominal
        and abs(best[0] - nominal_z) <= z_limit
        and nominal_correlation >= min_correlation
    ):
        nominal_score = _registration_similarity(
            fixed, matched, nominal, win_size, masks, 0
        )
        if nominal_score > score:
            best, score = nominal, nominal_score
    return xp.asarray(best, dtype=xp.float32), score


@njit(nogil=True)
def _accumulate_tile_block(
    fused: np.ndarray,
    weight: np.ndarray,
    source: np.ndarray,
    channel_present: np.ndarray,
    valid_zy: np.ndarray,
    z_weights: np.ndarray,
    y_weights: np.ndarray,
    x_weights: np.ndarray,
    z_off: int,
    y_off: int,
    x_off: int,
    source_z: int = 0,
    source_y: int = 0,
    source_x: int = 0,
) -> None:
    """Accumulate supported channel rows without copying source sub-volumes.

    Parameters
    ----------
    fused : numpy.ndarray
        Float32 accumulation buffer of shape (C, dz, Y, X) for the current block.
    weight : numpy.ndarray
        Float32 weight accumulation buffer of shape (C, dz, Y, X), or
        (1, dz, Y, X) when every contributing tile contains all channels.
    source : numpy.ndarray
        Source CZYX block. The feather-profile lengths select the crop extent;
        source offsets locate that crop without making a strided sub-volume.
    channel_present : numpy.ndarray
        Boolean vector identifying channels participating in weighted blending.
    valid_zy : numpy.ndarray
        Metadata-derived fraction of valid interpolation samples per ZY bin,
        with shape (sub_dz, Y_tile). Boolean masks represent complete bins.
        Sources already contain this coverage factor, so only the denominator
        receives it. Unsupported rows contribute neither signal nor weight;
        pixel intensity is never used to infer coverage.
    z_weights, y_weights, x_weights : numpy.ndarray
        Separable float32 feather profiles for the tile sub-volume.
    z_off : int
        Z origin of the weighted crop within the accumulation buffers.
    y_off : int
        Y origin of the weighted crop within the accumulation buffers.
    x_off : int
        X origin of the weighted crop within the accumulation buffers.
    source_z, source_y, source_x : int
        Crop origin inside the source block, defaulting to its first voxel.

    Returns
    -------
    None
        Operates in-place on `fused` and `weight`.

    Notes
    -----
    uint16 sources retain Numba's double-precision multiply/add
    intermediates before storing into float32 accumulation. Casting them first
    can move normalized pixels across an integer truncation boundary.
    """
    c_dim, _, _, _ = fused.shape
    sub_dz, y_sub, x_sub = len(z_weights), len(y_weights), len(x_weights)
    total = sub_dz * y_sub
    first_channel = np.argmax(channel_present)

    for c in range(c_dim):
        if not channel_present[c]:
            continue
        weight_channel = 0 if weight.shape[0] == 1 else c
        for idx in range(total):
            dz_i = idx // y_sub
            y_i = idx % y_sub
            coverage = np.float32(valid_zy[dz_i, y_i])
            if coverage == 0:
                continue
            gz = z_off + dz_i
            gy = y_off + y_i
            zy_weight = z_weights[dz_i] * y_weights[y_i]
            for x_i in range(x_sub):
                gx = x_off + x_i
                w_val = zy_weight * x_weights[x_i]
                if weight.shape[0] != 1 or c == first_channel:
                    weight[weight_channel, gz, gy, gx] += w_val * coverage
                fused[c, gz, gy, gx] += (
                    source[c, source_z + dz_i, source_y + y_i, source_x + x_i] * w_val
                )


@njit(nogil=True, error_model="numpy")
def _normalize_block(
    fused: np.ndarray,
    weight: np.ndarray,
    output: np.ndarray,
    z_off: int = 0,
    y_off: int = 0,
    x_off: int = 0,
) -> None:
    """Normalize and cast channel rows directly into the output block.

    Parameters
    ----------
    fused : numpy.ndarray
        Float32 accumulation buffer of shape (C, dz, Y, X).
    weight : numpy.ndarray
        Float32 weight buffer of shape (C, dz, Y, X), or a single shared
        channel when all contributing tiles contain every channel.
    output : numpy.ndarray
        Destination CZYX block with float32 or uint16 dtype. Uint16 values clip
        to [0, 65535] and truncate; float32 values retain their range.
        Unsupported pixels become zero.
    z_off, y_off, x_off : int
        Origin of the normalized region in the destination block.

    Returns
    -------
    None
        Writes into `output`, which may alias `fused` for in-place normalization.
    """
    c_dim, dz, y_dim, x_dim = fused.shape
    total = dz * y_dim

    for c in range(c_dim):
        weight_channel = 0 if weight.shape[0] == 1 else c
        for idx in range(total):
            z_i = idx // y_dim
            y_i = idx % y_dim
            for x_i in range(x_dim):
                w_val = weight[weight_channel, z_i, y_i, x_i]
                value = fused[c, z_i, y_i, x_i] / w_val if w_val > 0 else np.float32(0)
                if output.itemsize == 2:
                    value = min(max(value, np.float32(0)), np.float32(65535))
                output[c, z_off + z_i, y_off + y_i, x_off + x_i] = value


def _partition_fusion_block(
    bounds: tuple[int, int, int, int, int, int],
    contributors: Sequence[tuple[int, tuple[int, int, int]]],
    tile_shapes: Sequence[tuple[int, int, int]] | tuple[int, int, int],
) -> list[
    tuple[
        tuple[int, int, int, int, int, int],
        list[tuple[int, tuple[int, int, int]]],
    ]
]:
    """Partition a block wherever its set of contributing tiles changes.

    This preserves the block-oriented memory bound while exposing exclusive tile
    interiors for direct copying. Adjacent regions with identical contributors
    are merged to avoid unnecessary TensorStore reads and repeated DCT context.

    Parameters
    ----------
    bounds : tuple[int, int, int, int, int, int]
        Half-open spatial block bounds in ZYX order.
    contributors : Sequence[tuple[int, tuple[int, int, int]]]
        Tile indices and integer canvas ZYX origins intersecting the output block.
    tile_shapes : Sequence[tuple[int, int, int]] | tuple[int, int, int]
        Per-tile spatial dimensions in ZYX order.

    Returns
    -------
    list
        Spatial sub-blocks paired with the tiles contributing to each sub-block.
    """
    z0, z1, y0, y1, x0, x1 = bounds
    shapes = _registration_tile_shapes(
        tile_shapes, max((index for index, _ in contributors), default=-1) + 1
    ).astype(np.int64)

    cuts = [{z0, z1}, {y0, y1}, {x0, x1}]
    for tile_index, (oz, oy, ox) in contributors:
        tile_z, tile_y, tile_x = shapes[tile_index]
        for axis_cuts, lo, hi, tile_lo, tile_length in (
            (cuts[0], z0, z1, oz, tile_z),
            (cuts[1], y0, y1, oy, tile_y),
            (cuts[2], x0, x1, ox, tile_x),
        ):
            axis_cuts.add(max(lo, tile_lo))
            axis_cuts.add(min(hi, tile_lo + tile_length))

    z_cuts, y_cuts, x_cuts = (sorted(axis) for axis in cuts)
    regions: list[
        tuple[
            tuple[int, int, int, int, int, int],
            list[tuple[int, tuple[int, int, int]]],
        ]
    ] = []
    for rz0, rz1 in itertools.pairwise(z_cuts):
        for ry0, ry1 in itertools.pairwise(y_cuts):
            for rx0, rx1 in itertools.pairwise(x_cuts):
                region_contributors = [
                    (p, offset)
                    for p, offset in contributors
                    if offset[0] <= rz0
                    and offset[0] + shapes[p][0] >= rz1
                    and offset[1] <= ry0
                    and offset[1] + shapes[p][1] >= ry1
                    and offset[2] <= rx0
                    and offset[2] + shapes[p][2] >= rx1
                ]
                if not region_contributors:
                    continue
                region = (rz0, rz1, ry0, ry1, rx0, rx1)
                if (
                    regions
                    and regions[-1][1] == region_contributors
                    and regions[-1][0][:4] == region[:4]
                    and regions[-1][0][5] == region[4]
                ):
                    previous, previous_contributors = regions[-1]
                    regions[-1] = (
                        (*previous[:5], region[5]),
                        previous_contributors,
                    )
                else:
                    regions.append((region, region_contributors))
    # Edges belonging to other tiles may also split an unchanged contributor set
    # along Y or Z. Coalesce those cuts before rendering the same overlap again.
    for axis in (1, 0):
        merged = []
        latest = {}
        for bounds, region_contributors in regions:
            key = (
                tuple(region_contributors),
                tuple(
                    value
                    for dimension in range(3)
                    if dimension != axis
                    for value in bounds[2 * dimension : 2 * dimension + 2]
                ),
            )
            previous = latest.get(key)
            if (
                previous is not None
                and merged[previous][0][2 * axis + 1] == bounds[2 * axis]
            ):
                combined = list(merged[previous][0])
                combined[2 * axis + 1] = bounds[2 * axis + 1]
                merged[previous] = (tuple(combined), region_contributors)
            else:
                latest[key] = len(merged)
                merged.append((bounds, region_contributors))
        regions = merged
    return regions


def _registration_tile_shapes(
    tile_shape_zyx: Sequence[int] | Sequence[Sequence[int]],
    tile_count: int,
) -> np.ndarray:
    """Normalize one common shape or one ZYX shape per registration tile.

    Parameters
    ----------
    tile_shape_zyx : Sequence[int] | Sequence[Sequence[int]]
        Shared or per-tile spatial dimensions in ZYX order.
    tile_count : int
        Number of tiles represented by the shape array.

    Returns
    -------
    np.ndarray
        ZYX dimensions broadcast to one spatial shape per tile.
    """
    shapes = np.asarray(tile_shape_zyx, dtype=np.float64)
    if shapes.shape == (3,):
        shapes = np.broadcast_to(shapes, (tile_count, 3))
    return shapes


def _connected_tile_components(
    tile_indices: Sequence[int], pairs: Iterable[tuple[int, int]]
) -> list[list[int]]:
    """Group tile indices by accepted links, including isolated tiles.

    Parameters
    ----------
    tile_indices : sequence of int
        Tile indices belonging to one graph or timepoint.
    pairs : iterable of tuple[int, int]
        Undirected links. Links outside the selected indices are ignored.

    Returns
    -------
    list of list of int
        Components in first-tile order, each with its first tile as anchor.
    """
    connected = DisjointSet(tile_indices)
    order = {node: index for index, node in enumerate(connected)}
    for left, right in pairs:
        if left in connected and right in connected:
            connected.merge(left, right)
    components = [
        sorted(component, key=order.__getitem__) for component in connected.subsets()
    ]
    return sorted(components, key=lambda component: order[component[0]])


def _select_nearest_registration_pairs(
    positions_zyx: Sequence[Sequence[float]],
    tile_shape_zyx: Sequence[int] | Sequence[Sequence[int]],
    pixel_size_zyx: Sequence[float],
    pairs: Sequence[tuple[int, int]],
    *,
    is_2d: bool = False,
) -> list[tuple[int, int]]:
    """Select a connected nearest-overlap graph for pairwise registration.

    The caller supplies geometric overlaps. Within each connected component,
    the distance cutoff is the shortest one that still connects that component.
    Every overlap at or below that cutoff is retained, preserving useful cycles
    between face-adjacent tiles while dropping diagonal and farther redundant
    overlaps.

    Parameters
    ----------
    positions_zyx
        Image-placement tile positions in physical ZYX coordinates.
    tile_shape_zyx
        Common ZYX shape or one ZYX shape per tile, in voxels.
    pixel_size_zyx
        ZYX voxel spacing in physical units.
    pairs
        Geometric overlap pairs already selected by the caller.
    is_2d
        Ignore physical Z displacement for projection data.

    Returns
    -------
    list[tuple[int, int]]
        Local position-index pairs to register.
    """
    positions = np.asarray(positions_zyx, dtype=np.float64)
    pixel_size = np.asarray(pixel_size_zyx, dtype=np.float64)
    tile_shapes = _registration_tile_shapes(tile_shape_zyx, len(positions))

    physical_shapes = tile_shapes * pixel_size
    edges_by_component: dict[int, list[tuple[float, int, int]]] = {}
    components = _connected_tile_components(range(len(positions)), pairs)
    component_by_node = {
        node: index for index, component in enumerate(components) for node in component
    }
    for i, j in pairs:
        delta = positions[j] - positions[i]
        if is_2d:
            delta[0] = 0.0
        pair_scale = np.maximum(physical_shapes[i], physical_shapes[j])
        distance = float(np.linalg.norm(delta / pair_scale))
        edges_by_component.setdefault(component_by_node[i], []).append((distance, i, j))

    selected: list[tuple[int, int]] = []
    for component, component_edges in edges_by_component.items():
        component_edges.sort()
        component_nodes = components[component]
        connected = DisjointSet(component_nodes)

        merges_needed = len(component_nodes) - 1
        merges = 0
        cutoff = component_edges[-1][0]
        for distance, i, j in component_edges:
            if connected.merge(i, j):
                merges += 1
            if merges == merges_needed:
                cutoff = distance
                break

        tolerance = max(1e-12, cutoff * 1e-6)
        selected.extend(
            (i, j)
            for distance, i, j in component_edges
            if distance <= cutoff + tolerance
        )

    selected.sort()
    return selected


def _depth_histogram_mapping(
    source: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray | tuple[np.ndarray, np.ndarray], str]:
    """Retain the intensity mapping returned by upstream histogram matching.

    Parameters
    ----------
    source : numpy.ndarray
        Complete supported, coverage-normalized source intensities.
    reference : numpy.ndarray
        Supported intensities from the first acquired depth at the same XY.

    Returns
    -------
    tuple
        A dense uint16 lookup or floating-point source/matched intensity arrays,
        and the backend name.
        Reusing this mapping avoids matching individual fusion blocks.
    """
    integer_histogram = source.dtype == reference.dtype == np.dtype(np.uint16)
    # Upstream uses bounded bincount tables for uint16. Float inputs instead
    # require sorting and full-size inverse indices.
    required_bytes = (
        source.nbytes + reference.nbytes + 12 * source.size + 16 * 2**20
        if integer_histogram
        else 64 * (source.size + reference.size)
    )
    matched = None
    backend = "scikit-image"
    if USING_GPU and cp is not None:
        pool = cp.get_default_memory_pool()
        available = int(cp.cuda.runtime.memGetInfo()[0]) + pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit() - pool.used_bytes())
        if required_bytes <= (available if integer_histogram else 0.8 * available):
            device_source = device_reference = device_matched = device_lookup = None
            try:
                device_source = cp.asarray(source)
                device_reference = cp.asarray(reference)
                device_matched = match_histograms(
                    device_source, device_reference, channel_axis=None
                )
                if integer_histogram:
                    device_lookup = cp.full(65536, cp.nan, dtype=cp.float64)
                    # Equal input intensities have identical upstream results.
                    # Bound index-conversion scratch and transfer only the LUT.
                    for start in range(0, source.size, 2**20):
                        stop = start + 2**20
                        cp.put(
                            device_lookup,
                            device_source[start:stop],
                            device_matched[start:stop],
                            mode="wrap",
                        )
                    matched = cp.asnumpy(device_lookup)
                else:
                    matched = cp.asnumpy(device_matched)
                backend = "cucim"
            except (
                cp.cuda.memory.OutOfMemoryError,
                cp.cuda.runtime.CUDARuntimeError,
            ) as error:
                if (
                    isinstance(error, cp.cuda.runtime.CUDARuntimeError)
                    and error.status != 2
                ):
                    raise
            finally:
                del device_source, device_reference, device_matched, device_lookup
            # Leave the exception scope first: its traceback retains upstream
            # sort buffers until then. Only allocation failures retry on CPU.
            if matched is None:
                pool.free_all_blocks()
    if matched is None:
        # Integer matching needs bincount's index conversion or the matched
        # output. Float matching also retains sort buffers and inverse indices.
        host_bytes = (
            8 * max(source.size, reference.size) + 16 * 2**20
            if integer_histogram
            else max(
                56 * source.size,
                44 * source.size + 20 * reference.size,
                36 * source.size + 28 * reference.size,
            )
        )
        # The float bound already assumes every sample has a distinct intensity.
        # Do not apply another reserve to the conservative host-memory bound.
        available = psutil.virtual_memory().available
        if host_bytes > available:
            raise MemoryError(
                "Depth histogram matching estimates "
                f"{host_bytes / 2**30:.1f} GiB of additional working memory; "
                f"{available / 2**30:.1f} GiB is available."
            )
        matched = cpu_match_histograms(source, reference, channel_axis=None)
    if integer_histogram:
        # Every occurrence of an intensity has the same upstream result. Keep
        # one result per uint16 value without sorting a billion-voxel vector.
        lookup = matched if backend == "cucim" else np.full(65536, np.nan, np.float64)
        if backend != "cucim":
            for start in range(0, source.size, 2**20):
                stop = start + 2**20
                np.put(lookup, source[start:stop], matched[start:stop])
        present = np.isfinite(lookup)
        # Blending can introduce intensities absent from the training layer.
        # Preserve interpolation, endpoint clamping and float32 assignment once.
        return np.interp(
            np.arange(65536), np.flatnonzero(present), lookup[present]
        ).astype(np.float32), backend
    values, first = np.unique(source, return_index=True)
    # np.interp consumes float64 knots. Convert once so concurrent block reads
    # share these maps instead of repeatedly copying the full lookup arrays.
    return (values.astype(np.float64), matched[first].astype(np.float64)), backend


def _registration_sampling(
    overlap_shape: Sequence[int],
    downsample_factors: Sequence[int],
    ssim_window: int,
    is_2d: bool,
) -> tuple[int, ...]:
    """Choose downsampling that retains enough samples for overlap scoring.

    Parameters
    ----------
    overlap_shape : sequence of int
        Overlap dimensions in ZYX order.
    downsample_factors : sequence of int
        Requested downsampling along ZYX.
    ssim_window : int
        Requested structural similarity window width.
    is_2d : bool
        Whether scoring excludes the singleton Z axis.

    Returns
    -------
    tuple of int
        Effective ZYX downsampling factors for this overlap.
    """
    active_shape = overlap_shape[1:] if is_2d else overlap_shape
    window = min(ssim_window, min(active_shape))
    window -= 1 - window % 2
    return tuple(
        max(1, min(factor, length // max(3, window)))
        for factor, length in zip(downsample_factors, overlap_shape, strict=False)
    )


def _infer_registration_limits(
    positions_zyx: Sequence[Sequence[float]],
    tile_shapes_zyx: Sequence[Sequence[int]],
    pixel_size_zyx: Sequence[float],
    downsample_factors: Sequence[int],
    angle_deg: float | None,
    *,
    is_2d: bool = False,
    overlap_zyx_um: Sequence[float | None] | None = None,
) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Infer search envelopes from physical overlaps and OPM scan geometry.

    Recorded acquisition overlap sets each axis's search allowance, with two
    registration sampling bins as a floor. Missing metadata uses the measured
    nearest-face overlap, or the tile extent on untiled axes. Depth pairs
    additionally allow the oblique-plane footprint displacement dz*cot(theta)
    along image Y. This is a search allowance, not a shear of tile origins.
    Depth-face pairs retain three matched planes where available rather than
    capping Z at half the nominal intersection. Thinner tiles have zero Z
    allowance. Other axes retain at least half their overlap.

    Parameters
    ----------
    positions_zyx : sequence of sequence of float
        Nominal tile origins in physical ZYX coordinates.
    tile_shapes_zyx : sequence of sequence of int
        Tile dimensions in ZYX pixels.
    pixel_size_zyx : sequence of float
        Physical voxel spacing in the same units as the origins.
    downsample_factors : sequence of int
        Requested ZYX registration downsampling factors.
    angle_deg : float or None
        Oblique scan angle in degrees, or None when unavailable.
    is_2d : bool, default = False
        Whether tiles represent planar images.
    overlap_zyx_um : sequence of float or None, optional
        Recorded acquisition overlaps in physical image ZYX units. None on
        an axis falls back to stage geometry, without a fractional budget.

    Returns
    -------
    dict
        Overlapping tile pairs mapped to maximum ZYX corrections in pixels.
    """
    positions = np.asarray(positions_zyx, dtype=np.float64)
    if len(positions) == 0:
        return {}
    shapes = _registration_tile_shapes(tile_shapes_zyx, len(positions))
    spacing = np.asarray(pixel_size_zyx, dtype=np.float64)
    sampling = np.asarray(downsample_factors, dtype=np.int64)
    if sampling.shape != (3,) or np.any(sampling < 1):
        raise ValueError("downsample_factors must contain three positive values")
    pairs = _select_registration_pairs(positions, shapes, spacing, is_2d=is_2d)
    nearest_pairs = set(
        _select_nearest_registration_pairs(
            positions,
            shapes,
            spacing,
            pairs,
            is_2d=is_2d,
        )
    )
    overlaps = {}
    face_overlaps: list[list[float]] = [[], [], []]
    for left, right in pairs:
        delta = np.abs(positions[right] - positions[left]) / spacing
        overlap = (
            np.minimum(
                positions[left] + shapes[left] * spacing,
                positions[right] + shapes[right] * spacing,
            )
            - np.maximum(positions[left], positions[right])
        ) / spacing
        if is_2d:
            delta[0] = 0
            overlap[0] = 1
        overlaps[left, right] = overlap
        # The dominant normalized separation identifies the tile face. Do
        # not let a small diagonal intersection set another axis's budget.
        axis = int(np.argmax(delta / np.minimum(shapes[left], shapes[right])))
        if (left, right) in nearest_pairs and delta[axis] > 0:
            face_overlaps[axis].append(float(overlap[axis]))
    extent = np.min(shapes, axis=0)
    recorded_overlap = (None, None, None) if overlap_zyx_um is None else overlap_zyx_um
    if len(recorded_overlap) != 3 or any(
        value is not None and (not math.isfinite(value) or value < 0)
        for value in recorded_overlap
    ):
        raise ValueError("overlap_zyx_um must contain three nonnegative values or None")
    base = np.maximum(
        2 * sampling,
        np.ceil(
            [
                recorded_overlap[axis] / spacing[axis]
                if recorded_overlap[axis] is not None
                else min(values)
                if values
                else extent[axis]
                for axis, values in enumerate(face_overlaps)
            ]
        ),
    )
    cotangent = (
        1.0 / math.tan(math.radians(angle_deg))
        if angle_deg is not None and 0 < angle_deg < 90 and not is_2d
        else 0.0
    )
    limits = {}
    for pair, overlap in overlaps.items():
        left, right = pair
        budget = base.copy()
        budget[1] += (
            abs(positions[right, 0] - positions[left, 0]) * cotangent / spacing[1]
        )
        cap = np.floor(overlap / 2)
        separation = np.abs(positions[right] - positions[left]) / spacing
        depth_pair = (
            not is_2d
            and separation[0] > 0
            and int(np.argmax(separation / np.minimum(shapes[left], shapes[right])))
            == 0
        )
        if depth_pair:
            # Narrow depth intersections must not cap corrections at half their
            # width. Context reads below permit matching outside that crop.
            # A correction towards the other tile increases the overlap. Do
            # not limit that correction by the small nominal intersection.
            # The contextual search checks actual common geometric support.
            cap[0] = max(0, min(shapes[left, 0], shapes[right, 0]) - 3)
        budget = np.minimum(np.ceil(budget), cap)
        if is_2d:
            budget[0] = 0
        limits[pair] = tuple(int(value) for value in budget)
    return limits


def _select_registration_pairs(
    positions_zyx: Sequence[Sequence[float]],
    tile_shape_zyx: Sequence[int] | Sequence[Sequence[int]],
    pixel_size_zyx: Sequence[float],
    *,
    is_2d: bool = False,
) -> list[tuple[int, int]]:
    """Return every pair whose physical tile bounding boxes overlap.

    Parameters
    ----------
    positions_zyx : Sequence[Sequence[float]]
        Physical tile origins in ZYX order, in micrometers.
    tile_shape_zyx : Sequence[int] | Sequence[Sequence[int]]
        Shared or per-tile spatial dimensions in ZYX order.
    pixel_size_zyx : Sequence[float]
        Physical voxel spacing in ZYX order, in micrometers.
    is_2d : bool
        Use projection-plane geometry rather than volumetric overlap.

    Returns
    -------
    list[tuple[int, int]]
        Neighbor tile pairs selected from stage geometry and physical overlap.
    """
    positions = np.asarray(positions_zyx, dtype=np.float64)
    pixel_size = np.asarray(pixel_size_zyx, dtype=np.float64)
    tile_shapes = _registration_tile_shapes(tile_shape_zyx, len(positions))

    physical_shapes = tile_shapes * pixel_size
    selected = []
    for left in range(len(positions)):
        overlap = np.logical_and(
            positions[left] < positions[left + 1 :] + physical_shapes[left + 1 :],
            positions[left + 1 :] < positions[left] + physical_shapes[left],
        )
        if is_2d:
            overlap[:, 0] = True
        selected.extend(
            (left, left + 1 + int(right))
            for right in np.flatnonzero(np.all(overlap, axis=1))
        )
    return selected


class TileFusion:
    """Register and fuse processed OPM tiles onto a common physical ZYX grid.

    Registration and robust global placement are solved independently for each
    timepoint, with one fixed tile per connected component. Fusion writes a
    shared TCZYX OME-NGFF volume and its multiscale pyramid.
    """

    def __init__(
        self,
        root_path: str | Path,
        blend_pixels: tuple[int, int, int] = (20, 600, 400),
        downsample_factors: tuple[int, int, int] = DEFAULT_REGISTRATION_DOWNSAMPLE,
        ssim_window: int = DEFAULT_REGISTRATION_SSIM_WINDOW,
        threshold: float = 0.7,
        multiscale_factors: Sequence[int] = (2, 4, 8, 16, 32),
        resolution_multiples: Sequence[int | Sequence[int]] = (
            (1, 1, 1),
            (2, 2, 2),
            (4, 4, 4),
            (8, 8, 8),
            (16, 16, 16),
            (32, 32, 32),
        ),
        max_workers: int | None = None,
        debug: bool = False,
        channel_to_use: int = 0,
        multiscale_downsample: str = "stride",
        fusion_ram_fraction: float = 0.4,
        max_in_flight_writes: int = 2,
        chunk_shape_yx: tuple[int, int] = (1024, 1024),
        optimization_rel_threshold: float = 0.5,
        optimization_abs_threshold: float = 1.5,
        max_registration_shift_zyx: tuple[int, int, int] | None = None,
        reverse_stage_y: bool = True,
        reverse_stage_z: bool | None = None,
        roi_selection: PhysicalRoi | None = None,
        normalize_depth_intensity: bool = True,
        registration_retries: int = 2,
        output_dir: str | Path | None = None,
        registration_context_limit_zyx: tuple[int, int, int] | None = None,
        content_aware: bool = False,
    ) -> None:
        """Initialize registration and fusion for a processed acquisition.

        Parameters
        ----------
        root_path : str or pathlib.Path
            Source acquisition, processed collection, or output directory. Directory
            discovery prefers deskewed volumes and deconvolved data; an explicit
            processed-store path selects that store directly.
        blend_pixels : tuple[int, int, int]
            Feathering width in ZYX voxels.
        downsample_factors : tuple[int, int, int]
            Registration downsampling factors in ZYX order.
        ssim_window : int
            Structural-similarity window width.
        threshold : float
            Minimum accepted pairwise registration score.
        multiscale_factors : sequence of int
            Downsampling factors for pyramid levels.
        resolution_multiples : sequence of int or sequence of int
            NGFF spatial scale multiples for pyramid levels.
        max_workers : int or None
            Maximum number of fusion blocks rendered concurrently.
        debug : bool
            Whether to emit diagnostic messages.
        channel_to_use : int
            Channel index used for registration.
        multiscale_downsample : str
            Pyramid downsampling method.
        fusion_ram_fraction : float
            Fraction of available host RAM allocated to fusion buffers.
        max_in_flight_writes : int
            Maximum number of pending TensorStore writes.
        chunk_shape_yx : tuple[int, int]
            Spatial output chunk shape.
        optimization_rel_threshold : float
            Relative residual threshold for registration outliers.
        optimization_abs_threshold : float
            Absolute residual threshold in effective registration sampling bins.
        max_registration_shift_zyx : tuple[int, int, int] or None
            Maximum accepted registration correction in ZYX voxels. None
            reads recorded acquisition overlap and bounds each pair using stage
            geometry, voxel size, scan angle, and registration sampling.
        reverse_stage_y : bool
            Whether to reverse stage-derived image-Y placement. Tile pixel
            arrays are not modified.
        reverse_stage_z : bool or None
            Whether to convert physical stage Z into the opposite laboratory-Z
            placement coordinate. ``None`` detects whether processing already
            transformed the stored positions. Tile pixels and scan ordering are
            never modified.
        roi_selection : PhysicalRoi or None
            Optional physical YX crop. Tile selection ignores Z so every stage-Z
            level intersecting the rectangle is retained.
        normalize_depth_intensity : bool
            Histogram-match processed layers to the first acquired depth per
            channel and timepoint. ROIs combine tiles within each cropped depth
            layer; full acquisitions match at each physical stage XY.
        registration_retries : int
            Maximum automatic search expansions. Each expansion remeasures only
            affected pairs and refits all global offsets. Explicit shift limits
            are never expanded.
        output_dir : str or pathlib.Path or None
            Destination for fused OME-Zarr images. None writes beside the
            processed tiles. Registration and depth-histogram records stay there.
        registration_context_limit_zyx : tuple[int, int, int] or None
            Maximum search supported by a preplanned ROI read context. Clamp
            per-pair automatic limits and retries to this ceiling without
            changing their geometry-based allowances.
        content_aware : bool
            Weight overlaps by GPU DCT entropy and geometric feathering.

        Returns
        -------
        None
            No value is returned.
        """
        (
            processing_dir,
            self.data,
            self.acquisition_name,
            source_path,
        ) = resolve_fusion_input(root_path)
        self.output_dir = (
            processing_dir
            if output_dir is None
            else Path(output_dir).expanduser().resolve()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if max_workers is None:
            max_workers = _default_fusion_workers()
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.content_aware = bool(content_aware)
        if self.content_aware:
            require_gpu_backend()
        self._max_workers = int(max_workers)
        self._source_cache_bytes = min(
            4 * 1024**3,
            max(1, int(psutil.virtual_memory().available * 0.1)),
        )
        self._source_context = ts.Context(
            {
                "cache_pool": {
                    "total_bytes_limit": self._source_cache_bytes,
                },
                "data_copy_concurrency": {
                    "limit": min(8, self._max_workers),
                },
            }
        )
        collection = open_position_collection(self.data)
        self.processing_state = ProcessingState.read(
            processing_state_path(processing_dir, self.acquisition_name)
        )
        self.processing_state.run(self.data)
        state_source_path = self.processing_state.source_path()
        if source_path is not None and source_path != state_source_path:
            raise ValueError(
                "Processing state source does not match the fusion acquisition"
            )
        self.root = state_source_path
        self.acquisition = inspect_acquisition(self.root)
        source_open_futures = [
            ts.open(
                array.spec(retain_context=False),
                context=self._source_context,
                recheck_cached_data=False,
            )
            for array in collection.arrays
        ]
        self.position_arrays = tuple(future.result() for future in source_open_futures)
        self.output_dtype = np.dtype(self.position_arrays[0].dtype.numpy_dtype)
        input_chunks = self.position_arrays[0].chunk_layout.read_chunk.shape
        self._input_chunk_zyx = tuple(int(value) for value in input_chunks[-3:])
        roi_series = self.processing_state.roi_series(self.data)
        self._variable_roi_tiles = bool(roi_series)
        self.reverse_stage_y = bool(reverse_stage_y)
        if reverse_stage_z is None:
            reverse_stage_z = not self.acquisition.stage_axis_flips_xyz[2]
        self.reverse_stage_z = bool(reverse_stage_z)
        self._pixel_size = tuple(float(value) for value in collection.voxel_size_um)
        self.time_interval_s = collection.time_interval_s
        self.roi_selection = roi_selection
        if self._variable_roi_tiles:
            records = roi_series
            time_count = max(int(record["time_index"]) for record in records) + 1
            self._tile_positions = []
            self._tile_shapes = []
            self._tile_time_indices = []
            self._tile_source_position_indices = []
            self._roi_tile_records = tuple(records)
            tiles_by_time: list[list[int]] = [[] for _ in range(time_count)]
            for tile_index, (record, array, origin) in enumerate(
                zip(
                    records,
                    self.position_arrays,
                    collection.spatial_origins_zyx_um,
                    strict=False,
                )
            ):
                time_index = int(record["time_index"])
                position_index = int(record["position_index"])
                initial_origin = tuple(float(value) for value in origin)
                array_shape = tuple(int(value) for value in array.shape)
                self._tile_positions.append(initial_origin)
                self._tile_shapes.append(array_shape[-3:])
                self._tile_time_indices.append(time_index)
                self._tile_source_position_indices.append(position_index)
                tiles_by_time[time_index].append(tile_index)
            self._tiles_by_time = tuple(tuple(group) for group in tiles_by_time)
            self.time_dim = time_count
            self.position_dim = max(len(group) for group in tiles_by_time)
            self.channels = int(self.position_arrays[0].shape[1])
            self.z_dim = max(shape[0] for shape in self._tile_shapes)
            self.y_dim = max(shape[1] for shape in self._tile_shapes)
            self.x_dim = max(shape[2] for shape in self._tile_shapes)
            self._source_position_indices = tuple(
                dict.fromkeys(self._tile_source_position_indices)
            )
            # These origins already include the optimized full-fusion placement
            # plus the scan/X read and post-deskew crop offsets. They seed a new
            # registration against the processed (normally deconvolved) ROI tiles.
            self._reuse_registered_roi_placements = False
        else:
            collection_shape = collection.shape
            coordinate_metadata = collection.attributes.get(
                "opm_processing_coordinates", {}
            )
            coordinate_version = coordinate_metadata.get("version")
            if coordinate_version not in (None, STAGE_COORDINATE_VERSION):
                raise ValueError(
                    "Unsupported processed stage-coordinate version; recreate with process"
                )
            placement_positions = coordinate_metadata.get(
                "placement_stage_positions_zxy_um", collection.stage_positions_zxy
            )
            stage_positions = [
                position
                for _ in range(collection_shape[0])
                for position in placement_positions
            ]
            stage_origins = stage_positions_to_image_coordinates(
                stage_positions,
                reverse_y=self.reverse_stage_y,
                reverse_z=self.reverse_stage_z,
                opm_angle_deg=float(self.acquisition.angle_deg),
            )
            local_origins = np.asarray(collection.spatial_origins_zyx_um)
            if coordinate_version is None:
                if (
                    "stage" in self.acquisition.mode.lower()
                    and not self.acquisition.scan_axis_reversed
                ):
                    raise ValueError(
                        "Legacy negative stage scans used a different pixel orientation; recreate with process"
                    )
                # Legacy deskew pixels already have the correct orientation;
                # their local NGFF translations omitted the reversed-scan anchor.
                local_origins = (
                    local_origins
                    + deskewed_stage_scan_offsets(self.acquisition)[
                        : len(local_origins)
                    ]
                )
            image_origins = np.tile(local_origins, (collection_shape[0], 1))
            self._tile_positions = [
                tuple(position) for position in stage_origins + image_origins
            ]
            selected_positions: tuple[int, ...] = tuple(range(collection_shape[1]))
            if roi_selection is not None:
                selected_positions = roi_selection.position_indices
                if not selected_positions:
                    raise ValueError(
                        "The ROI does not intersect any processed positions"
                    )
                self.position_arrays = tuple(
                    self.position_arrays[index] for index in selected_positions
                )
                self._tile_positions = [
                    roi_selection.registered_tile_origin_zyx_um(time_index, index)
                    for time_index in range(int(collection_shape[0]))
                    for index in selected_positions
                ]
                self._reuse_registered_roi_placements = True
            else:
                self._reuse_registered_roi_placements = False
            self._source_position_indices = selected_positions
            (
                self.time_dim,
                _original_position_dim,
                self.channels,
                self.z_dim,
                self.y_dim,
                self.x_dim,
            ) = collection_shape
            self.position_dim = len(self._source_position_indices)
            common_shape = (
                int(self.z_dim),
                int(self.y_dim),
                int(self.x_dim),
            )
            self._tile_shapes = [common_shape] * len(self._tile_positions)
            self._tiles_by_time = tuple(
                tuple(
                    range(
                        time_index * int(self.position_dim),
                        (time_index + 1) * int(self.position_dim),
                    )
                )
                for time_index in range(int(self.time_dim))
            )
            self._tile_time_indices = [
                time_index
                for time_index in range(int(self.time_dim))
                for _ in range(int(self.position_dim))
            ]
            self._tile_source_position_indices = [
                position_index
                for _ in range(int(self.time_dim))
                for position_index in self._source_position_indices
            ]

        self.downsample_factors = tuple(int(x) for x in downsample_factors)
        self.ssim_window = int(ssim_window)
        self.threshold = float(threshold)
        self.multiscale_factors = tuple(int(x) for x in multiscale_factors)
        if any(value < 1 for value in self.multiscale_factors):
            raise ValueError("multiscale_factors must contain positive integers")
        self.resolution_multiples: list[tuple[int, int, int]] = [
            tuple(r) if hasattr(r, "__len__") else (int(r), int(r), int(r))
            for r in resolution_multiples
        ]
        self._debug = bool(debug)
        self._blend_pixels = tuple(int(x) for x in blend_pixels)
        self.channel_to_use = int(channel_to_use)
        self.normalize_depth_intensity = bool(normalize_depth_intensity)
        self._depth_histogram_maps: dict[
            tuple[int, int], np.ndarray | tuple[np.ndarray, np.ndarray]
        ] = {}
        self._tile_depth_indices = stage_z_level_indices(
            self.acquisition.stage_positions_zxy
        )[np.asarray(self._tile_source_position_indices)]
        self._depth_intensity_report = None

        if multiscale_downsample not in ("stride", "block_mean"):
            raise ValueError('multiscale_downsample must be "stride" or "block_mean".')
        self.multiscale_downsample = multiscale_downsample
        if not 0.0 < fusion_ram_fraction <= 1.0:
            raise ValueError("fusion_ram_fraction must satisfy 0 < value <= 1")
        if max_in_flight_writes < 1:
            raise ValueError("max_in_flight_writes must be at least 1")
        self.fusion_ram_fraction = float(fusion_ram_fraction)
        self.max_in_flight_writes = int(max_in_flight_writes)
        if len(chunk_shape_yx) != 2 or any(value < 1 for value in chunk_shape_yx):
            raise ValueError("chunk_shape_yx must contain two positive values")
        if optimization_rel_threshold < 0 or optimization_abs_threshold < 0:
            raise ValueError("optimization thresholds must be nonnegative")
        self.chunk_y, self.chunk_x = (int(value) for value in chunk_shape_yx)
        self.optimization_rel_threshold = float(optimization_rel_threshold)
        self.optimization_abs_threshold = float(optimization_abs_threshold)
        self._automatic_registration_limits = max_registration_shift_zyx is None
        if registration_context_limit_zyx is not None and (
            len(registration_context_limit_zyx) != 3
            or any(value < 0 for value in registration_context_limit_zyx)
        ):
            raise ValueError(
                "registration_context_limit_zyx must contain three nonnegative values"
            )
        self._registration_context_limit_zyx = registration_context_limit_zyx
        if registration_retries < 0:
            raise ValueError("registration_retries must be nonnegative")
        self.registration_retries = int(registration_retries)
        self._registration_retry_count = 0
        self._rejected_registration_links = {}
        self._registration_pair_sampling = {}
        self._pair_registration_limits = {}
        self._is_2d = all(shape[0] == 1 for shape in self._tile_shapes)
        if self._automatic_registration_limits:
            for tile_indices in self._tiles_by_time:
                local_limits = _infer_registration_limits(
                    [self._tile_positions[index] for index in tile_indices],
                    [self._tile_shapes[index] for index in tile_indices],
                    self._pixel_size,
                    self.downsample_factors,
                    self.acquisition.angle_deg,
                    is_2d=self._is_2d,
                    overlap_zyx_um=self.acquisition.registration_overlap_zyx_um,
                )
                if registration_context_limit_zyx is not None:
                    local_limits = {
                        pair: tuple(
                            min(value, ceiling)
                            for value, ceiling in zip(
                                limits, registration_context_limit_zyx, strict=True
                            )
                        )
                        for pair, limits in local_limits.items()
                    }
                self._pair_registration_limits.update(
                    {
                        (tile_indices[left], tile_indices[right]): limits
                        for (left, right), limits in local_limits.items()
                    }
                )
            max_registration_shift_zyx = tuple(
                max(
                    (
                        limits[axis]
                        for limits in self._pair_registration_limits.values()
                    ),
                    default=0,
                )
                for axis in range(3)
            )
            print(
                "Automatic registration limits: recorded overlap and per-pair geometry; "
                f"maximum ZYX corrections {max_registration_shift_zyx} pixels."
            )
        if len(max_registration_shift_zyx) != 3 or any(
            value < 0 for value in max_registration_shift_zyx
        ):
            raise ValueError(
                "max_registration_shift_zyx must contain three nonnegative values"
            )
        self.max_registration_shift_zyx = tuple(
            int(value)
            if registration_context_limit_zyx is None
            else min(int(value), registration_context_limit_zyx[axis])
            for axis, value in enumerate(max_registration_shift_zyx)
        )
        self._initial_registration_shift_zyx = self.max_registration_shift_zyx
        self._initial_pair_registration_limits = self._pair_registration_limits.copy()
        if self._variable_roi_tiles:
            self._tile_support_zy = [
                self._build_deskew_support_mask(record)
                for record in self._roi_tile_records
            ]
        else:
            self._deskew_support_zy = self._build_deskew_support_mask()
            self._tile_support_zy = [self._deskew_support_zy] * len(self._tile_shapes)
        if not 0 <= self.channel_to_use < int(self.channels):
            raise ValueError(
                "channel_to_use must be between 0 and "
                f"{int(self.channels) - 1}; got {self.channel_to_use}"
            )

        self._tile_profiles = [
            (
                self._make_1d_profile(shape[0], self._blend_pixels[0]),
                self._make_1d_profile(shape[1], self._blend_pixels[1]),
                self._make_1d_profile(shape[2], self._blend_pixels[2]),
            )
            for shape in self._tile_shapes
        ]
        # Camera-X padding is absent detector support, not a dark measurement.
        for index, (_z_profile, _y_profile, x_profile) in enumerate(
            self._tile_profiles
        ):
            if self._variable_roi_tiles:
                record = self._roi_tile_records[index]
                valid_x = int(record["skewed_shape_syx"][2]) - int(
                    record["deskew_crop_yx"][2]
                )
            else:
                valid_x = int(self.acquisition.index_sizes["x"])
            x_profile[max(0, valid_x) :] = 0
        self.z_profile, self.y_profile, self.x_profile = self._tile_profiles[0]
        self._tile_channel_nonzero: dict[tuple[int, int], bool] = {}
        self._load_zero_channel_metadata()

        self.pairwise_metrics: dict[tuple[int, int], tuple[int, int, int, float]] = {}
        self._roi_global_pairs = self._registered_roi_pairs()
        self.inherited_pairs: dict[tuple[int, int], str] = {}
        self.global_offsets: np.ndarray | None = None

        self.offset_um: tuple[float, float, float] | None = None
        self.unpadded_shape: tuple[int, int, int] | None = None
        self.padded_shape: tuple[int, int, int] | None = None

        self.fused_ts: ts.TensorStore | None = None
        self.write_block_shape: list[int] | None = None

    def _registered_roi_pairs(self) -> dict[tuple[int, int], str]:
        """Identify cropped overlaps with verified relative placement in the parent.

        Returns
        -------
        dict
            ROI tile pairs with a saved parent link or a path through other tiles.
            Stage-only previews and separate parent components confer no links.
        """
        if not self._variable_roi_tiles or self.roi_selection is None:
            return {}
        from yaozarrs import open_group

        from opm_processing.dataio.roi import projection_tile_footprints

        roi = self.roi_selection
        source = resolve_store_path(
            roi.source_path, self.root.parent, prefer_local=True
        )
        if not source.name.endswith("_max_z_fused.ome.zarr") or not source.is_dir():
            return {}
        projection = open_group(source).attrs.get("opm_processing_projection", {})
        if projection.get("placement") == "stage":
            return {}
        path = image_processing_state_path(source, self.acquisition_name)
        if not path.is_file():
            return {}
        state = ProcessingState.read(path)
        if state.source_path() != self.root or not any(
            record.get("max_projection_path")
            and (path.parent / record["max_projection_path"]).resolve() == source
            for record in state.document["registration"].values()
        ):
            return {}
        processed = state.registered_output_for_max_projection(source)
        parent = state.registration(processed)
        metrics = parent["pairwise_metrics"]
        if not metrics or state.roi_series(processed):
            return {}
        if self._count_invalid_pairwise_metrics(metrics):
            raise ValueError("Invalid full registration metrics for ROI placement")
        footprints = projection_tile_footprints(source)
        indices = {
            (tile["time_index"], tile["position_index"]): i
            for i, tile in enumerate(footprints)
        }
        saved = {(t["time_index"], t["position_index"]): t for t in roi.tile_footprints}
        links = {tuple(map(int, key.split(","))) for key in metrics}
        pairs = {}
        for time, tiles in enumerate(self._tiles_by_time):
            if len(tiles) < 2:
                continue
            components = _connected_tile_components(
                [i for (t, _), i in indices.items() if t == time], links
            )
            group = {i: k for k, members in enumerate(components) for i in members}
            mapped = {}
            for i in tiles:
                key = (time, self._tile_source_position_indices[i])
                if key not in indices or footprints[indices[key]] != saved.get(key):
                    raise ValueError(
                        "Saved ROI footprints differ from the full registration"
                    )
                if (
                    list(self._tile_positions[i])
                    != self._roi_tile_records[i]["origin_zyx_um"]
                ):
                    raise ValueError("ROI tile origin differs from its recorded crop")
                mapped[i] = indices[key]
            overlaps = _select_registration_pairs(
                [self._tile_positions[i] for i in tiles],
                [self._tile_shapes[i] for i in tiles],
                self._pixel_size,
                is_2d=self._is_2d,
            )
            for left, right in overlaps:
                i, j = tiles[left], tiles[right]
                a, b = mapped[i], mapped[j]
                if group[a] == group[b]:
                    pairs[i, j] = (
                        "direct" if (min(a, b), max(a, b)) in links else "indirect"
                    )
        return pairs

    @property
    def debug(self) -> bool:
        """Get the debug flag.

        Returns
        -------
        debug : bool
            True if debug logging is enabled.
        """
        return self._debug

    @debug.setter
    def debug(self, flag: bool) -> None:
        """Set the debug flag.

        Parameters
        ----------
        flag : bool
            True to enable debug logging.

        Returns
        -------
        None
        """
        self._debug = bool(flag)

    def _build_deskew_support_mask(
        self, roi_record: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Generate full-tile or cropped-ROI coverage without reading image pixels.

        Parameters
        ----------
        roi_record : dict[str, Any] or None
            Recorded source dimensions and output crop bounds for one ROI tile.
            None uses the full processed acquisition geometry.

        Returns
        -------
        np.ndarray
            Float32 ZY fractions of valid samples in each averaged Z bin.
            Zero denotes padding; one denotes complete interpolation coverage.
        """
        if self.acquisition.is_2d:
            # Projection processing does not deskew or pad its image plane.
            return np.ones((1, int(self.y_dim)), dtype=np.float32)
        raw_sizes = self.acquisition.index_sizes
        raw_scan_count = int(raw_sizes["z"])
        raw_camera_y = int(raw_sizes["y"])
        scan_count = (
            raw_scan_count
            - int(
                self.acquisition.excess_scan_start_positions
                or self.acquisition.excess_scan_positions
            )
            - int(self.acquisition.excess_scan_end_positions)
        )

        angle_deg = float(self.acquisition.angle_deg)
        scan_step_um = float(self.acquisition.scan_axis_step_um)
        raw_pixel_size_um = float(self.acquisition.pixel_size_um)
        run = self.processing_state.run(self.data)
        reconstruction = run.get("reconstruction")
        if reconstruction is not None:
            scan_count, raw_camera_y, _ = map(int, reconstruction["shape_syx"])
            scan_step_um = float(reconstruction["scan_axis_step_um"])
        if roi_record is not None:
            scan_count, raw_camera_y, _ = map(int, roi_record["skewed_shape_syx"])
            scan_step_um = float(self.acquisition.scan_axis_step_um)
            if "reconstruction_shape_syx" in roi_record:
                scan_count, raw_camera_y, _ = map(
                    int, roi_record["reconstruction_shape_syx"]
                )
                scan_step_um = float(reconstruction["scan_axis_step_um"])
        z_downsample = round(float(self._pixel_size[0]) / raw_pixel_size_um)

        source_shape = (scan_count, raw_camera_y, 1)
        shape, *_ = deskew_shape_estimator(
            source_shape,
            angle_deg,
            scan_step_um,
            raw_pixel_size_um,
            crop_after_deskew=False,
            divisible_by=1 if roi_record is None else 4,
            downsample_factor=z_downsample,
        )
        support = deskew_coverage(
            source_shape,
            shape,
            angle_deg,
            scan_step_um,
            raw_pixel_size_um,
            downsample_factor=z_downsample,
        )
        configuration = run.get("configuration", {})
        if roi_record is not None:
            crop_y0, crop_y1 = map(int, roi_record["deskew_crop_yx"][:2])
            support = support[:, crop_y0:crop_y1]
        elif configuration.get("crop_after_deskew", False):
            crop_y = int(np.ceil(raw_camera_y * np.cos(np.deg2rad(angle_deg))))
            support = support[:, crop_y:-crop_y]
        if roi_record is not None:
            return np.ascontiguousarray(support)
        padded_support = np.zeros(
            (int(self.z_dim), int(self.y_dim)),
            dtype=np.float32,
        )
        padded_support[:, : support.shape[1]] = support
        return padded_support

    def _load_zero_channel_metadata(self) -> None:
        """Load completed and zero-channel decisions from processing state."""
        completed = self.processing_state.completed_tiles(self.data)
        expected = set(
            zip(
                self._tile_time_indices,
                self._tile_source_position_indices,
                strict=False,
            )
        )
        missing = expected - completed
        if missing:
            raise ValueError(
                "Fusion input is incomplete; processing state is missing "
                f"{len(missing)} tile checkpoints"
            )
        zero_keys = self.processing_state.zero_channels(self.data)
        for tile_index, (time_index, position_index) in enumerate(
            zip(
                self._tile_time_indices,
                self._tile_source_position_indices,
                strict=False,
            )
        ):
            for channel_index in range(int(self.channels)):
                key = (int(time_index), int(position_index), channel_index)
                self._tile_channel_nonzero[(tile_index, channel_index)] = (
                    key not in zero_keys
                )
        zero_count = len(zero_keys)
        if zero_count:
            print(
                f"Excluding {zero_count} zero tile/channel volumes from fusion weights."
            )

    @staticmethod
    def _make_1d_profile(length: int, blend: int) -> np.ndarray:
        """Create a 1D feather profile with linear ramps at both ends.

        Parameters
        ----------
        length : int
            Axis length in voxels.
        blend : int
            Ramp width (voxels) at each end.

        Returns
        -------
        prof : numpy.ndarray
            Float32 array of shape (length,). Values are in (0, 1] with
            pixel-centered ramped edges; for very small `length` (<= 2) or
            `blend` <= 0, returns ones.
        """
        length = int(length)
        blend = int(blend)

        if length <= 2 or blend <= 0:
            return np.ones(length, dtype=np.float32)

        blend = min(blend, length)
        prof = np.ones(length, dtype=np.float32)

        if blend >= length:
            indices = np.arange(length, dtype=np.float32)
            tent = np.minimum(indices + 1.0, length - indices)
            tent /= tent.max()
            return tent.astype(np.float32, copy=False)

        ramp = np.arange(1, blend + 1, dtype=np.float32) / np.float32(blend)
        prof[:blend] = ramp
        prof[-blend:] = ramp[::-1]
        return prof

    def _read_tile_volume(
        self,
        tile_idx: int,
        ch_sel: int | slice,
        z_slice: slice,
        y_slice: slice,
        x_slice: slice,
        dtype: Any = np.float32,
    ) -> np.ndarray:
        """Read a tile subvolume using a global flattened tile index.

        For time series:
            tile_idx = t_idx * position_dim + pos_idx

        Parameters
        ----------
        tile_idx : int
            Flattened tile index.
        ch_sel : int or slice
            Channel selection. If int, returns channel-first with singleton
            channel removed by TensorStore read. If slice, returns explicit C axis.
        z_slice : slice
            Z slice for 3D data. Ignored for 2D inputs except for normalization.
        y_slice : slice
            Y slice.
        x_slice : slice
            X slice.
        dtype : numpy dtype or None, default=numpy.float32
            Requested output dtype. ``None`` preserves the stored dtype.

        Returns
        -------
        arr : numpy.ndarray
            Float32 array in channel-first form:
            - 3D: (Z, Y, X) for int channel, or (C, Z, Y, X) for slice channels.
            - 2D: normalized to (C, 1, Y, X).
        """
        if self._variable_roi_tiles:
            t_idx = 0
            pos_idx = tile_idx
        else:
            n_pos = int(self.position_dim)
            t_idx = tile_idx // n_pos
            pos_idx = tile_idx % n_pos

        if self._is_2d:
            arr = (
                self.position_arrays[pos_idx][t_idx, ch_sel, 0, y_slice, x_slice]
                .read()
                .result()
            )
            arr = arr.reshape((-1, 1, *arr.shape[-2:]))
            return arr if dtype is None else arr.astype(dtype, copy=False)

        arr = (
            self.position_arrays[pos_idx][t_idx, ch_sel, z_slice, y_slice, x_slice]
            .read()
            .result()
        )
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def _read_registration_patch(
        self,
        tile_idx: int,
        channel_index: int,
        bounds_zyx: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    ) -> np.ndarray:
        """Read one overlap through TensorStore's shared native chunk cache.

        Parameters
        ----------
        tile_idx : int
            Index into the selected processed tile collection.
        channel_index : int
            Acquisition channel index.
        bounds_zyx : tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
            Half-open tile-local registration bounds in ZYX pixels.

        Returns
        -------
        np.ndarray
            Tile-local ZYX overlap patch with incomplete Z bins normalized by
            their metadata-derived interpolation coverage.
        """
        patch = self._read_tile_volume(
            tile_idx,
            channel_index,
            slice(*bounds_zyx[0]),
            slice(*bounds_zyx[1]),
            slice(*bounds_zyx[2]),
            dtype=None,
        )
        return self._normalize_coverage(
            patch,
            self._tile_support_zy[tile_idx][
                slice(*bounds_zyx[0]), slice(*bounds_zyx[1])
            ],
        )

    @staticmethod
    def register_and_score(
        g1: Any,
        g2: Any,
        win_size: int,
        max_shift: Sequence[float] | None = None,
        allow_bounded_peak: bool = True,
        registration_axis: int | None = None,
        support_masks: tuple[Any, Any] | None = None,
        shift_sampling: Sequence[int] | None = None,
    ) -> tuple[tuple[float, float, float], float]:
        """Register `g2` to `g1` and compute an SSIM score.

        Steps:
        1) retain original intensities for phase cross-correlation
        2) histogram-match g2 -> g1 for photometric SSIM scoring
        3) align g2 at that fractional estimate, excluding interpolation padding
        4) compute SSIM on common geometric support; thin depth overlaps
           without a complete 3D window use XY means of common valid planes

        Parameters
        ----------
        g1 : array-like
            Fixed patch (2D YX or 3D ZYX).
        g2 : array-like
            Moving patch (same shape as g1).
        win_size : int
            Maximum SSIM window size. Thin aligned overlaps use the largest
            odd window that fits, with at least three voxels per axis.
        max_shift : sequence[float] or None
            Maximum permitted shift in downsampled patch coordinates. Periodic
            equivalents of a phase peak are filtered by these limits and scored
            on common real-space support, independent of upstream unwrapping.
        allow_bounded_peak : bool, default=True
            Whether an out-of-range upstream result may be replaced by the
            strongest different in-range phase peak. Thin-Z overlaps disable
            this replacement but still resolve equivalents of the measured peak.
        registration_axis : int or None, default=None
            Axis normal to the physical tile boundary. When provided, an
            edge-based phase-correlation candidate is scored alongside the
            intensity candidate to suppress periodic crop-boundary bias.
        support_masks : tuple of array-like or None, default=None
            Fixed and moving geometric support masks at registration sampling.
            Exclude padding and partially supported downsampling blocks from SSIM
            windows. None treats both patches as fully supported.
        shift_sampling : sequence of int or None, default=None
            Full-resolution pixels per sampled axis. When provided, compare
            candidates on the full-resolution integer grid actually retained
            by fusion, rather than scoring a fractional shift and later rounding.

        Returns
        -------
        shift : tuple[float, float, float]
            Estimated shift in (dz, dy, dx). For 2D patches, dz is 0.
        score : float
            SSIM score after shifting g2.

        Raises
        ------
        RuntimeError
            If a required backend function is unavailable.
        """
        require_gpu_backend()
        arr1 = xp.asarray(g1, dtype=xp.float32)
        arr2 = xp.asarray(g2, dtype=xp.float32)
        masks = (
            None
            if support_masks is None
            else tuple(xp.asarray(mask, dtype=xp.float32) for mask in support_masks)
        )

        while arr1.ndim > 2 and arr1.shape[0] == 1:
            arr1 = arr1[0]
            arr2 = arr2[0]
            if masks is not None:
                masks = tuple(mask[0] for mask in masks)

        # Histogram matching can turn a blank patch into the reference's
        # brightest constant value. Reject it before changing its intensities.
        if arr1.size == 0 or arr2.size == 0:
            return (0.0, 0.0, 0.0), -math.inf
        ranges = [(float(xp.min(arr)), float(xp.max(arr))) for arr in (arr1, arr2)]
        # Constant patches contain no displacement information, including when
        # both have the same nonzero background. An SSIM of one is not a link.
        if any(low == high for low, high in ranges):
            return (0.0, 0.0, 0.0), -math.inf

        unmodified_moving = arr2
        arr2 = match_histograms(arr2, arr1)
        disambiguate = True
        if max_shift is not None:
            limits = xp.asarray(max_shift, dtype=xp.float32)
            disambiguate = not all(
                2.0 * float(limit) < float(length)
                for limit, length in zip(max_shift, arr1.shape, strict=False)
            )

        def measured_phase_shift(
            fixed: Any, moving: Any, *, resolve_alias: bool
        ) -> Any:
            """Discard the unresolved periodic shift returned after degeneracy."""
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "error",
                        message="Could not determine real-space shift for periodic shift",
                        category=UserWarning,
                    )
                    shift, _, _ = phase_cross_correlation(
                        fixed,
                        moving,
                        disambiguate=resolve_alias,
                        normalization="phase",
                        upsample_factor=10,
                        overlap_ratio=0.5,
                    )
            except UserWarning as error:
                if str(error).startswith(
                    "Could not determine real-space shift for periodic shift"
                ) and "disambiguation is degenerate" in str(error):
                    return None
                raise
            return xp.asarray(shift, dtype=xp.float32)

        def correlate(fixed: Any, moving: Any) -> Any:
            """Calculate phase correlation with the cuCIM CUDA backend.

            Parameters
            ----------
            fixed : Any
                Reference overlap patch used for pairwise registration.
            moving : Any
                Neighbor overlap patch to align with the reference.

            Returns
            -------
            Any
                Measured shift, or None for zero energy or unresolved aliases.
            """
            # An optional directional derivative may be all zero even when
            # the intensity images contain useful features in other directions.
            if not bool(xp.any(fixed)) or not bool(xp.any(moving)):
                return None
            # Disambiguation can move identical, textureless crops to an
            # equivalent peak. Preserve their zero correction.
            if bool(xp.array_equal(fixed, moving)):
                return xp.zeros(fixed.ndim, dtype=xp.float32)
            result = measured_phase_shift(fixed, moving, resolve_alias=disambiguate)
            if result is None:
                return None
            if (
                not disambiguate
                and max_shift is not None
                and bool(xp.any(xp.abs(result) >= limits * 0.5))
            ):
                result = measured_phase_shift(fixed, moving, resolve_alias=True)
            if result is not None and max_shift is not None:
                # Upstream real-space disambiguation can prefer a tiny strip
                # at the opposite image edge. Reconsider the same FFT peak's
                # equivalents using physical bounds and acquisition support.
                # This also applies to thin depth overlaps: unwrapping a peak
                # does not introduce a different, potentially ambiguous peak.
                aliases = _registration_phase_aliases(
                    result, fixed.shape, max_shift, shift_sampling
                )
                if aliases:
                    result = xp.asarray(aliases[0], dtype=xp.float32)
                    if len(aliases) > 1:
                        best_score = score_shift(result)
                        for alias in aliases[1:]:
                            candidate = xp.asarray(alias, dtype=xp.float32)
                            candidate_score = score_shift(candidate)
                            if candidate_score > best_score:
                                result, best_score = candidate, candidate_score
            return result

        def retained_shift(candidate: Any) -> Any:
            """Round candidate corrections onto the retained acquisition sampling.

            Parameters
            ----------
            candidate : array-like
                Registration displacement in reduced patch pixels.

            Returns
            -------
            array-like
                Correction snapped to the requested physical sampling.
            """
            if shift_sampling is not None:
                sampling = xp.asarray(shift_sampling, dtype=xp.float32)
                return xp.rint(candidate * sampling) / sampling
            return candidate

        shift_scores: dict[tuple[float, ...], float] = {}

        def score_shift(candidate: Any) -> float:
            """Score a sampled candidate on its valid overlapping detector support.

            Parameters
            ----------
            candidate : array-like
                Registration displacement in reduced patch pixels.

            Returns
            -------
            float
                Structural similarity at the retained correction.
            """
            candidate = retained_shift(candidate)
            key = tuple(float(value) for value in cp.asnumpy(candidate))
            if key not in shift_scores:
                shift_scores[key] = _registration_similarity(
                    arr1, arr2, candidate, win_size, masks, registration_axis
                )
            return shift_scores[key]

        # Nonlinear histogram matching can move fractional phase peaks. Keep
        # geometric estimation on the original data and match only for SSIM.
        shift_apply = correlate(arr1, unmodified_moving)
        if (
            shift_apply is not None
            and max_shift is not None
            and allow_bounded_peak
            and bool(xp.any(xp.abs(shift_apply) > limits))
        ):
            shift_apply = _bounded_phase_correlation_peak(
                arr1,
                unmodified_moving,
                max_shift,
            )

        score = -math.inf if shift_apply is None else score_shift(shift_apply)
        if registration_axis is not None:
            axis = int(registration_axis)
            if not 0 <= axis < arr1.ndim:
                raise ValueError("registration_axis is outside the patch rank")
            edge_shift = correlate(
                sobel_filter(arr1, axis=axis),
                sobel_filter(unmodified_moving, axis=axis),
            )
            edge_is_allowed = edge_shift is not None and (
                max_shift is None or not bool(xp.any(xp.abs(edge_shift) > limits))
            )
            if edge_is_allowed and not bool(
                shift_apply is not None
                and xp.all(retained_shift(edge_shift) == retained_shift(shift_apply))
            ):
                edge_score = score_shift(edge_shift)
                if edge_score > score:
                    shift_apply = edge_shift
                    score = edge_score

        if shift_apply is None:
            score = -math.inf

        if masks is not None and registration_axis is not None:
            if shift_apply is not None:
                # Nominal stage placement is also a physically valid candidate.
                # Do not manufacture a correction when a measured proposal
                # reduces agreement between already aligned supported samples.
                nominal = xp.zeros(arr1.ndim, dtype=xp.float32)
                nominal_score = score_shift(nominal)
                if nominal_score > score:
                    shift_apply, score = nominal, nominal_score

        if shift_apply is None:
            return (0.0, 0.0, 0.0), -math.inf

        if shift_sampling is not None:
            shift_apply = retained_shift(shift_apply)

        if arr1.ndim == 2 and len(shift_apply) == 2:
            shift_ret = xp.concatenate(
                (
                    xp.zeros(1, dtype=xp.float32),
                    shift_apply.astype(xp.float32, copy=False),
                )
            )
        else:
            shift_ret = shift_apply

        out_shift = cp.asnumpy(shift_ret)

        return tuple(float(s) for s in out_shift), float(score)

    def refine_tile_positions_with_cross_correlation(
        self,
        downsample_factors: tuple[int, int, int] | None = None,
        ssim_window: int | None = None,
        ch_idx: int = 0,
        threshold: float | None = None,
        *,
        pairs_to_register: set[tuple[int, int]] | None = None,
    ) -> None:
        """Register overlapping pairs, optionally replacing only selected measurements.

        Parameters
        ----------
        downsample_factors : tuple[int, int, int] or None, optional
            Per-axis block-reduce factors (z, y, x) for patch downsampling.
            If None, uses `self.downsample_factors`.
        ssim_window : int or None, optional
            SSIM window size. If None, uses `self.ssim_window`.
        ch_idx : int, default=0
            Channel index used to extract patches.
        threshold : float or None, optional
            SSIM acceptance threshold. If None, uses `self.threshold`.
        pairs_to_register : set of tuple of int or None
            Global tile-index pairs to remeasure. None starts a fresh full pass;
            a subset replaces only those pairs, preserving all other raw links,
            including links previously rejected by global optimization.

        Returns
        -------
        None
            Populates `self.pairwise_metrics` with keys (i, j) in global
            flattened tile index space and values (dz, dy, dx, score).

        Notes
        -----
        - Links never cross timepoints; i and j always belong to the same t.
        - For 2D data, dz is forced to 0 and overlap gating ignores z.
        """
        require_gpu_backend()
        df_in = (
            self.downsample_factors
            if downsample_factors is None
            else downsample_factors
        )
        sw = self.ssim_window if ssim_window is None else int(ssim_window)
        th = self.threshold if threshold is None else float(threshold)

        if pairs_to_register is None:
            self.pairwise_metrics.clear()
            self._rejected_registration_links = {}
            self._registration_pair_sampling = {}
        else:
            if not pairs_to_register:
                return
            # Remove old measurements before retrying: a failed retry must not
            # leave stale accepted or rejected data for the selected pair.
            for pair in pairs_to_register:
                self.pairwise_metrics.pop(pair, None)
                self._rejected_registration_links.pop(pair, None)
                self._registration_pair_sampling.pop(pair, None)
        selected_tiles = (
            None
            if pairs_to_register is None
            else {index for pair in pairs_to_register for index in pair}
        )

        def overlap_bounds_1d(
            offset: int,
            fixed_length: int,
            moving_length: int,
        ) -> tuple[tuple[int, int], tuple[int, int]]:
            """Return equal-length overlap bounds for two shifted intervals.

            Parameters
            ----------
            offset
                Moving origin relative to the fixed origin, in voxels.
            fixed_length
                Fixed tile length.
            moving_length
                Moving tile length.

            Returns
            -------
            tuple of tuple
                Fixed bounds followed by moving bounds.
            """
            fixed = (
                max(0, offset),
                min(fixed_length, offset + moving_length),
            )
            moving = (
                max(0, -offset),
                min(moving_length, fixed_length - offset),
            )
            return fixed, moving

        df_zyx_base = (int(df_in[0]), int(df_in[1]), int(df_in[2]))
        if int(self.z_dim) == 1:
            df_zyx_base = (1, df_zyx_base[1], df_zyx_base[2])
        available_host_bytes = int(psutil.virtual_memory().available)
        read_workers = min(4, max(1, self._max_workers))
        # Deconvolution and earlier pairs may have cached large FFT workspaces.
        fft_plan_cache = cp.fft.config.get_plan_cache()
        fft_plan_cache.clear()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        tile_groups = self._tiles_by_time
        all_tile_shapes = self._tile_shapes

        def register_pair(
            spec: tuple[Any, ...],
            patch_i: np.ndarray,
            patch_j: np.ndarray,
            max_shift: tuple[int, int, int],
        ) -> tuple[Sequence[float], float]:
            """Upload, downsample and measure one pair with local GPU arrays.

            Parameters
            ----------
            spec : tuple
                Pair geometry, sampling, and optional axial context.
            patch_i, patch_j : numpy.ndarray
                Full-resolution host overlaps read at the pair bounds.
            max_shift : tuple[int, int, int]
                Maximum full-resolution correction for this pair.

            Returns
            -------
            tuple
                Sampled ZYX correction and its structural similarity.
            """
            (
                _i_pos,
                _j_pos,
                i,
                j,
                bounds_i,
                bounds_j,
                df_zyx_eff,
                thin_z_overlap,
                registration_axis,
                _pair_bytes,
                context_z,
            ) = spec
            reduce_block = df_zyx_eff
            if self._is_2d:
                patch_i = np.asarray(patch_i)[0, 0]
                patch_j = np.asarray(patch_j)[0, 0]
                reduce_block = df_zyx_eff[1:]
            # Upload only this pair's overlaps. Let the full-resolution inputs
            # leave scope as soon as their GPU reductions finish.
            g1 = block_reduce(
                xp.asarray(patch_i), block_size=reduce_block, func=xp.mean
            )
            g2 = block_reduce(
                xp.asarray(patch_j), block_size=reduce_block, func=xp.mean
            )
            support_masks = []
            for tile, bounds in ((i, bounds_i), (j, bounds_j)):
                support = (
                    self._tile_support_zy[tile][slice(*bounds[0]), slice(*bounds[1])]
                    == 1
                )
                support = block_reduce(
                    xp.asarray(support),
                    block_size=df_zyx_eff[:2],
                    func=xp.min,
                )
                if self._is_2d:
                    support = support[0]
                support = xp.broadcast_to(support[..., None], g1.shape).copy()
                if (bounds[2][1] - bounds[2][0]) % df_zyx_eff[2]:
                    support[..., -1] = False
                support_masks.append(support)

            self._registration_pair_sampling[i, j] = df_zyx_eff
            if self._is_2d:
                max_shift_ds = (
                    max_shift[1] / df_zyx_eff[1],
                    max_shift[2] / df_zyx_eff[2],
                )
            else:
                max_shift_ds = tuple(
                    limit / factor
                    for limit, factor in zip(max_shift, df_zyx_eff, strict=False)
                )
            legacy_g1, legacy_g2 = g1, g2
            legacy_masks = tuple(support_masks)
            if context_z is not None:
                legacy_g1, legacy_g2 = _aligned_registration_views(
                    g1, g2, (context_z, 0, 0)
                )
                legacy_masks = _aligned_registration_views(
                    *legacy_masks, (context_z, 0, 0)
                )
            shift_ds, score = self.register_and_score(
                legacy_g1,
                legacy_g2,
                win_size=sw,
                max_shift=max_shift_ds,
                allow_bounded_peak=not thin_z_overlap,
                registration_axis=registration_axis,
                support_masks=legacy_masks,
                shift_sampling=(df_zyx_eff[1:] if self._is_2d else df_zyx_eff),
            )
            if context_z is not None:
                lateral_allowed = all(
                    abs(value) <= limit
                    for value, limit in zip(shift_ds[1:], max_shift_ds[1:], strict=True)
                )
                refined = (context_z + shift_ds[0], *shift_ds[1:])
                if lateral_allowed:
                    refined, score = _refine_depth_candidate(
                        g1,
                        g2,
                        tuple(support_masks),
                        context_z,
                        refined,
                        int(max_shift_ds[0]),
                        sw,
                    )
                if not lateral_allowed or score < th:
                    # A large depth error can leave too little matching
                    # anatomy in the nominal crop to seed XY reliably.
                    # Try the same phase estimator on the wider context.
                    context_seed, _ = self.register_and_score(
                        g1,
                        g2,
                        win_size=sw,
                        # Contextual Z includes the nominal slab
                        # displacement. Lateral limits remain correction
                        # limits and must also guide periodic unwrapping.
                        max_shift=(
                            g1.shape[0] - 1,
                            *max_shift_ds[1:],
                        ),
                        allow_bounded_peak=False,
                        registration_axis=0,
                        support_masks=tuple(support_masks),
                        shift_sampling=df_zyx_eff,
                    )
                    if all(
                        abs(value) <= limit
                        for value, limit in zip(
                            context_seed[1:], max_shift_ds[1:], strict=True
                        )
                    ):
                        alternative, alternative_score = _refine_depth_candidate(
                            g1,
                            g2,
                            tuple(support_masks),
                            context_z,
                            context_seed,
                            int(max_shift_ds[0]),
                            sw,
                        )
                        if math.isfinite(alternative_score) and (
                            not lateral_allowed or alternative_score > score
                        ):
                            refined, score = alternative, alternative_score
                refined = cp.asnumpy(refined)
                refined = np.asarray(refined, dtype=np.float64)
                refined[0] -= context_z
                shift_ds = refined
            return shift_ds, score

        with ThreadPoolExecutor(max_workers=read_workers) as executor:
            for t, tile_indices in enumerate(tile_groups):
                if selected_tiles is not None and selected_tiles.isdisjoint(
                    tile_indices
                ):
                    continue
                positions = [self._tile_positions[index] for index in tile_indices]
                tile_shapes = [all_tile_shapes[index] for index in tile_indices]
                registration_pairs = _select_registration_pairs(
                    positions,
                    tile_shapes,
                    self._pixel_size,
                    is_2d=self._is_2d,
                )
                nearest_registration_pairs = set(
                    _select_nearest_registration_pairs(
                        positions,
                        tile_shapes,
                        self._pixel_size,
                        registration_pairs,
                        is_2d=self._is_2d,
                    )
                )
                candidates: dict[
                    tuple[int, int],
                    tuple[int, int, int, float],
                ] = {}
                candidate_scores: dict[tuple[int, int], float] = {}
                rejected_links = []
                pair_specs = []
                input_itemsize = int(
                    np.dtype(self.position_arrays[0].dtype.numpy_dtype).itemsize
                )
                for i_pos, j_pos in registration_pairs:
                    i = tile_indices[i_pos]
                    j = tile_indices[j_pos]
                    if (
                        pairs_to_register is not None
                        and (i, j) not in pairs_to_register
                    ):
                        continue
                    if (
                        not self._tile_channel_nonzero[(i, ch_idx)]
                        or not self._tile_channel_nonzero[(j, ch_idx)]
                    ):
                        continue

                    phys = np.array(self._tile_positions[j]) - np.array(
                        self._tile_positions[i]
                    )
                    vox_off = np.round(phys / np.array(self._pixel_size)).astype(int)

                    dz = int(vox_off[0])
                    dy = int(vox_off[1])
                    dx = int(vox_off[2])

                    if self._is_2d:
                        dz = 0

                    shape_i = all_tile_shapes[i]
                    shape_j = all_tile_shapes[j]
                    paired_bounds = [
                        overlap_bounds_1d(offset, int(length_i), int(length_j))
                        for offset, length_i, length_j in zip(
                            (dz, dy, dx), shape_i, shape_j, strict=False
                        )
                    ]
                    bounds_i = [bounds[0] for bounds in paired_bounds]
                    bounds_j = [bounds[1] for bounds in paired_bounds]
                    if any(hi <= lo for lo, hi in bounds_i):
                        continue
                    overlap_shape = tuple(hi - lo for lo, hi in bounds_i)
                    active_shape = overlap_shape[1:] if self._is_2d else overlap_shape
                    if min(active_shape) < 3:
                        continue
                    df_zyx_eff = list(
                        _registration_sampling(
                            overlap_shape, df_zyx_base, sw, self._is_2d
                        )
                    )
                    thin_z_overlap = (
                        not self._is_2d and overlap_shape[0] // df_zyx_base[0] < sw
                    )
                    if thin_z_overlap and sw > 1:
                        maximum_z_factor = max(
                            1,
                            overlap_shape[0] // sw,
                        )
                        df_zyx_eff[0] = min(
                            df_zyx_eff[0],
                            maximum_z_factor,
                        )
                    separation = np.abs(vox_off).astype(np.float64) / np.maximum(
                        np.asarray(shape_i, dtype=np.float64),
                        np.asarray(shape_j, dtype=np.float64),
                    )
                    if self._is_2d:
                        separation[0] = -math.inf
                    boundary_axis = int(np.argmax(separation))
                    registration_axis = (
                        None
                        if thin_z_overlap
                        else boundary_axis - 1
                        if self._is_2d
                        else boundary_axis
                    )
                    context_z = None
                    if not self._is_2d and boundary_axis == 0:
                        max_z = self._pair_registration_limits.get(
                            (i, j),
                            self._initial_registration_shift_zyx,
                        )[0]
                        if max_z > 0:
                            max_z += 2
                            bounds_i[0] = (
                                max(0, bounds_i[0][0] - max_z),
                                min(shape_i[0], bounds_i[0][1] + max_z),
                            )
                            bounds_j[0] = (
                                max(0, bounds_j[0][0] - max_z),
                                min(shape_j[0], bounds_j[0][1] + max_z),
                            )
                            # Keep a common array extent, including variable ROI tiles.
                            length = min(
                                bounds_i[0][1] - bounds_i[0][0],
                                bounds_j[0][1] - bounds_j[0][0],
                            )
                            bounds_i[0] = (bounds_i[0][0], bounds_i[0][0] + length)
                            bounds_j[0] = (bounds_j[0][0], bounds_j[0][0] + length)
                            context_z = dz + bounds_j[0][0] - bounds_i[0][0]
                            df_zyx_eff[0] = 1
                    # Cropping can make a diagonal neighbor appear closer than
                    # the tile directly above. Contextual ROI depth pairs use
                    # native Z sampling. Count only the nominal overlap, never
                    # the extra search context, when checking window support.
                    if (
                        thin_z_overlap
                        and (i_pos, j_pos) not in nearest_registration_pairs
                        and not (
                            self._variable_roi_tiles
                            and context_z is not None
                            and overlap_shape[0] >= sw
                        )
                    ):
                        continue
                    df_zyx_eff_tuple = tuple(df_zyx_eff)
                    pair_specs.append(
                        (
                            i_pos,
                            j_pos,
                            i,
                            j,
                            tuple(bounds_i),
                            tuple(bounds_j),
                            df_zyx_eff_tuple,
                            thin_z_overlap,
                            registration_axis,
                            (
                                2
                                * math.prod(hi - lo for lo, hi in bounds_i)
                                * input_itemsize
                            ),
                            context_z,
                        )
                    )

                read_ahead_budget = min(
                    4 * 1024**3,
                    max(1, int(available_host_bytes * 0.1)),
                )
                read_ahead_pairs = 2 if read_workers > 1 else 1
                pending_reads: deque[
                    tuple[
                        tuple[Any, ...],
                        Future[np.ndarray],
                        Future[np.ndarray],
                    ]
                ] = deque()
                spec_iterator = iter(pair_specs)
                deferred_spec: tuple[Any, ...] | None = None
                pending_read_bytes = 0

                def fill_read_ahead() -> None:
                    """Schedule overlap reads until the bounded prefetch queue is full.

                    The queue is consumed completely before the timepoint loop advances.
                    """
                    nonlocal deferred_spec, pending_read_bytes
                    while len(pending_reads) < read_ahead_pairs:  # noqa: B023
                        if deferred_spec is not None:
                            spec = deferred_spec
                            deferred_spec = None
                        else:
                            try:
                                spec = next(spec_iterator)  # noqa: B023
                            except StopIteration:
                                return
                        _, _, i, j, bounds_i, bounds_j, _, _, _, pair_bytes, _ = spec
                        if (
                            pending_reads  # noqa: B023
                            and pending_read_bytes + pair_bytes > read_ahead_budget  # noqa: B023
                        ):
                            deferred_spec = spec
                            return
                        pending_reads.append(  # noqa: B023
                            (
                                spec,
                                executor.submit(
                                    self._read_registration_patch,
                                    i,
                                    ch_idx,
                                    bounds_i,
                                ),
                                executor.submit(
                                    self._read_registration_patch,
                                    j,
                                    ch_idx,
                                    bounds_j,
                                ),
                            )
                        )
                        pending_read_bytes += int(pair_bytes)

                fill_read_ahead()
                progress = tqdm(
                    total=len(pair_specs),
                    desc=f"register pairs t={t + 1}/{int(self.time_dim)}",
                    leave=False,
                    unit="pair",
                )
                while pending_reads:
                    (
                        spec,
                        future_i,
                        future_j,
                    ) = pending_reads.popleft()
                    (
                        i_pos,
                        j_pos,
                        i,
                        j,
                        bounds_i,
                        bounds_j,
                        df_zyx_eff,
                        thin_z_overlap,
                        registration_axis,
                        pair_bytes,
                        context_z,
                    ) = spec
                    patch_i = future_i.result()
                    patch_j = future_j.result()

                    max_shift = self._pair_registration_limits.get(
                        (i, j), self._initial_registration_shift_zyx
                    )
                    try:
                        shift_ds, score = register_pair(
                            spec, patch_i, patch_j, max_shift
                        )
                    finally:
                        # Pair arrays have left scope before releasing FFT plans
                        # and allocator scratch, including failed measurements.
                        fft_plan_cache.clear()
                        cp.get_default_memory_pool().free_all_blocks()
                        cp.get_default_pinned_memory_pool().free_all_blocks()
                    progress.update()
                    shift_ds_array = np.asarray(shift_ds, dtype=np.float64)
                    if not math.isfinite(score) or not np.all(
                        np.isfinite(shift_ds_array)
                    ):
                        pending_read_bytes -= int(pair_bytes)
                        fill_read_ahead()
                        continue
                    coarse_shift = np.rint(
                        shift_ds_array * np.asarray(df_zyx_eff, dtype=np.float64)
                    ).astype(np.int64)

                    score = float(max(score, 1e-6))
                    dz_s, dy_s, dx_s = (int(value) for value in coarse_shift)

                    if (
                        abs(dz_s) > max_shift[0]
                        or abs(dy_s) > max_shift[1]
                        or abs(dx_s) > max_shift[2]
                    ):
                        self._rejected_registration_links[i, j] = (
                            (dz_s, dy_s, dx_s),
                            max_shift,
                            score,
                        )
                        rejected_links.append(
                            (i, j, (dz_s, dy_s, dx_s), max_shift, score)
                        )
                        if self._debug:
                            print(
                                "Dropping link (%d, %d) shift=%s exceeds max=%s",
                                i,
                                j,
                                (dz_s, dy_s, dx_s),
                                max_shift,
                            )
                        pending_read_bytes -= int(pair_bytes)
                        fill_read_ahead()
                        continue

                    candidates[(i_pos, j_pos)] = (
                        dz_s,
                        dy_s,
                        dx_s,
                        round(score, 3),
                    )
                    candidate_scores[(i_pos, j_pos)] = score
                    pending_read_bytes -= int(pair_bytes)
                    fill_read_ahead()
                progress.close()
                for message in _registration_rejection_messages(
                    t, self.max_registration_shift_zyx, th, rejected_links
                ):
                    print(message)
                if self._debug:
                    print(
                        "Registration source cache: TensorStore native LRU, "
                        f"{self._source_cache_bytes / 1024**3:.2f} GiB limit"
                    )

                selected = {
                    pair
                    for pair in candidates
                    if th == 0.0 or candidate_scores[pair] >= th
                }

                self.pairwise_metrics.update(
                    {
                        (tile_indices[left], tile_indices[right]): candidates[
                            (left, right)
                        ]
                        for left, right in sorted(selected)
                    }
                )

    @staticmethod
    def _solve_global(
        links: list[dict[str, Any]],
        n_tiles: int,
        fixed_indices: list[int],
    ) -> np.ndarray:
        """Solve dense least-squares shifts per-axis with fixed tile constraints.

        Parameters
        ----------
        links : list[dict[str, Any]]
            List of link dicts, each with:
            - i : int, source tile index (local within timepoint)
            - j : int, destination tile index (local within timepoint)
            - t : numpy.ndarray, shape (3,), measured shift (dz, dy, dx)
            - w : float, weight
        n_tiles : int
            Number of tiles in the local timepoint graph.
        fixed_indices : list[int]
            Indices constrained to zero shift (anchors).

        Returns
        -------
        shifts : numpy.ndarray
            Array of shape (n_tiles, 3) containing optimized shifts (dz, dy, dx).
        """
        shifts = np.zeros((n_tiles, 3), dtype=np.float64)
        for axis in range(3):
            m = len(links) + len(fixed_indices)
            a = np.zeros((m, n_tiles), dtype=np.float64)
            b = np.zeros(m, dtype=np.float64)

            row = 0
            for link in links:
                i = int(link["i"])
                j = int(link["j"])
                t = float(link["t"][axis])
                w = float(link["w"]) / float(link.get("sampling", (1, 1, 1))[axis])
                a[row, j] = w
                a[row, i] = -w
                b[row] = w * t
                row += 1

            for idx in fixed_indices:
                a[row, idx] = 1.0
                b[row] = 0.0
                row += 1

            sol, *_ = np.linalg.lstsq(a, b, rcond=None)
            shifts[:, axis] = sol

        return shifts

    def _two_round_opt(
        self,
        links: list[dict[str, Any]],
        n_tiles: int,
        fixed_indices: list[int],
        rel_thresh: float,
        abs_thresh: float,
        iterative: bool,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Reject inconsistent cycle edges without disconnecting registered tiles.

        Parameters
        ----------
        links : list[dict[str, Any]]
            Link list as in `_solve_global`.
        n_tiles : int
            Number of tiles in local graph.
        fixed_indices : list[int]
            Anchor indices constrained to zero.
        rel_thresh : float
            Relative threshold multiplier against median residual.
        abs_thresh : float
            Absolute residual threshold in effective registration sampling bins.
        iterative : bool
            If True, repeats outlier rejection until convergence.

        Returns
        -------
        tuple
            Optimized shifts and the registration links retained by the solve.
        """
        shifts = self._solve_global(links, n_tiles, fixed_indices)

        def residuals(ls: list[dict[str, Any]], sh: np.ndarray) -> np.ndarray:
            """Calculate Euclidean residuals for registration links.

            Parameters
            ----------
            ls : list[dict[str, Any]]
                Pairwise links containing tile indices, translations, and sampling.
            sh : np.ndarray
                Current per-tile ZYX corrections in pixels.

            Returns
            -------
            np.ndarray
                Per-link residual lengths in registration sampling units.
            """
            return np.array(
                [
                    np.linalg.norm(
                        (sh[link["j"]] - sh[link["i"]] - link["t"])
                        / np.asarray(link.get("sampling", (1, 1, 1)))
                    )
                    for link in ls
                ],
                dtype=np.float64,
            )

        work = links.copy()
        res = residuals(work, shifts)
        if len(res) == 0:
            return shifts, work
        cutoff = max(abs_thresh, rel_thresh * float(np.median(res)))
        outliers = set(np.where(res > cutoff)[0])

        def can_remove(index: int) -> bool:
            # A bridge is the sole measured placement between its two groups.
            # Reject only redundant cycle edges, keeping every group anchored.
            """Check whether rejecting one registration link preserves connectivity.

            Parameters
            ----------
            index : int
                Tile or registration-link index used by this calculation.

            Returns
            -------
            bool
                True when removing the link preserves its tile component.
            """
            source, target = work[index]["i"], work[index]["j"]
            return any(
                source in component and target in component
                for component in _connected_tile_components(
                    range(n_tiles),
                    (
                        (link["i"], link["j"])
                        for edge_index, link in enumerate(work)
                        if edge_index != index
                    ),
                )
            )

        while outliers:
            removable = next(
                (
                    index
                    for index in sorted(
                        outliers, key=lambda index: res[index], reverse=True
                    )
                    if can_remove(index)
                ),
                None,
            )
            if removable is None:
                break
            work.pop(removable)
            # Refit after every rejection. Bulk removal can discard all
            # parallel depth links whose residuals came from the same cycle.
            shifts = self._solve_global(work, n_tiles, fixed_indices)
            if iterative:
                res = residuals(work, shifts)
                cutoff = max(abs_thresh, rel_thresh * float(np.median(res)))
                outliers = set(np.where(res > cutoff)[0])
            else:
                res = np.delete(res, removable)
                outliers = {
                    index - (index > removable)
                    for index in outliers
                    if index != removable
                }

        return shifts, work

    def optimize_shifts(
        self,
        method: str = "TWO_ROUND_ITERATIVE",
        rel_thresh: float = 0.5,
        abs_thresh: float = 1.5,
    ) -> None:
        """Optimize shifts per connected image-link component and timepoint.

        Parameters
        ----------
        method : str, default="TWO_ROUND_ITERATIVE"
            Optimization method. Supported values:
            - "ONE_ROUND"
            - "TWO_ROUND"
            - "TWO_ROUND_ITERATIVE"
        rel_thresh : float, default=0.5
            Relative outlier cutoff (multiplier of median residual).
        abs_thresh : float, default=1.5
            Absolute outlier cutoff in effective registration sampling bins.

        Returns
        -------
        None
            Populates ``self.global_offsets`` with one ZYX correction per tile.

        Notes
        -----
        - Isolated tiles retain their nominal stage placement.
        - Each connected component is anchored at one zero correction, preserving
          the stage-derived placement between components.
        """
        n_tiles_total = len(self._tile_positions)

        self.global_offsets = np.zeros((n_tiles_total, 3), dtype=np.float64)
        self.optimized_pairwise_metrics = {}
        self.inherited_pairs = {}
        if not self.pairwise_metrics and not self._roi_global_pairs:
            return

        def pair_sampling(i: int, j: int) -> tuple[int, int, int]:
            """Read effective registration sampling for a tile pair.

            Parameters
            ----------
            i
                First tile index in the registration pair.
            j
                Second tile index in the registration pair.

            Returns
            -------
            array or scalar
                Effective per-axis sampling of the registration pair.
            """
            offset = np.rint(
                (np.asarray(self._tile_positions[j]) - self._tile_positions[i])
                / self._pixel_size
            ).astype(int)
            overlap = tuple(
                min(length_i, delta + length_j) - max(0, delta)
                for delta, length_i, length_j in zip(
                    offset, self._tile_shapes[i], self._tile_shapes[j], strict=False
                )
            )
            sampling = _registration_sampling(
                overlap, self.downsample_factors, self.ssim_window, self._is_2d
            )
            separation = np.abs(offset) / np.minimum(
                self._tile_shapes[i], self._tile_shapes[j]
            )
            limit = self._pair_registration_limits.get(
                (i, j), self.max_registration_shift_zyx
            )[0]
            if not self._is_2d and int(np.argmax(separation)) == 0 and limit > 0:
                return (1, *sampling[1:])
            return sampling

        links_all: list[dict[str, Any]] = [
            {
                "i": int(i),
                "j": int(j),
                "t": np.array(v[:3], dtype=np.float64),
                "w": float(np.sqrt(v[3])),
                "sampling": pair_sampling(i, j),
            }
            for (i, j), v in self.pairwise_metrics.items()
        ]

        is_iterative = method.endswith("ITERATIVE")
        if method == "ONE_ROUND":
            mode = "ONE_ROUND"
        elif method.startswith("TWO_ROUND"):
            mode = "TWO_ROUND"
        else:
            raise ValueError(f"Unknown method {method!r}")

        for tile_indices in self._tiles_by_time:
            n_pos = len(tile_indices)
            global_to_local = {
                tile_index: local_index
                for local_index, tile_index in enumerate(tile_indices)
            }

            local_links: list[dict[str, Any]] = []
            for link in links_all:
                i = int(link["i"])
                j = int(link["j"])
                if i in global_to_local and j in global_to_local:
                    local_links.append(
                        {
                            "i": global_to_local[i],
                            "j": global_to_local[j],
                            "t": link["t"],
                            "w": link["w"],
                            "sampling": link["sampling"],
                        }
                    )

            prior = {
                (global_to_local[i], global_to_local[j]): kind
                for (i, j), kind in self._roi_global_pairs.items()
                if i in global_to_local and j in global_to_local
            }
            if not local_links and not prior:
                continue

            fixed = [
                component[0]
                for component in _connected_tile_components(
                    range(n_pos), ((link["i"], link["j"]) for link in local_links)
                )
            ]
            if mode == "ONE_ROUND":
                d_opt = self._solve_global(local_links, n_pos, fixed)
                retained_links = local_links
            else:
                d_opt, retained_links = self._two_round_opt(
                    local_links,
                    n_pos,
                    fixed,
                    rel_thresh=rel_thresh,
                    abs_thresh=abs_thresh,
                    iterative=is_iterative,
                )

            self.global_offsets[list(tile_indices), :] = d_opt
            for link in retained_links:
                pair = (tile_indices[link["i"]], tile_indices[link["j"]])
                self.optimized_pairwise_metrics[pair] = self.pairwise_metrics[pair]

            if prior:
                # The crop origins already include the full registration. A
                # retained parent placement therefore has zero *additional*
                # displacement. Keep it out of local SSIM and outlier testing.
                connected = DisjointSet(range(n_pos))
                for link in retained_links:
                    connected.merge(link["i"], link["j"])
                constraints = []
                for (i, j), kind in sorted(
                    prior.items(), key=lambda item: item[1] == "indirect"
                ):
                    pair = (tile_indices[i], tile_indices[j])
                    if pair in self.optimized_pairwise_metrics:
                        continue
                    # Use indirect paths only to connect remaining groups.
                    if not connected.merge(i, j) and kind == "indirect":
                        continue
                    self.inherited_pairs[pair] = kind
                    constraints.append(
                        {
                            "i": i,
                            "j": j,
                            "t": np.zeros(3),
                            "w": 1.0,
                            "sampling": pair_sampling(*pair),
                        }
                    )
                if constraints:
                    anchors = [min(group) for group in connected.subsets()]
                    self.global_offsets[list(tile_indices), :] = self._solve_global(
                        retained_links + constraints, n_pos, anchors
                    )

    def _depth_layer_values(self, tiles: list[int], channel: int) -> np.ndarray:
        """Combine supported processed pixels in one acquisition depth layer.

        Parameters
        ----------
        tiles : list[int]
            Tiles in the layer, already placed in registered coordinates.
        channel : int
            Channel to combine using the production feather accumulator.

        Returns
        -------
        numpy.ndarray
            Complete supported layer intensities in the processed output dtype,
            including valid zeros. Float accumulation is cast only after blending.
        """
        active = [tile for tile in tiles if self._tile_channel_nonzero[(tile, channel)]]
        if not active:
            return np.empty(0, dtype=np.float32)
        origins = np.rint(
            (np.asarray(self._tile_positions)[active] - self.offset_um)
            / self._pixel_size
        ).astype(int)
        shapes = np.asarray(self._tile_shapes)[active]
        lower = np.maximum(origins.min(axis=0), 0)
        upper = np.minimum((origins + shapes).max(axis=0), self.unpadded_shape)
        if np.any(upper <= lower):
            return np.empty(0, dtype=np.float32)
        if len(active) == 1:
            tile = active[0]
            z, y, x = (
                slice(int(start), int(stop))
                for start, stop in zip(
                    lower - origins[0], upper - origins[0], strict=True
                )
            )
            coverage = self._tile_support_zy[tile][z, y]
            source = self._read_tile_volume(
                tile, slice(channel, channel + 1), z, y, x, dtype=None
            )
            layer = self._cast_fusion_values(self._normalize_coverage(source, coverage))
            valid = (coverage[..., None] > 0) & (self._tile_profiles[tile][2][x] > 0)
            values = layer[0][valid]
        else:
            voxel_count = math.prod(int(value) for value in upper - lower)
            capacity = min(voxel_count, sum(math.prod(shape) for shape in shapes))
            if (
                capacity * self.output_dtype.itemsize
                > 0.8 * psutil.virtual_memory().available
            ):
                raise MemoryError(
                    "Insufficient RAM for complete depth histogram samples."
                )
            values = np.empty(capacity, dtype=self.output_dtype)
            contributors = [
                (tile, tuple(origin))
                for tile, origin in zip(active, origins, strict=True)
            ]
            count = 0
            z_step = self._fusion_z_step(int(upper[0] - lower[0]), output_chunk_z=1)
            for z0 in range(int(lower[0]), int(upper[0]), z_step):
                z1 = min(z0 + z_step, int(upper[0]))
                block_y, block_x = self._fusion_block_shape(
                    z1 - z0, int(upper[1] - lower[1]), int(upper[2] - lower[2])
                )
                for y0 in range(int(lower[1]), int(upper[1]), block_y):
                    for x0 in range(int(lower[2]), int(upper[2]), block_x):
                        bounds = (
                            z0,
                            z1,
                            y0,
                            min(y0 + block_y, int(upper[1])),
                            x0,
                            min(x0 + block_x, int(upper[2])),
                        )
                        numerator, weights = self._accumulate_fusion_tiles(
                            bounds, contributors, channel
                        )
                        layer = (
                            numerator
                            if numerator.dtype == self.output_dtype
                            else np.empty(numerator.shape, dtype=self.output_dtype)
                        )
                        _normalize_block(numerator, weights, layer)
                        block_values = layer[0][weights[0] > 0]
                        values[count : count + block_values.size] = block_values
                        count += block_values.size
                        del numerator, weights, layer, block_values
            values = values[:count]
        if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
            raise ValueError(
                "Nonfinite processed intensities in depth histogram matching."
            )
        return values

    def match_depth_histograms(self) -> None:
        """Match each channel to its first acquired depth before depth blending.

        ROIs combine all cropped tiles belonging to an acquisition depth. Full
        acquisitions match depths separately at each recorded physical stage XY.
        Histograms use complete supported processed layers, including dark
        samples, and exclude geometric padding. Maps are applied during fusion;
        stored source pixels are never modified.

        Returns
        -------
        None
            Stores upstream intensity maps and reference provenance.
        """
        self._depth_histogram_maps.clear()
        levels = self._tile_depth_indices
        self._depth_intensity_report = {
            "enabled": True,
            "method": "combined-cropped-depth-histograms-v1"
            if self.roi_selection is not None
            else "same-XY-depth-histograms-v1",
            "reference": "first acquired depth",
            "intensity_dtype": self.output_dtype.name,
            "tile_depth_indices": levels.tolist(),
            "tile_source_position_indices": list(self._tile_source_position_indices),
            "channels": [],
        }
        if self._is_2d:
            return
        if self.offset_um is None:
            self._compute_fused_image_space()
        positions = np.asarray(self.acquisition.stage_positions_zxy)
        groups = {}
        for tile, (time, position) in enumerate(
            zip(
                self._tile_time_indices, self._tile_source_position_indices, strict=True
            )
        ):
            key = (
                (int(time),)
                if self.roi_selection is not None
                else (int(time), *np.round(positions[position, 1:], 3))
            )
            groups.setdefault(key, {}).setdefault(int(levels[tile]), []).append(tile)
        maps = {}
        for key, layers in tqdm(
            groups.items(), desc="match depth histograms", unit="footprint"
        ):
            if 0 not in layers:
                raise ValueError(
                    f"First acquired depth is missing from processed footprint {key}."
                )
            if len(layers) < 2:
                continue
            for channel in range(int(self.channels)):
                reference = self._depth_layer_values(layers[0], channel)
                if not reference.size:
                    if any(
                        self._tile_channel_nonzero[(tile, channel)]
                        for level, tiles in layers.items()
                        if level != 0
                        for tile in tiles
                    ):
                        raise ValueError(
                            f"First acquired depth has no supported channel {channel} data "
                            f"for footprint {key}."
                        )
                    continue
                record = {
                    "time_index": key[0],
                    "channel_index": channel,
                    "reference_position_indices": [
                        self._tile_source_position_indices[tile] for tile in layers[0]
                    ],
                    "reference_voxels": int(reference.size),
                    "layers": [],
                }
                if len(key) == 3:
                    record["stage_xy_um"] = [float(value) for value in key[1:]]
                for level, tiles in sorted(layers.items()):
                    if level == 0:
                        continue
                    source = self._depth_layer_values(tiles, channel)
                    if not source.size:
                        continue
                    mapping, backend = _depth_histogram_mapping(source, reference)
                    for tile in tiles:
                        maps[tile, channel] = mapping
                    record["layers"].append(
                        {
                            "depth_index": level,
                            "source_position_indices": [
                                self._tile_source_position_indices[tile]
                                for tile in tiles
                            ],
                            "source_voxels": int(source.size),
                            "mapping_knots": int(
                                mapping.size
                                if isinstance(mapping, np.ndarray)
                                else mapping[0].size
                            ),
                            "backend": backend,
                        }
                    )
                    print(
                        f"Depth histogram t={key[0]}, c={channel}, depth={level}: {backend}"
                    )
                    del source
                self._depth_intensity_report["channels"].append(record)
                del reference
        self._depth_histogram_maps = maps

    @staticmethod
    def _normalize_coverage(
        source: np.ndarray,
        coverage_zy: np.ndarray,
    ) -> np.ndarray:
        """Normalize incomplete interpolation bins without modifying the input.

        Parameters
        ----------
        source : numpy.ndarray
            Source intensities in CZYX order, or ZYX for one selected channel.
        coverage_zy : numpy.ndarray
            Valid-sample fractions for the selected ZY rows. Divide partially
            filled bins by their nonzero coverage; leave padding unchanged.

        Returns
        -------
        numpy.ndarray
            Float32 normalized intensities, or the original block when all
            supported bins are complete.
        """
        if not np.any((coverage_zy > 0) & (coverage_zy < 1)):
            return source
        normalized = source.astype(np.float32, copy=True)
        coverage = coverage_zy[:, :, None]
        np.divide(normalized, coverage, out=normalized, where=coverage > 0)
        return normalized

    def _cast_fusion_values(self, source: np.ndarray) -> np.ndarray:
        """Convert fusion intensities to the configured output dtype.

        Parameters
        ----------
        source : numpy.ndarray
            Intensities to write to a fused output block.

        Returns
        -------
        numpy.ndarray
            Float32 intensities or uint16 intensities clipped to its range.
            Returns the original array when its dtype already matches the output.
            The input array is never modified.
        """
        dtype = self.output_dtype
        if source.dtype == dtype:
            return source
        if dtype == np.dtype(np.float32):
            return source.astype(np.float32, copy=False)
        output = np.empty(source.shape, dtype=np.uint16)
        np.clip(source, 0, np.iinfo(np.uint16).max, out=output, casting="unsafe")
        return output

    def report_registration_connectivity(self) -> None:
        """Report overlapping tiles left in separate registration components.

        Inspect the links retained by global optimization independently for
        each time point and warn when overlapping tiles remain disconnected.

        Returns
        -------
        None
            Connectivity diagnostics are printed without changing placements.
        """
        local = getattr(self, "optimized_pairwise_metrics", self.pairwise_metrics)
        placements = local.keys() | self.inherited_pairs.keys()
        for time_index, tile_indices in enumerate(self._tiles_by_time):
            component_by_tile = {
                tile: index
                for index, component in enumerate(
                    _connected_tile_components(tile_indices, placements)
                )
                for tile in component
            }
            overlapping = _select_registration_pairs(
                [self._tile_positions[index] for index in tile_indices],
                [self._tile_shapes[index] for index in tile_indices],
                self._pixel_size,
                is_2d=self._is_2d,
            )
            disconnected = [
                (tile_indices[left], tile_indices[right])
                for left, right in overlapping
                if component_by_tile[tile_indices[left]]
                != component_by_tile[tile_indices[right]]
            ]
            if disconnected:
                components = len(
                    {
                        component_by_tile[index]
                        for pair in disconnected
                        for index in pair
                    }
                )
                print(
                    f"Registration warning: overlapping tiles at time index "
                    f"{time_index} remain in {components} disconnected components. "
                    "Fusion will retain stage placement between those components; "
                    "they are not mutually registered. Check the registration "
                    "channel, threshold, and --max-registration-shift-zyx."
                )

    def _expand_registration_limits(self) -> set[tuple[int, int]]:
        """Expand rejected pair limits just past otherwise acceptable peaks.

        Only offending pair/axis limits grow, to the absolute measured correction
        plus five percent, with at least two pixels or one effective sampling bin
        of margin. A peak on the depth search guard band remains provisional:
        that pair must be remeasured before refitting the entire graph.

        Returns
        -------
        set of tuple of int
            Pairs whose limits increased and whose measurements must be replaced.
        """
        if not self._automatic_registration_limits:
            return set()
        expanded = set()
        for pair, (
            correction,
            limits,
            score,
        ) in self._rejected_registration_links.items():
            if not math.isfinite(score) or score < self.threshold:
                continue
            sampling = self._registration_pair_sampling.get(
                pair, self.downsample_factors
            )
            updated = list(self._pair_registration_limits.get(pair, limits))
            for axis in range(3):
                if limits[axis] > 0 and abs(correction[axis]) > limits[axis]:
                    peak = abs(correction[axis])
                    margin = max(2, sampling[axis], math.ceil(0.05 * peak))
                    updated[axis] = max(updated[axis], int(peak + margin))
            context_limit = self._registration_context_limit_zyx
            if context_limit is not None:
                updated = [
                    min(value, ceiling)
                    for value, ceiling in zip(updated, context_limit, strict=True)
                ]
            if tuple(updated) != self._pair_registration_limits.get(pair, limits):
                self._pair_registration_limits[pair] = tuple(updated)
                expanded.add(pair)
        if not expanded:
            return expanded
        self.max_registration_shift_zyx = tuple(
            max(
                self.max_registration_shift_zyx[axis],
                *(limits[axis] for limits in self._pair_registration_limits.values()),
            )
            for axis in range(3)
        )
        return expanded

    def register_with_retries(self) -> None:
        """Remeasure expanded pairs and refit the complete graph on every retry.

        Compatible cached final measurements retain their effective search
        envelopes. Fresh passes use the unchanged nominal stage positions;
        global offsets are applied only after registration has finished.
        """
        recomputed = False
        pairs_to_register = None
        self._registration_retry_count = 0
        try:
            self.load_pairwise_metrics()
        except ValueError:
            recomputed = True
        while True:
            if recomputed:
                self.refine_tile_positions_with_cross_correlation(
                    downsample_factors=self.downsample_factors,
                    ch_idx=self.channel_to_use,
                    threshold=self.threshold,
                    pairs_to_register=pairs_to_register,
                )
            self.optimize_shifts(
                method="TWO_ROUND_ITERATIVE",
                rel_thresh=self.optimization_rel_threshold,
                abs_thresh=self.optimization_abs_threshold,
            )
            if (
                not recomputed
                or self._registration_retry_count >= self.registration_retries
            ):
                break
            pairs_to_register = self._expand_registration_limits()
            if not pairs_to_register:
                break
            self._registration_retry_count += 1
            print(
                f"Registration retry {self._registration_retry_count}/"
                f"{self.registration_retries}: automatic maximum ZYX corrections "
                f"increased to {self.max_registration_shift_zyx} pixels. "
                f"Remeasuring {len(pairs_to_register)} expanded pairs and "
                "refitting the global solution using all raw pairwise links "
                "from nominal stage placement."
            )
        if recomputed:
            self.save_pairwise_metrics()
        if self.inherited_pairs:
            print(
                f"ROI registration retained {len(self.optimized_pairwise_metrics)} local "
                f"links and {len(self.inherited_pairs)} full-registration placements."
            )
        self.report_registration_connectivity()

    def save_pairwise_metrics(self) -> None:
        """Persist pairwise links in the acquisition processing state."""
        self.processing_state.save_registration(
            self.data,
            configuration=self._registration_cache_settings(),
            pairwise_metrics={
                f"{i},{j}": list(values)
                for (i, j), values in self.pairwise_metrics.items()
            },
        )
        record = self.processing_state.registration(self.data)
        if self._roi_global_pairs:
            record["inherited_pairs"] = {
                f"{i},{j}": kind for (i, j), kind in self.inherited_pairs.items()
            }
        record["effective_registration_limits"] = {
            "maximum_zyx": list(self.max_registration_shift_zyx),
            "pairs": {
                f"{i},{j}": list(limits)
                for (i, j), limits in self._pair_registration_limits.items()
            },
            "retries": self._registration_retry_count,
        }
        self.processing_state.save()

    def load_pairwise_metrics(self) -> None:
        """Load compatible pairwise links from processing state."""
        data = self.processing_state.registration(
            self.data,
            configuration=self._registration_cache_settings(),
        )
        raw_metrics = data["pairwise_metrics"]
        effective = data.get("effective_registration_limits")
        if not isinstance(effective, dict):
            raise ValueError("Saved registration lacks effective retry limits")
        try:
            maximum = tuple(int(value) for value in effective["maximum_zyx"])
            pairs = {
                tuple(map(int, key.split(","))): tuple(int(value) for value in limits)
                for key, limits in effective["pairs"].items()
            }
            retries = int(effective["retries"])
            if (
                len(maximum) != 3
                or any(value < 0 for value in maximum)
                or retries < 0
                or any(
                    len(pair) != 2 or len(limits) != 3 or min(limits) < 0
                    for pair, limits in pairs.items()
                )
            ):
                raise ValueError("Invalid effective registration limits")
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Invalid effective registration limits") from error

        metrics = {}
        invalid_count = self._count_invalid_pairwise_metrics(raw_metrics)
        for key, value in raw_metrics.items():
            try:
                indices = tuple(map(int, key.split(",")))
                values = tuple(value)
                valid = (
                    len(indices) == 2
                    and len(values) == 4
                    and all(math.isfinite(float(item)) for item in values)
                    and float(values[3]) > 0.0
                )
            except (TypeError, ValueError):
                valid = False

            if valid:
                metrics[indices] = values

        if invalid_count:
            raise ValueError(
                f"Processing state contains {invalid_count} invalid registration metrics"
            )
        self.pairwise_metrics = metrics
        self.max_registration_shift_zyx = maximum
        self._pair_registration_limits = pairs
        self._registration_retry_count = retries

    def _registration_cache_settings(self) -> dict[str, Any]:
        """Return every setting that can change pairwise registration.

        Returns
        -------
        dict
            Output-affecting registration settings fingerprinted in the processing journal.
        """
        context_limit = self._registration_context_limit_zyx
        return {
            "coordinates": STAGE_COORDINATE_VERSION,
            "channel_index": self.channel_to_use,
            "stage_y_reversed": self.reverse_stage_y,
            "stage_z_reversed_to_lab": self.reverse_stage_z,
            "stage_z_to_image_y": "none-orthogonal-stage-placement-v3",
            "deskew_coverage": "full-z-bin-support-v2",
            "pair_selection": (
                "roi-native-contextual-depth-overlaps-v3"
                if self._variable_roi_tiles
                else "all-thick-overlaps-nearest-thin-z-overlaps-v2"
            ),
            "acceptance": "reject-constant-threshold-only-no-forced-bridges-v3",
            "overlap_roi": "depth-context-lateral-fallback-axial-contrast-refinement-v5",
            "downsample": ("upstream-block-reduce-with-adaptive-zyx-ssim-support-v2"),
            "phase_registration": (
                "upstream-phase-edge-without-full-masked-correlation-v15"
            ),
            "score": ("retained-full-resolution-grid-ssim-supported-window-v8"),
            "downsample_factors_zyx": list(self.downsample_factors),
            "ssim_window": self.ssim_window,
            "max_registration_shift_zyx": list(self._initial_registration_shift_zyx),
            "registration_retries": self.registration_retries,
            **(
                {"registration_context_limit_zyx": list(context_limit)}
                if context_limit is not None
                else {}
            ),
            "retry_policy": "selective-pairs-and-global-measured-peak-5pct-2px-bin-v3",
            "shift_limits_policy": (
                "recorded-overlap-contextual-depth-actual-support-per-pair-v4"
                if self._automatic_registration_limits
                else "explicit"
            ),
            "pair_shift_limits": {
                f"{i},{j}": list(limits)
                for (i, j), limits in self._initial_pair_registration_limits.items()
            },
            "threshold": self.threshold,
            "roi_bounds_yx_um": (
                None
                if self.roi_selection is None
                else list(self.roi_selection.bounds_yx_um)
            ),
            "roi_position_indices": list(self._source_position_indices),
            **(
                {
                    "roi_global_placements": {
                        f"{i},{j}": kind
                        for (i, j), kind in self._roi_global_pairs.items()
                    }
                }
                if self._roi_global_pairs
                else {}
            ),
            "zero_registration_tiles": [
                tile_index
                for tile_index in range(len(self._tile_positions))
                if not self._tile_channel_nonzero[(tile_index, self.channel_to_use)]
            ],
        }

    @staticmethod
    def _count_invalid_pairwise_metrics(data: object) -> int:
        """Count malformed or nonfinite pairwise registration records.

        Parameters
        ----------
        data : object
            Saved pairwise registration metrics being checked for finite translations.

        Returns
        -------
        int
            Number of saved links containing invalid or nonfinite registration measurements.
        """
        if not isinstance(data, dict):
            return 1

        invalid_count = 0
        for key, value in data.items():
            try:
                indices = tuple(map(int, key.split(",")))
                values = tuple(value)
                valid = (
                    len(indices) == 2
                    and len(values) == 4
                    and all(math.isfinite(float(item)) for item in values)
                    and float(values[3]) > 0.0
                )
            except (AttributeError, TypeError, ValueError):
                valid = False
            if not valid:
                invalid_count += 1
        return invalid_count

    def _compute_fused_image_space(self) -> None:
        """Compute a global fused space spanning all timepoints.

        Returns
        -------
        None
            Sets:
            - `self.unpadded_shape` : (Z, Y, X) voxels
            - `self.offset_um` : (z, y, x) physical origin (microns)
        """
        pos = np.asarray(self._tile_positions, dtype=np.float64)
        min_z, min_y, min_x = pos.min(axis=0)

        dz_um, dy_um, dx_um = self._pixel_size

        max_z = max(
            float(position[0]) + int(shape[0]) * dz_um
            for position, shape in zip(
                self._tile_positions, self._tile_shapes, strict=False
            )
        )
        max_y = max(
            float(position[1]) + int(shape[1]) * dy_um
            for position, shape in zip(
                self._tile_positions, self._tile_shapes, strict=False
            )
        )
        max_x = max(
            float(position[2]) + int(shape[2]) * dx_um
            for position, shape in zip(
                self._tile_positions, self._tile_shapes, strict=False
            )
        )
        if self.roi_selection is not None:
            roi_y0, roi_y1, roi_x0, roi_x1 = self.roi_selection.bounds_yx_um
            min_y, max_y = float(roi_y0), float(roi_y1)
            min_x, max_x = float(roi_x0), float(roi_x1)

        extents = np.asarray(
            (max_z - min_z, max_y - min_y, max_x - min_x)
        ) / np.asarray((dz_um, dy_um, dx_um))
        nearest = np.rint(extents)
        # Physical origins can be much larger than a pixel. Subtraction must
        # not add a spurious output row at an otherwise exact grid boundary.
        extents = np.where(np.abs(extents - nearest) <= 1e-7, nearest, extents)
        sz, sy, sx = (int(value) for value in np.ceil(extents))

        self.unpadded_shape = (sz, sy, sx)
        self.offset_um = (float(min_z), float(min_y), float(min_x))

    def _pad_to_multiscale_multiple(self) -> None:
        """Minimally pad the fused shape for integer multiscale levels.

        Returns
        -------
        None
            Sets `self.padded_shape` as (Z, Y, X).
        """
        sz, sy, sx = self.unpadded_shape
        alignment = math.lcm(1, *(int(value) for value in self.multiscale_factors))
        z_alignment = 1 if self._is_2d else alignment

        pz = (-sz) % z_alignment
        py = (-sy) % alignment
        px = (-sx) % alignment

        self.padded_shape = (sz + pz, sy + py, sx + px)

    def _prepare_fused_image(
        self,
        output_path: str | Path,
        z_slices_per_write: int | None = None,
    ) -> tuple[ts.TensorStore, list[int]]:
        """Create the fused multiscale Image through yaozarrs.

        Parameters
        ----------
        output_path : str | Path
            Destination fused OME-Zarr image directory.
        z_slices_per_write : int or None
            Z depth rendered per scale-0 block. By default, this matches the
            input Zarr chunk depth so source chunks are not decompressed again
            for successive shallow slabs.

        Returns
        -------
        tuple[ts.TensorStore, list[int]]
            Level-zero output handle and YX pyramid reduction factors.
        """
        factors = (1, *self.multiscale_factors)
        dz, dy, dx = round_spatial_values(self._pixel_size)
        offset_z, offset_y, offset_x = round_spatial_values(self.offset_um)
        spatial_scales = []
        spatial_origins = []
        specs = []
        z0, y0, x0 = (int(value) for value in self.padded_shape)
        for factor in factors:
            z_factor = 1 if self._is_2d else int(factor)
            center_shift = 0.5 if self.multiscale_downsample == "block_mean" else 0.0
            spatial_origins.append(
                (
                    offset_z + center_shift * (z_factor - 1) * dz,
                    offset_y + center_shift * (factor - 1) * dy,
                    offset_x + center_shift * (factor - 1) * dx,
                )
            )
            spatial_scales.append((dz * z_factor, dy * factor, dx * factor))
            specs.append(
                (
                    (
                        int(self.time_dim),
                        int(self.channels),
                        max(1, (z0 + z_factor - 1) // z_factor),
                        max(1, (y0 + factor - 1) // factor),
                        max(1, (x0 + factor - 1) // factor),
                    ),
                    self.output_dtype,
                )
            )

        image = tczyx_image_metadata(
            spatial_scales,
            spatial_origins,
            time_interval_s=self.time_interval_s,
            name="fused",
        )
        # Keep storage chunks shallow enough for interactive plane viewing.
        # Rendering uses a separate, much deeper RAM block chosen below.
        output_chunk_z = 1 if self._is_2d else min(4, z0)
        self._output_chunk_z = output_chunk_z
        codec_chunks = (
            1,
            1,
            output_chunk_z,
            int(self.chunk_y),
            int(self.chunk_x),
        )
        _, self._multiscale_arrays = prepare_image(
            output_path,
            image,
            specs,
            extra_attributes={
                **processing_state_image_attributes(
                    self.processing_state.path, Path(output_path)
                ),
                "opm_processing_coordinates": {"version": STAGE_COORDINATE_VERSION},
                "opm_processing_fusion": {"content_aware": self.content_aware},
            },
            chunks=codec_chunks,
            writer="tensorstore",
            overwrite=True,
        )
        if z_slices_per_write is None:
            z_slices_per_write = self._fusion_z_step(z0)
        write_block_shape = [
            1,
            1,
            min(int(z_slices_per_write), z0),
            int(self.chunk_y) * 2,
            int(self.chunk_x) * 2,
        ]
        return self._multiscale_arrays["0"], write_block_shape

    def _fusion_z_step(self, z_size: int, *, output_chunk_z: int | None = None) -> int:
        """Choose an input-aware Z depth that still permits aligned Y/X blocks.

        Parameters
        ----------
        z_size : int
            Output Z extent available to the fusion slab.
        output_chunk_z : int or None
            Required storage alignment. None uses the prepared output's chunks;
            histogram assembly uses one before the output image exists.

        Returns
        -------
        int
            Z slab size fitting the memory budget and requested output extent.
        """
        if output_chunk_z is None:
            output_chunk_z = self._output_chunk_z
        output_chunk_z = max(1, int(output_chunk_z))
        target_z = min(
            int(z_size),
            max(int(self._input_chunk_zyx[0]), output_chunk_z),
        )
        available = int(psutil.virtual_memory().available)
        budget = max(1, int(available * self.fusion_ram_fraction))
        concurrent_buffers = max(
            1,
            (1 if self.content_aware else self._max_workers)
            + self.max_in_flight_writes,
        )
        buffer_bytes = 40 if self._depth_histogram_maps else 16
        bytes_per_voxel = buffer_bytes * max(1, int(self.channels))
        bytes_per_z_plane = int(self.chunk_y) * int(self.chunk_x) * bytes_per_voxel
        max_z = max(
            output_chunk_z,
            budget // concurrent_buffers // max(1, bytes_per_z_plane),
        )
        aligned_z = max(
            output_chunk_z,
            (min(target_z, max_z) // output_chunk_z) * output_chunk_z,
        )
        return min(int(z_size), aligned_z)

    def _fusion_block_shape(
        self,
        z_depth: int,
        y_size: int,
        x_size: int,
        *,
        content_aware: bool = False,
        contributor_count: int = 8,
    ) -> tuple[int, int]:
        """Choose a host-RAM-bounded Y/X accumulator shape for one Z slab.

        Parameters
        ----------
        z_depth : int
            Number of Z planes held in each accumulator.
        y_size : int
            Full output extent along Y, in pixels.
        x_size : int
            Full output extent along X, in pixels.
        content_aware : bool
            Size a GPU overlap, including its aligned YX context. Its Z depth
            already includes context. False sizes ordinary host copy/write and
            histogram blocks, including when content-aware fusion is enabled.
        contributor_count : int
            Number of tiles in the overlap, used for the GPU working-memory bound.

        Returns
        -------
        tuple[int, int]
            YX block dimensions that fit the per-worker memory budget.
        """
        available = int(psutil.virtual_memory().available)
        budget = max(1, int(available * self.fusion_ram_fraction))
        concurrent_buffers = max(
            1,
            (1 if self.content_aware else self._max_workers)
            + self.max_in_flight_writes,
        )
        per_block_budget = max(1, budget // concurrent_buffers)

        # Histogram matching also retains the current depth's accumulation and
        # weights while combining depths. TensorStore has a separate cache limit.
        buffer_bytes = 40 if self._depth_histogram_maps else 16
        bytes_per_voxel = buffer_bytes * max(1, int(self.channels))
        halo = 0
        align_y, align_x = self.chunk_y, self.chunk_x
        if content_aware:
            # Twelve float32 work arrays per actual contributor, one GPU worker.
            # Only overlap subdivisions need the GPU working-memory bound.
            pool = cp.get_default_memory_pool()
            gpu_available = int(cp.cuda.runtime.memGetInfo()[0]) + pool.free_bytes()
            if pool.get_limit():
                gpu_available = min(gpu_available, pool.get_limit() - pool.used_bytes())
            per_block_budget = min(
                per_block_budget,
                max(1, int(gpu_available * self.fusion_ram_fraction)),
            )
            bytes_per_voxel = 48 * contributor_count * self.channels
            # Include YX lattice alignment and interpolation context at both ends.
            halo = 128
            align_y, align_x = min(32, align_y), min(32, align_x)
        max_xy_pixels = max(
            1,
            per_block_budget // (max(1, z_depth) * bytes_per_voxel),
        )
        aspect = float(y_size) / float(max(1, x_size))
        block_y = max(1, int(np.sqrt(max_xy_pixels * aspect)) - halo)
        block_y = min(y_size, block_y, int(self.chunk_y) * 8)
        block_x = min(
            x_size,
            max(1, max_xy_pixels // (block_y + halo) - halo),
            int(self.chunk_x) * 8,
        )

        block_y = max(min(y_size, align_y), block_y)
        block_x = max(min(x_size, align_x), block_x)
        if block_y >= align_y:
            block_y = max(align_y, (block_y // align_y) * align_y)
        if block_x >= align_x:
            block_x = max(align_x, (block_x // align_x) * align_x)
        return int(block_y), int(block_x)

    def _match_fusion_depth(
        self,
        tile: int,
        values: np.ndarray,
        weights: np.ndarray,
        channel: int | None = None,
    ) -> np.ndarray:
        """Apply a saved depth map to normalized CZYX pixels, preserving padding.

        Parameters
        ----------
        tile : int
            Tile identifying the acquisition footprint or shared ROI depth map.
        values : numpy.ndarray
            Coverage-normalized CZYX values, optionally for one channel.
        weights : numpy.ndarray
            Positive weights identify measured pixels; one channel may broadcast.
        channel : int or None
            Acquisition channel represented by a single-channel input.

        Returns
        -------
        numpy.ndarray
            Matched values. Unmapped inputs retain their existing dtype.
        """
        maps = self._depth_histogram_maps
        channels = range(int(self.channels)) if channel is None else (channel,)
        for index, source_channel in enumerate(channels):
            mapping = maps.get((tile, source_channel))
            if mapping is None:
                continue
            values = values.astype(np.float32, copy=False)
            source = self._cast_fusion_values(values[index])
            values[index] = (
                mapping[source]
                if isinstance(mapping, np.ndarray)
                else np.interp(source, *mapping)
            )
            valid_weight = weights[0 if weights.shape[0] == 1 else index]
            np.copyto(values[index], 0, where=valid_weight <= 0)
        return values

    def _accumulate_fusion_tiles(
        self,
        bounds: tuple[int, int, int, int, int, int],
        contributors: Sequence[tuple[int, tuple[int, int, int]]],
        channel: int | None = None,
        match_depth: bool = False,
        direct: dict[int, tuple[int, np.ndarray]] | None = None,
        content_aware: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate processed tiles with the production feather/coverage kernel.

        Parameters
        ----------
        bounds : tuple[int, int, int, int, int, int]
            Half-open canvas ZYX bounds. Contributors are clipped to these bounds.
        contributors : sequence of tuple
            Tile indices and integer canvas ZYX origins.
        channel : int or None
            Read one acquisition channel, or all channels when None.
        match_depth : bool
            Apply individual footprint maps for full-acquisition fusion. ROI
            maps are applied to the combined layer by the caller instead.
        direct : dict or None
            Sole-contributor channels mapped to (tile, destination view). Write
            their direct results during the first read to preserve exact casts.
        content_aware : bool
            Use batched GPU DCT entropy for the supplied overlap. The caller
            supplies aligned context; depth-histogram estimation stays geometric.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Float32 CZYX numerator and weights; selected channels retain C=1.
            Weights share C=1 when every contributor has every selected channel.
        """
        z0, z1, y0, y1, x0, x1 = bounds
        channels = list(range(int(self.channels))) if channel is None else [channel]
        channel_flags = [
            np.asarray(
                [self._tile_channel_nonzero[(p, c)] for c in channels],
                dtype=np.bool_,
            )
            for p, _ in contributors
        ]
        blending = direct is None or any(
            flags[c]
            for flags in channel_flags
            for c in range(len(channels))
            if c not in direct
        )
        content_channels = (
            [
                c
                for c in range(len(channels))
                if (not direct or c not in direct)
                and any(flags[c] for flags in channel_flags)
            ]
            if content_aware
            else []
        )
        fused = np.zeros(
            (
                len(channels) if blending and not content_channels else 0,
                z1 - z0,
                y1 - y0,
                x1 - x0,
            ),
            np.float32,
        )
        weight = np.zeros(
            (
                (1 if all(np.all(flags) for flags in channel_flags) else len(channels))
                if blending and not content_channels
                else 0,
                *fused.shape[1:],
            ),
            np.float32,
        )
        maps = self._depth_histogram_maps
        if content_channels:
            samples = np.zeros(
                (len(contributors), len(content_channels), *fused.shape[1:]), np.float32
            )
            geometric = np.zeros_like(samples)
        for view, ((p, (oz, oy, ox)), present) in enumerate(
            zip(contributors, channel_flags, strict=True)
        ):
            if not np.any(present):
                continue
            shape = self._tile_shapes[p]
            gz0, gz1 = max(z0, oz), min(z1, oz + shape[0])
            gy0, gy1 = max(y0, oy), min(y1, oy + shape[1])
            gx0, gx1 = max(x0, ox), min(x1, ox + shape[2])
            if gz0 >= gz1 or gy0 >= gy1 or gx0 >= gx1:
                continue
            local_z = slice(gz0 - oz, gz1 - oz)
            local_y = slice(gy0 - oy, gy1 - oy)
            local_x = slice(gx0 - ox, gx1 - ox)
            source = self._read_tile_volume(
                p,
                slice(None) if channel is None else slice(channel, channel + 1),
                local_z,
                local_y,
                local_x,
                dtype=None,
            )
            coverage = self._tile_support_zy[p][local_z, local_y]
            profiles = self._tile_profiles[p]
            z_weights, y_weights, x_weights = (
                profiles[0][local_z],
                profiles[1][local_y],
                profiles[2][local_x],
            )
            match_tile = (
                match_depth
                and self.roi_selection is None
                and any((p, c) in maps for c in channels)
            )
            valid = None
            if match_tile:
                source = self._normalize_coverage(source, coverage)
                valid = (coverage[None, :, :, None] > 0) & (
                    x_weights[None, None, None, :] > 0
                )
                source = self._match_fusion_depth(p, source, valid, channel)
            if direct:
                for c, (tile, destination) in direct.items():
                    if tile != p:
                        continue
                    pixels = source[c : c + 1]
                    if not match_tile:
                        pixels = self._normalize_coverage(pixels, coverage)
                        if (p, c) in maps:
                            valid = (coverage[None, :, :, None] > 0) & (
                                x_weights[None, None, None, :] > 0
                            )
                            pixels = self._match_fusion_depth(
                                p, pixels.astype(np.float32, copy=True), valid, c
                            )
                    destination[:] = self._cast_fusion_values(pixels)[0]
                    present[c] = False
                    del pixels
            if not np.any(present):
                continue
            if content_channels:
                pixels = (
                    source if match_tile else self._normalize_coverage(source, coverage)
                )
                selection = (
                    view,
                    slice(None),
                    slice(gz0 - z0, gz1 - z0),
                    slice(gy0 - y0, gy1 - y0),
                    slice(gx0 - x0, gx1 - x0),
                )
                np.take(pixels, content_channels, axis=0, out=samples[selection])
                geometric[selection] = (
                    present[content_channels, None, None, None]
                    * coverage[None, :, :, None]
                    * z_weights[None, :, None, None]
                    * y_weights[None, None, :, None]
                    * x_weights[None, None, None, :]
                )
                continue
            if match_tile:
                source *= coverage[None, :, :, None]
            _accumulate_tile_block(
                fused,
                weight,
                source,
                present,
                coverage,
                z_weights,
                y_weights,
                x_weights,
                gz0 - z0,
                gy0 - y0,
                gx0 - x0,
            )
        if content_channels:
            from opm_processing.imageprocessing.content_fusion import (
                content_aware_fusion,
            )

            numerator, denominator = content_aware_fusion(samples, geometric)
            if len(content_channels) == len(channels):
                return numerator, denominator
            fused = np.zeros((len(channels), *fused.shape[1:]), np.float32)
            fused[content_channels] = numerator
            weight = np.zeros_like(fused)
            weight[content_channels] = denominator
        return fused, weight

    def _render_content_overlap(
        self,
        region: tuple[int, int, int, int, int, int],
        contributors: Sequence[tuple[int, tuple[int, int, int]]],
        blend_channels: list[int],
    ) -> np.ndarray:
        """Render aligned DCT cells with interpolation context across output blocks."""
        # Anchor the DCT lattice to this physical overlap, never to output chunks.
        lower = np.max([origin for _, origin in contributors], axis=0)
        upper = np.min(
            [np.asarray(origin) + self._tile_shapes[p] for p, origin in contributors],
            axis=0,
        )
        start, stop = np.asarray(region[::2]), np.asarray(region[1::2])
        size = np.minimum(32, upper - lower)
        first = np.maximum(lower, lower + ((start - lower) // size - 1) * size)
        last = np.minimum(upper, lower + ((stop - lower + size - 1) // size + 1) * size)
        bounds = tuple(int(v) for pair in zip(first, last, strict=True) for v in pair)
        output = np.zeros((self.channels, *(last - first)), np.float32)
        direct = {
            c: (tiles[0], output[c])
            for c in range(self.channels)
            if len(
                tiles := [
                    p for p, _ in contributors if self._tile_channel_nonzero[p, c]
                ]
            )
            == 1
        }
        groups = {}
        match_layers = (
            bool(self._depth_histogram_maps) and self.roi_selection is not None
        )
        for contributor in contributors:
            depth = int(self._tile_depth_indices[contributor[0]]) if match_layers else 0
            groups.setdefault(depth, []).append(contributor)
        layers, weights = [], []
        selected = (
            slice(None) if len(blend_channels) == self.channels else blend_channels
        )
        for group in groups.values():
            values, weight = self._accumulate_fusion_tiles(
                bounds,
                group,
                match_depth=True,
                direct=direct,
                content_aware=len(group) > 1,
            )
            if not values.size:
                continue
            _normalize_block(values, weight, values)
            if match_layers:
                values = self._match_fusion_depth(group[0][0], values, weight)
            layers.append(values[selected])
            weights.append(np.broadcast_to(weight, values.shape)[selected])
        if len(layers) > 1:
            from opm_processing.imageprocessing.content_fusion import (
                content_aware_fusion,
            )

            values, weight = content_aware_fusion(np.stack(layers), np.stack(weights))
            _normalize_block(values, weight, values)
        else:
            values = layers[0]
        output[selected] = values
        crop = tuple(
            slice(int(a - b), int(c - b))
            for a, b, c in zip(start, first, stop, strict=True)
        )
        return self._cast_fusion_values(output[(slice(None), *crop)])

    def _render_fusion_block(
        self,
        t: int,
        bounds: tuple[int, int, int, int, int, int],
        contributors: Sequence[tuple[int, tuple[int, int, int]]],
    ) -> tuple[Any, np.ndarray, int, int]:
        """Render one independent output block without writing it.

        Exclusive regions normalize coverage before applying a depth map.
        ROI overlaps combine tiles within each acquisition depth before matching
        that layer, then blend the corrected depths with their original weights.
        Full-acquisition overlaps apply the matching map for each XY footprint.

        Parameters
        ----------
        t : int
            Output timepoint index.
        bounds : tuple[int, int, int, int, int, int]
            Half-open spatial block bounds in ZYX order.
        contributors : Sequence[tuple[int, tuple[int, int, int]]]
            Tile indices and integer canvas ZYX origins intersecting the output block.

        Returns
        -------
        tuple
            Destination selection, rendered pixels, direct-copy region count, and blended region count.
        """
        z0, z1, y0, y1, x0, x1 = bounds
        regions = _partition_fusion_block(bounds, contributors, self._tile_shapes)
        maps = self._depth_histogram_maps
        match_roi_layers = bool(maps) and self.roi_selection is not None
        single_tile = len(regions) == 1 and len(regions[0][1]) == 1
        output = (
            None
            if single_tile
            else np.zeros(
                (int(self.channels), z1 - z0, y1 - y0, x1 - x0),
                dtype=self.output_dtype,
            )
        )
        direct_regions = 0
        blended_regions = 0
        for region, region_contributors in regions:
            rz0, rz1, ry0, ry1, rx0, rx1 = region
            output_selection = (
                slice(None),
                slice(rz0 - z0, rz1 - z0),
                slice(ry0 - y0, ry1 - y0),
                slice(rx0 - x0, rx1 - x0),
            )
            if len(region_contributors) == 1:
                p, (oz, oy, ox) = region_contributors[0]
                source = self._read_tile_volume(
                    p,
                    slice(None),
                    slice(rz0 - oz, rz1 - oz),
                    slice(ry0 - oy, ry1 - oy),
                    slice(rx0 - ox, rx1 - ox),
                    dtype=None,
                )
                coverage = self._tile_support_zy[p][
                    rz0 - oz : rz1 - oz, ry0 - oy : ry1 - oy
                ]
                source = self._normalize_coverage(source, coverage)
                if any((p, c) in maps for c in range(int(self.channels))):
                    x_profile = self._tile_profiles[p][2]
                    valid = (coverage[None, :, :, None] > 0) & (
                        x_profile[None, None, None, rx0 - ox : rx1 - ox] > 0
                    )
                    source = self._match_fusion_depth(p, source, valid)
                    for channel_index in range(int(self.channels)):
                        if not self._tile_channel_nonzero[(p, channel_index)]:
                            source[channel_index] = 0
                source = self._cast_fusion_values(source)
                if single_tile:
                    return (
                        (
                            t,
                            slice(None),
                            slice(rz0, rz1),
                            slice(ry0, ry1),
                            slice(rx0, rx1),
                        ),
                        source,
                        1,
                        0,
                    )
                output[output_selection] = source
                del source
                direct_regions += 1
                continue

            active_channels = [
                [p for p, _ in region_contributors if self._tile_channel_nonzero[p, c]]
                for c in range(int(self.channels))
            ]
            region_output = output[output_selection]
            direct = {
                c: (tiles[0], region_output[c])
                for c, tiles in enumerate(active_channels)
                if len(tiles) == 1
            }
            blend_channels = [
                c for c, tiles in enumerate(active_channels) if len(tiles) > 1
            ]
            if not blend_channels:
                self._accumulate_fusion_tiles(
                    region, region_contributors, direct=direct
                )
                direct_regions += 1
                continue
            if self.content_aware:
                # Keep storage writes large; subdivide only the actual overlap.
                # Z context cannot extend beyond the common contributor extent.
                overlap_z = min(
                    offset[0] + self._tile_shapes[p][0]
                    for p, offset in region_contributors
                ) - max(offset[0] for _, offset in region_contributors)
                block_y, block_x = self._fusion_block_shape(
                    min(overlap_z, rz1 - rz0 + 128),
                    ry1 - ry0,
                    rx1 - rx0,
                    content_aware=True,
                    contributor_count=len(region_contributors),
                )
                for cy0 in range(ry0, ry1, block_y):
                    cy1 = min(cy0 + block_y, ry1)
                    for cx0 in range(rx0, rx1, block_x):
                        cx1 = min(cx0 + block_x, rx1)
                        region_output[
                            :, :, cy0 - ry0 : cy1 - ry0, cx0 - rx0 : cx1 - rx0
                        ] = self._render_content_overlap(
                            (rz0, rz1, cy0, cy1, cx0, cx1),
                            region_contributors,
                            blend_channels,
                        )
                blended_regions += 1
                continue
            if match_roi_layers:
                depth_contributors: dict[
                    int, list[tuple[int, tuple[int, int, int]]]
                ] = {}
                for contributor in region_contributors:
                    level = int(self._tile_depth_indices[contributor[0]])
                    depth_contributors.setdefault(level, []).append(contributor)
                fused = np.zeros(
                    (int(self.channels), rz1 - rz0, ry1 - ry0, rx1 - rx0),
                    dtype=np.float32,
                )
                weight = np.zeros(
                    (
                        1
                        if all(
                            self._tile_channel_nonzero[p, c]
                            for p, _ in region_contributors
                            for c in range(int(self.channels))
                        )
                        else int(self.channels),
                        *fused.shape[1:],
                    ),
                    dtype=np.float32,
                )
                for layer_contributors in depth_contributors.values():
                    layer, layer_weight = self._accumulate_fusion_tiles(
                        region, layer_contributors, direct=direct
                    )
                    for c in blend_channels:
                        weight_channel = 0 if layer_weight.shape[0] == 1 else c
                        weights = layer_weight[weight_channel : weight_channel + 1]
                        values = layer[c : c + 1]
                        _normalize_block(values, weights, values)
                        self._match_fusion_depth(
                            layer_contributors[0][0], values, weights, channel=c
                        )
                        values *= weights
                        fused[c : c + 1] += values
                        if weight.shape[0] != 1 or c == blend_channels[0]:
                            weight[0 if weight.shape[0] == 1 else c] += weights[0]
                    del layer, layer_weight
            else:
                fused, weight = self._accumulate_fusion_tiles(
                    region, region_contributors, match_depth=True, direct=direct
                )

            if direct:
                for c in blend_channels:
                    weight_channel = 0 if weight.shape[0] == 1 else c
                    _normalize_block(
                        fused[c : c + 1],
                        weight[weight_channel : weight_channel + 1],
                        region_output[c : c + 1],
                    )
            elif output.dtype == np.dtype(np.float32):
                _normalize_block(fused, weight, fused)
                region_output[:] = fused
            else:
                _normalize_block(fused, weight, output, rz0 - z0, ry0 - y0, rx0 - x0)
            del fused, weight
            blended_regions += 1

        selection = (
            t,
            slice(None),
            slice(z0, z1),
            slice(y0, y1),
            slice(x0, x1),
        )
        return selection, output, direct_regions, blended_regions

    def _fuse_by_blocks(self) -> None:
        """Fuse all timepoints into the global fused store using bounded block writes.

        Returns
        -------
        None
            Writes into `self.fused_ts`.

        Raises
        ------
        RuntimeError
            If fusion prerequisites are not initialized.
        """
        if (
            self.fused_ts is None
            or self.write_block_shape is None
            or self.offset_um is None
            or self.padded_shape is None
        ):
            raise RuntimeError(
                "Fusion not initialized: compute fused space and create output store first."
            )

        n_t = int(self.time_dim)
        tiles_by_time = self._tiles_by_time
        tile_shapes = self._tile_shapes

        z_step = int(self.write_block_shape[2])
        pad_z, pad_y, pad_x = (
            int(self.padded_shape[0]),
            int(self.padded_shape[1]),
            int(self.padded_shape[2]),
        )

        dz_um, dy_um, dx_um = self._pixel_size
        off_z_um, off_y_um, off_x_um = self.offset_um

        pending_writes: deque[Any] = deque()
        direct_regions = 0
        blended_regions = 0
        empty_blocks = 0

        def queue_write(selection: Any, value: np.ndarray) -> None:
            """Issue one bounded asynchronous output write.

            Parameters
            ----------
            selection : Any
                Destination TensorStore region for an asynchronous write.
            value : np.ndarray
                Rendered output block retained until its asynchronous write completes.
            """
            pending_writes.append(self.fused_ts[selection].write(value))
            if len(pending_writes) >= self.max_in_flight_writes:
                pending_writes.popleft().result()

        block_layout: list[tuple[int, int, int, int]] = []
        spatial_blocks = 0
        for z0 in range(0, pad_z, z_step):
            z1 = min(z0 + z_step, pad_z)
            block_y, block_x = self._fusion_block_shape(z1 - z0, pad_y, pad_x)
            block_layout.append((z0, z1, block_y, block_x))
            spatial_blocks += math.ceil(pad_y / block_y) * math.ceil(pad_x / block_x)
        chunk_total = n_t * int(self.channels) * spatial_blocks

        scale_bar = tqdm(
            total=n_t,
            desc="scale0",
            leave=True,
            unit="timepoint",
        )
        chunk_bar = tqdm(
            total=chunk_total,
            desc="scale0 chunks",
            leave=False,
            unit="chunk",
        )
        render_workers = 1 if self.content_aware else max(1, int(self._max_workers))
        pending_renders: set[Future[Any]] = set()

        def collect_rendered(done: set[Future[Any]]) -> None:
            """Queue completed block writes and update observable statistics.

            Parameters
            ----------
            done : set[Future[Any]]
                Completed futures whose results are collected and checked.
            """
            nonlocal direct_regions, blended_regions
            for future in done:
                selection, value, direct_count, blended_count = future.result()
                queue_write(selection, value)
                direct_regions += int(direct_count)
                blended_regions += int(blended_count)
                chunk_bar.update(int(self.channels))

        with ThreadPoolExecutor(max_workers=render_workers) as render_executor:
            for t in range(n_t):
                offsets_t: list[tuple[int, tuple[int, int, int]]] = []
                for tile_index in tiles_by_time[t]:
                    if not any(
                        self._tile_channel_nonzero[tile_index, c]
                        for c in range(int(self.channels))
                    ):
                        continue
                    z_um, y_um, x_um = self._tile_positions[tile_index]
                    oz = int(np.round((z_um - off_z_um) / dz_um))
                    oy = int(np.round((y_um - off_y_um) / dy_um))
                    ox = int(np.round((x_um - off_x_um) / dx_um))
                    offsets_t.append((tile_index, (oz, oy, ox)))

                for z0, z1, block_y, block_x in block_layout:
                    slab_tiles = [
                        (tile, offset)
                        for tile, offset in offsets_t
                        if offset[0] + tile_shapes[tile][0] > z0 and offset[0] < z1
                    ]
                    for y0 in range(0, pad_y, block_y):
                        y1 = min(y0 + block_y, pad_y)
                        row_tiles = [
                            (tile, offset)
                            for tile, offset in slab_tiles
                            if offset[1] + tile_shapes[tile][1] > y0 and offset[1] < y1
                        ]
                        for x0 in range(0, pad_x, block_x):
                            x1 = min(x0 + block_x, pad_x)
                            overlapping = [
                                (tile_index, offset)
                                for tile_index, offset in row_tiles
                                if offset[2] + tile_shapes[tile_index][2] > x0
                                and offset[2] < x1
                            ]
                            if not overlapping:
                                empty_blocks += 1
                                chunk_bar.update(int(self.channels))
                                continue
                            pending_renders.add(
                                render_executor.submit(
                                    self._render_fusion_block,
                                    t,
                                    (z0, z1, y0, y1, x0, x1),
                                    overlapping,
                                )
                            )
                            if len(pending_renders) >= render_workers:
                                done, pending_renders = wait(
                                    pending_renders,
                                    return_when=FIRST_COMPLETED,
                                )
                                collect_rendered(done)

                while pending_renders:
                    done, pending_renders = wait(
                        pending_renders,
                        return_when=FIRST_COMPLETED,
                    )
                    collect_rendered(done)
                while pending_writes:
                    pending_writes.popleft().result()
                scale_bar.update()

        while pending_writes:
            pending_writes.popleft().result()

        chunk_bar.close()
        scale_bar.close()
        self._fusion_stats = {
            "direct_regions": direct_regions,
            "blended_regions": blended_regions,
            "empty_blocks": empty_blocks,
        }
        if self._debug:
            print(
                "[fusion] regions: "
                f"direct={direct_regions}, blended={blended_regions}, "
                f"empty={empty_blocks}, render_workers={render_workers}"
            )

    def _write_multiscales(self) -> None:
        """Downsample successive scales in parallel, storage-aligned blocks.

        Returns
        -------
        None
            No value is returned.
        """
        previous_factor = 1
        for level, factor in enumerate(self.multiscale_factors, start=1):
            factor = int(factor)
            if factor > previous_factor and factor % previous_factor == 0:
                inp = self._multiscale_arrays[str(level - 1)]
                relative_factor = factor // previous_factor
            else:
                inp = self._multiscale_arrays["0"]
                relative_factor = factor

            out = self._multiscale_arrays[str(level)]
            z_factor = 1 if self._is_2d else relative_factor
            out_z, out_y, out_x = (int(value) for value in out.shape[-3:])
            block_z = min(out_z, max(1, int(self.write_block_shape[2])))
            block_y = min(out_y, max(1, int(self.chunk_y)))
            block_x = min(out_x, max(1, int(self.chunk_x)))

            chunk_total = (
                int(self.time_dim)
                * int(self.channels)
                * math.ceil(out_z / block_z)
                * math.ceil(out_y / block_y)
                * math.ceil(out_x / block_x)
            )
            scale_bar = tqdm(
                total=int(self.time_dim),
                desc=f"scale{level}",
                leave=True,
                unit="timepoint",
            )
            chunk_bar = tqdm(
                total=chunk_total,
                desc=f"scale{level} chunks",
                leave=False,
                unit="chunk",
            )

            def write_block(
                t: int,
                c: int,
                z0: int,
                z1: int,
                y0: int,
                y1: int,
                x0: int,
                x1: int,
            ) -> None:
                """Read, downsample, and write one output-aligned block.

                All workers finish before the multiscale level loop advances.

                Parameters
                ----------
                t : int
                    Output timepoint index.
                c : int
                    Output channel index.
                z0 : int
                    Inclusive Z bound of the output block.
                z1 : int
                    Exclusive Z bound of the output block.
                y0 : int
                    Inclusive Y bound of the output block.
                y1 : int
                    Exclusive Y bound of the output block.
                x0 : int
                    Inclusive X bound of the output block.
                x1 : int
                    Exclusive X bound of the output block.
                """
                slab = (
                    inp[  # noqa: B023
                        t,
                        c,
                        slice(
                            z0 * z_factor,  # noqa: B023
                            min(int(inp.shape[2]), z1 * z_factor),  # noqa: B023
                        ),
                        slice(
                            y0 * relative_factor,  # noqa: B023
                            min(int(inp.shape[3]), y1 * relative_factor),  # noqa: B023
                        ),
                        slice(
                            x0 * relative_factor,  # noqa: B023
                            min(int(inp.shape[4]), x1 * relative_factor),  # noqa: B023
                        ),
                    ]
                    .read()
                    .result()
                )
                if self.multiscale_downsample == "stride":
                    down = slab[
                        ::z_factor,  # noqa: B023
                        ::relative_factor,  # noqa: B023
                        ::relative_factor,  # noqa: B023
                    ]
                else:
                    reduce_block = (
                        z_factor,  # noqa: B023
                        relative_factor,  # noqa: B023
                        relative_factor,  # noqa: B023
                    )
                    if USING_GPU:
                        down = cp.asnumpy(
                            block_reduce(
                                cp.asarray(slab),
                                block_size=reduce_block,
                                func=cp.mean,
                            )
                        )
                    else:
                        down = cpu_block_reduce(
                            slab, block_size=reduce_block, func=np.mean
                        )
                out[  # noqa: B023
                    t,
                    c,
                    slice(z0, z1),
                    slice(y0, y1),
                    slice(x0, x1),
                ].write(
                    down[: z1 - z0, : y1 - y0, : x1 - x0].astype(
                        self.output_dtype,
                        copy=False,
                    )
                ).result()

            workers = max(1, int(self._max_workers))
            pending: set[Future[Any]] = set()

            def collect_completed(done: set[Future[Any]]) -> None:
                """Propagate worker failures and advance the transient bar.

                All workers finish before the multiscale level loop advances.

                Parameters
                ----------
                done : set[Future[Any]]
                    Completed futures whose results are collected and checked.
                """
                for future in done:
                    future.result()
                    chunk_bar.update()  # noqa: B023

            with ThreadPoolExecutor(max_workers=workers) as executor:
                for t in range(int(self.time_dim)):
                    for c in range(int(self.channels)):
                        for z0 in range(0, out_z, block_z):
                            z1 = min(z0 + block_z, out_z)
                            for y0 in range(0, out_y, block_y):
                                y1 = min(y0 + block_y, out_y)
                                for x0 in range(0, out_x, block_x):
                                    x1 = min(x0 + block_x, out_x)
                                    pending.add(
                                        executor.submit(
                                            write_block,
                                            t,
                                            c,
                                            z0,
                                            z1,
                                            y0,
                                            y1,
                                            x0,
                                            x1,
                                        )
                                    )
                                    if len(pending) >= workers:
                                        done, pending = wait(
                                            pending,
                                            return_when=FIRST_COMPLETED,
                                        )
                                        collect_completed(done)
                    while pending:
                        done, pending = wait(
                            pending,
                            return_when=FIRST_COMPLETED,
                        )
                        collect_completed(done)
                    scale_bar.update()

            chunk_bar.close()
            scale_bar.close()
            previous_factor = factor

    def run(self) -> None:
        """Execute the full registration + fusion pipeline.

        Returns
        -------
        None
            Writes the fused NGFF store to:
            `{output_dir}/{stem}_fused.ome.zarr`

        Raises
        ------
        RuntimeError
            If required intermediate computations fail.
        """
        self._depth_histogram_maps.clear()
        self._depth_intensity_report = None
        reuse_registered = getattr(
            self,
            "_reuse_registered_roi_placements",
            False,
        )
        if reuse_registered:
            print("Reusing registered full-fusion tile placements for ROI fusion.")
            self.global_offsets = np.zeros(
                (len(self._tile_positions), 3),
                dtype=np.float64,
            )
        else:
            self.register_with_retries()

        if not reuse_registered:
            self._tile_positions = [
                tuple(np.array(pos) + off * np.array(self._pixel_size))
                for pos, off in zip(
                    self._tile_positions, self.global_offsets, strict=False
                )
            ]

        self._compute_fused_image_space()
        if self.normalize_depth_intensity:
            self.match_depth_histograms()

        gc.collect()
        if USING_GPU and cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

        self._pad_to_multiscale_multiple()

        omezarr = self.output_dir / f"{self.acquisition_name}_fused.ome.zarr"
        self.fused_ts, self.write_block_shape = self._prepare_fused_image(omezarr)
        self._fuse_by_blocks()
        self._write_multiscales()
        report_path = (
            self.processing_state.path.parent
            / f"{self.acquisition_name}_depth_histograms.json"
        )
        report_path.write_text(
            json.dumps(self._depth_intensity_report or {"enabled": False}, indent=2)
        )
        if not reuse_registered:
            self.processing_state.complete_registration(
                self.data,
                fused_path=omezarr,
                tiles=(
                    {
                        "time_index": int(self._tile_time_indices[tile_index]),
                        "position_index": int(
                            self._tile_source_position_indices[tile_index]
                        ),
                        "origin_zyx_um": list(round_spatial_values(tile_position)),
                    }
                    for tile_index, tile_position in enumerate(self._tile_positions)
                ),
            )
        else:
            # A cropped rendering reuses the full registered placement, but
            # its artifact may now live in another output directory.
            self.processing_state.complete_registration(
                self.data,
                fused_path=omezarr,
                tiles=self.processing_state.registration(self.data)["tiles"],
            )
