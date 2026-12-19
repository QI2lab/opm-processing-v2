"""Minimal numerical fusion operators with explicitly supplied geometry and data."""

from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
import tensorstore as ts

from opm_processing.imageprocessing.tilefusion import (
    TileFusion,
)


@pytest.fixture
def tile_fusion(tmp_path, acquisition_factory):
    """Construct real fusion inputs with native geometry and durable ROI records."""
    from opm_processing.dataio.position_collection import (
        create_variable_position_collection,
    )
    from opm_processing.dataio.processing_state import ProcessingState

    identifiers = count()

    def create(
        tiles,
        positions,
        *,
        spacing=(1, 1, 1),
        time_indices=None,
        time_interval_s=None,
        **options,
    ):
        """Persist Cartesian unit objects as physically sized cropped scan tiles."""
        times = [0] * len(tiles) if time_indices is None else time_indices
        projection = all(tile.shape[-3] == 1 for tile in tiles)
        pixel = spacing[1]
        z_bin = round(spacing[0] / pixel)
        np.testing.assert_allclose(
            spacing, (pixel * z_bin, pixel, pixel), rtol=0, atol=1e-12
        )
        native_shapes, records, counts = [], [], {}
        for tile, time in zip(tiles, times, strict=True):
            z, y, x = tile.shape[-3:]
            rows = y if projection else 2 * z * z_bin
            crop = 0 if projection else int(np.ceil(rows * np.cos(np.pi / 6)))
            native = (1 if projection else y + crop, rows, x)
            position = counts.get(time, 0)
            counts[time] = position + 1
            native_shapes.append(native)
            records.append(
                {
                    "time_index": time,
                    "position_index": position,
                    "skewed_shape_syx": native,
                    "skewed_bounds_sx": (0, native[0], 0, x),
                    "deskew_crop_yx": (crop, crop + y, 0, x),
                }
            )
        native_shape = np.max(native_shapes, axis=0).tolist()
        fullest_time = max(counts, key=counts.get)
        source_positions = [
            positions[index] for index, time in enumerate(times) if time == fullest_time
        ]
        stem = f"fusion_{next(identifiers)}"
        # The prescribed Cartesian tiles are the only pixel inputs to this operator.
        source = acquisition_factory(
            shape=(
                max(times) + 1,
                max(counts.values()),
                tiles[0].shape[0],
                *native_shape,
            ),
            name=stem,
            mode="projection" if projection else "mirror",
            pixel_size_um=pixel,
            scan_axis_step_um=pixel,
            stage_positions_zxy=source_positions,
        )
        path = tmp_path / f"{stem}_deskewed.ome.zarr"
        collection = create_variable_position_collection(
            path,
            [(1, *tile.shape) for tile in tiles],
            spacing,
            spatial_origins_zyx_um=positions,
            dtype=tiles[0].dtype,
            time_interval_s=time_interval_s,
        )
        state = ProcessingState.create(
            tmp_path / f"{stem}.processing.json", source.path
        )
        state.initialize_run(
            path,
            configuration={"crop_after_deskew": True},
            roi_series=records,
            overwrite=True,
        )
        for array, tile, record in zip(collection.arrays, tiles, records, strict=True):
            array.write(tile[None]).result()
            time, position = record["time_index"], record["position_index"]
            for channel in range(tile.shape[0]):
                state.complete_channel(
                    path, time, position, channel, is_zero=not np.any(tile[channel])
                )
            state.complete_tile(path, time, position)
        return TileFusion(
            path,
            **{
                "blend_pixels": (0, 0, 0),
                "downsample_factors": (1, 1, 1),
                "ssim_window": 3,
                "max_workers": 1,
                "multiscale_factors": (),
                "resolution_multiples": ((1, 1, 1),),
                "normalize_depth_intensity": False,
                **options,
            },
        )

    return create


@pytest.fixture
def block_fusion(tile_fusion):
    """Configure bounded block writes shared by mask and channel-weight tests."""

    def create(
        tiles,
        positions,
        shape,
        *,
        support=None,
        present=None,
        block_shape=None,
        output_dtype=np.uint16,
        time_indices=None,
        profiles=None,
        x_profile=None,
        y_profile=None,
        max_workers=1,
        max_in_flight_writes=1,
        fusion_ram_fraction=1,
        chunk_shape_yx=None,
        content_aware=False,
    ):
        """Build a fusion operator from prescribed pixels, support and geometry."""
        fusion = tile_fusion(
            tiles,
            positions,
            time_indices=time_indices,
            max_workers=max_workers,
            max_in_flight_writes=max_in_flight_writes,
            fusion_ram_fraction=fusion_ram_fraction,
            chunk_shape_yx=shape[1:] if chunk_shape_yx is None else chunk_shape_yx,
            content_aware=content_aware,
        )
        fusion.offset_um, fusion.padded_shape = (0, 0, 0), shape
        fusion.output_dtype = np.dtype(output_dtype)
        fusion.fused_ts, fusion.write_block_shape = fusion._prepare_fused_image(
            fusion.output_dir / f"{fusion.acquisition_name}_fused.ome.zarr"
        )
        if block_shape is not None:
            fusion.write_block_shape = block_shape
        fusion._tile_support_zy = (
            [np.ones(tile.shape[-3:-1], np.float32) for tile in tiles]
            if support is None
            else [support] * len(tiles)
            if isinstance(support, np.ndarray) and support.ndim == 2
            else support
        )
        if present is not None:
            fusion._tile_channel_nonzero = present
        if profiles is not None:
            fusion._tile_profiles = profiles
        else:
            for _z_weights, y_weights, x_weights in fusion._tile_profiles:
                if y_profile is not None:
                    y_weights[:] = y_profile
                if x_profile is not None:
                    x_weights[:] = x_profile
        return fusion

    return create


@pytest.fixture
def retry_fusion(tile_fusion):
    """Provide a controlled registration graph with independently specified links."""
    limits = {
        (0, 1): (13, 198, 33),
        (1, 2): (13, 198, 33),
        (3, 4): (9, 202, 31),
        (4, 5): (9, 202, 31),
    }
    fusion = tile_fusion(
        [np.ones((2, 1, 16, 16), np.uint16)] * 6,
        [(0, 0, 0)] * 6,
        time_indices=(0, 0, 0, 1, 1, 1),
        max_registration_shift_zyx=(13, 202, 33),
        registration_retries=2,
        downsample_factors=(3, 5, 5),
        ssim_window=15,
        channel_to_use=1,
        threshold=0.7,
        optimization_rel_threshold=0.5,
        optimization_abs_threshold=1.5,
    )
    fusion._automatic_registration_limits = True
    fusion._pair_registration_limits = limits.copy()
    fusion._initial_pair_registration_limits = limits.copy()
    fusion._registration_pair_sampling = dict.fromkeys(limits, (1, 5, 5))
    return fusion


@pytest.fixture
def projection_fusion(tmp_path):
    """Share projection geometry and native TensorStore arrays for chunk tests."""
    from opm_processing.imageprocessing.maxtilefusion import MaxTileFusion

    def create(tiles, positions, shape, *, chunk_size=3, zero_channels=None):
        """Build a bounded projection fuser from explicit TCZYX camera data."""
        fusion = MaxTileFusion(
            ts_dataset=tuple(ts.array(tile) for tile in tiles),
            tile_positions=np.asarray(positions, float),
            output_path=tmp_path / "projection_fused.ome.zarr",
            pixel_size=(1, 1),
            blend_pixels=(0, 0),
            chunk_size=chunk_size,
            padding_multiple=1,
            reverse_stage_y=False,
            zero_channels=zero_channels,
        )
        assert fusion.fused_shape == shape
        return fusion

    return create


@pytest.fixture
def weighted_fusion_case(strided, shared, partial):
    """Provide affine photon fields and prescribed scalar mixing/coverage truths."""
    first = np.arange(3 * 4 * 5 * 10, dtype=np.float32).reshape(3, 4, 5, 10)
    first[0, 1, 1, 1] = 0
    first[0, 1, 1, 3] = -20
    first[1, 1, 1, 1] = 90000
    second = first * np.float32(0.5) + np.float32(10)
    crop = np.s_[:, 1:3, 1:4, 1:9:2] if strided else np.s_[:, 1:3, 1:4, 1:5]
    source_views = (first[crop], second[crop])
    present = (
        (np.ones(3, bool), np.ones(3, bool))
        if shared
        else (np.asarray((True, True, False)), np.asarray((True, False, True)))
    )
    support = np.asarray(((True, False, True), (False, True, True)))
    if partial:
        support = support.astype(np.float32)
        support[0, 0] = 0.5
        for pixels in source_views:
            pixels[:, 0, 0] *= np.float32(0.5)
    z_weights = np.asarray((0.5, 1), np.float32)
    y_weights = np.asarray((1, 0.25, 0.5), np.float32)
    x_weights = np.asarray((1, 0.5, 0.25, 1), np.float32)
    accumulated = np.zeros((3, 4, 7, 10), np.float32)
    weights = np.zeros((1 if shared else 3, *accumulated.shape[1:]), np.float32)
    selection = np.s_[:, 1:3, 2:5, 3:7]
    source_origin = (0, 0, 0) if strided else (1, 1, 1)
    coverage_factor = np.float32(0.5 if partial else 1)
    unit_weights = (1,) if shared else (1, 0.5, 0.5)
    half_weights = (0.5,) if shared else (0.5, 0.25, 0.25)
    probes = (
        (
            (1, 2, 3),
            (5, 67505, 350.75) if shared else (5, 90000, 240.5),
            (5, 65535, 350) if shared else (5, 65535, 240),
            unit_weights,
            coverage_factor,
        ),
        (
            (1, 4, 3),
            (65.75, 215.75, 365.75) if shared else (65.75, 281, 250.5),
            (65, 215, 365) if shared else (65, 281, 250),
            half_weights,
            1,
        ),
        (
            (2, 3, 3),
            (95.75, 245.75, 395.75) if shared else (95.75, 321, 270.5),
            (95, 245, 395) if shared else (95, 321, 270),
            half_weights,
            1,
        ),
        (
            (2, 4, 6),
            ((107.75, 257.75, 407.75) if shared else (107.75, 337, 278.5))
            if strided
            else ((105.5, 255.5, 405.5) if shared else (105.5, 334, 277)),
            ((107, 257, 407) if shared else (107, 337, 278))
            if strided
            else ((105, 255, 405) if shared else (105, 334, 277)),
            unit_weights,
            1,
        ),
    )
    untouched = np.ones(accumulated.shape[1:], bool)
    untouched[selection[1:]] = False
    return SimpleNamespace(
        first=first,
        second=second,
        source_views=source_views,
        present=present,
        support=support,
        z_weights=z_weights,
        y_weights=y_weights,
        x_weights=x_weights,
        accumulated=accumulated,
        weights=weights,
        origin_sum=(5, 67505, 350.75) if shared else (5, 45000, 120.25),
        coverage_factor=coverage_factor,
        negative_x=1 if strided else 2,
        negative_sum=-5 if strided else -2.5,
        negative_weight=0.5 if strided else 0.25,
        probes=probes,
        untouched=untouched,
        source_origin=source_origin,
    )
