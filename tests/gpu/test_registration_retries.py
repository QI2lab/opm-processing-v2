"""Real CuPy/cuCIM pair measurements and adaptive registration retries."""

import numpy as np
import pytest

from opm_processing.imageprocessing.tilefusion import _infer_registration_limits

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("cupy_gpu")]


@pytest.mark.parametrize("signal", [True, False])
def test_failed_roi_refinement_keeps_registered_spacing(
    registration_pair, shifted_slab_pair, signal, capsys
):
    """Refine one real pair and preserve direct and indirect parent spacing on empty slabs."""
    pair = shifted_slab_pair((64, 160, 88), 51, (-7, -40, 8), seed=20261017)
    empty = np.zeros_like(pair.volumes[0])
    volumes = [*pair.volumes, empty, empty] if signal else [empty] * 4
    positions = [(i * 51 * pair.spacing[0], 0, 0) for i in range(4)]
    fusion = registration_pair(volumes, positions, ssim_window=7)
    fusion._roi_global_pairs = {(0, 1): "direct", (1, 2): "direct", (2, 3): "indirect"}
    for _ in range(2):
        fusion.register_with_retries()
        assert "disconnected" not in capsys.readouterr().out
        assert set(fusion.optimized_pairwise_metrics) == ({(0, 1)} if signal else set())
        assert fusion.inherited_pairs == {
            key: kind
            for key, kind in fusion._roi_global_pairs.items()
            if key not in fusion.optimized_pairwise_metrics
        }
        if signal:
            np.testing.assert_allclose(fusion.global_offsets[1], pair.expected, atol=1)
        else:
            np.testing.assert_array_equal(fusion.global_offsets, 0)
        np.testing.assert_allclose(
            np.diff(fusion.global_offsets[1:], axis=0), 0, atol=1e-10
        )
        record = fusion.processing_state.registration(fusion.data)
        assert record["inherited_pairs"]["1,2"] == "direct"
        assert record["inherited_pairs"]["2,3"] == "indirect"
        assert set(record["pairwise_metrics"]) == ({"0,1"} if signal else set())


@pytest.mark.unit
@pytest.mark.parametrize("failed_retry", [False, True])
def test_selective_registration_reads_only_target_pair_and_preserves_raw_outliers(
    tile_fusion, aperiodic_registration_object, monkeypatch, failed_retry
):
    """Read selected pairs while preserving raw links outside the selection."""
    specimen = aperiodic_registration_object((1, 16, 16), seed=481)[None].astype(
        np.float32
    )
    source_tiles = [specimen.copy() for _ in range(6)]
    if failed_retry:
        source_tiles[5] = aperiodic_registration_object((1, 16, 16), seed=482)[
            None
        ].astype(np.float32)
    raw = {
        (0, 1): (0, 2, 3, 0.99),
        (3, 4): (0, 1, 2, 0.99),
        (3, 5): (0, 7, 1, 0.8),  # A prior global outlier remains available.
        (4, 5): (0, 8, 8, 0.99),  # This stale target must be replaced or removed.
    }
    fusion = tile_fusion(
        source_tiles,
        [(0, 0, 0)] * 6,
        time_indices=(0, 0, 0, 1, 1, 1),
        downsample_factors=(1, 1, 1),
        ssim_window=3,
        threshold=0.7,
        max_registration_shift_zyx=(0, 8, 8),
    )
    fusion._tile_support_zy = [np.ones((1, 16), np.float32)] * 6
    fusion.pairwise_metrics = raw.copy()
    fusion.optimized_pairwise_metrics = {(0, 1): raw[0, 1], (3, 4): raw[3, 4]}
    fusion._rejected_registration_links = {(0, 2): ((0, 10, 0), (0, 8, 8), 0.6)}
    fusion._registration_pair_sampling = {(0, 1): (1, 2, 2)}
    reads = []
    read_patch = fusion._read_registration_patch

    def read(tile, *args):
        """Record which source tiles are read for a selective retry."""
        reads.append(tile)
        assert tile in (4, 5)
        return read_patch(tile, *args)

    monkeypatch.setattr(fusion, "_read_registration_patch", read)
    fusion.refine_tile_positions_with_cross_correlation(pairs_to_register={(4, 5)})
    assert sorted(reads) == [4, 5]
    assert {
        pair: value for pair, value in fusion.pairwise_metrics.items() if pair != (4, 5)
    } == {pair: value for pair, value in raw.items() if pair != (4, 5)}
    assert fusion._registration_pair_sampling[0, 1] == (1, 2, 2)
    assert fusion._rejected_registration_links[0, 2][2] == 0.6
    if failed_retry:
        assert (4, 5) not in fusion.pairwise_metrics
    else:
        np.testing.assert_allclose(
            fusion.pairwise_metrics[4, 5][:3], (0, 0, 0), atol=1e-6
        )
        assert fusion.pairwise_metrics[4, 5][3] == pytest.approx(1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "depth_error,retries,automatic,context_limit",
    [
        (15, 2, True, None),
        (16, 2, True, None),
        (15, 0, True, None),
        (15, 2, False, None),
        (15, 2, True, (17, 160, 88)),
        (15, 2, True, (13, 160, 88)),
    ],
    ids=(
        "15px",
        "16px",
        "no-retries",
        "explicit-limits",
        "within-read-context",
        "outside-read-context",
    ),
)
def test_real_depth_peak_outside_guard_band_is_remeasured_and_recovered(
    registration_pair,
    shifted_slab_pair,
    depth_error,
    retries,
    automatic,
    context_limit,
):
    """Recover a known physical drift only when retries and automatic limits permit it."""
    pair = shifted_slab_pair((64, 160, 88), 51, (-depth_error, -40, 8), seed=20261017)
    limits = _infer_registration_limits(
        pair.positions,
        [volume.shape for volume in pair.volumes],
        pair.spacing,
        (3, 2, 2),
        30,
    )
    fusion = registration_pair(
        pair.volumes,
        pair.positions,
        ssim_window=7,
        max_registration_shift_zyx=None if automatic else limits[0, 1],
        registration_context_limit_zyx=context_limit,
        registration_retries=retries,
        optimization_rel_threshold=0.5,
        optimization_abs_threshold=1.5,
        channel_to_use=0,
        reverse_stage_y=True,
        reverse_stage_z=True,
    )
    assert fusion.max_registration_shift_zyx[0] == 13
    fusion.register_with_retries()
    if (
        automatic
        and retries
        and (context_limit is None or depth_error < context_limit[0])
    ):
        assert fusion._registration_retry_count >= 1
        np.testing.assert_allclose(
            fusion.pairwise_metrics[0, 1][:3], pair.expected, atol=1
        )
        np.testing.assert_allclose(fusion.global_offsets[1], pair.expected, atol=1)
    else:
        assert fusion._registration_retry_count == 0
        assert (0, 1) not in fusion.pairwise_metrics
        np.testing.assert_array_equal(fusion.global_offsets, np.zeros((2, 3)))
    if context_limit is not None:
        assert all(
            measured <= available
            for measured, available in zip(
                fusion.max_registration_shift_zyx, context_limit, strict=True
            )
        )
