"""Analytical checks for deskew interpolation and tile boundaries."""

import numpy as np
import pytest
import tensorstore as ts

from opm_processing.imageprocessing.opmtools import (
    deskew_coverage,
    deskew_row,
    orthogonal_deskew,
)
from opm_processing.process import deskew_channel_writer


@pytest.mark.unit
@pytest.mark.parametrize(
    "deskew_field",
    [(kind, step) for kind in ("constant", "y", "z") for step in (0.23, 0.4, 1.2)],
    indirect=True,
)
def test_deskew_recovers_analytic_fluorescence(deskew_field, deskew_analytic_truth):
    """Preserve linear laboratory fields with the 30-degree photon-volume Jacobian."""
    case = deskew_field
    actual = orthogonal_deskew(case.data, **case.geometry, downsample_factor=1)
    expected, interior = deskew_analytic_truth(actual.shape)
    assert interior.any()
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual[interior], expected[interior], rtol=8e-7, atol=0)
    np.testing.assert_array_equal(actual[..., case.data.shape[2] :], 0)


@pytest.mark.unit
@pytest.mark.parametrize("factor", [1, 2, 3, 20])
@pytest.mark.parametrize("deskew_field", [("x", 0.4)], indirect=True)
def test_deskew_x_ramp_retains_partial_z_bins(deskew_field, factor, deskew_roundoff):
    """Keep every Z bin and its full divisor, including a partly supported last bin."""
    case = deskew_field
    actual = orthogonal_deskew(case.data, **case.geometry, downsample_factor=factor)
    support = deskew_coverage(
        case.data.shape, actual.shape, **case.geometry, downsample_factor=factor
    )
    ramp = np.pad(case.data[0, 0], (0, actual.shape[-1] - case.data.shape[-1]))
    np.testing.assert_allclose(
        actual, support[..., None] * ramp * (2 / case.step), **deskew_roundoff
    )
    if factor in (3, 20):
        assert np.any(actual[-1] > 0)
    np.testing.assert_array_equal(actual[:, 0], 0)


@pytest.mark.unit
@pytest.mark.parametrize("factor", [1, 2, 3, 20])
@pytest.mark.parametrize(
    "deskew_field, supported_y, width",
    [
        (("constant", 0.115, (4, 4, 1)), (2, 3, 4), 8),
        (("constant", 0.23, (4, 4, 1)), (2, 4, 6), 12),
    ],
    indirect=["deskew_field"],
)
def test_constant_box_has_prescribed_coverage(
    deskew_field, factor, supported_y, width, deskew_roundoff
):
    """Retain a known constant box's three interior rows and zero every other cell.

    At 30 degrees, four detector rows span exactly two laboratory-Z samples.
    Z=0 has its following foot outside the sensor. At Z=1, projecting onto
    the two acquired planes leaves both detector feet within [0,3) only at
    the three prescribed Y coordinates. This supplies a complete analytical
    image, independent of the production mapper used by workflow fixtures.
    """
    case = deskew_field
    actual = orthogonal_deskew(case.data, **case.geometry, downsample_factor=factor)
    shape = (2 if factor == 1 else 1, width, 4)
    assert actual.shape == shape
    coverage = np.zeros(shape[:2], np.float32)
    coverage[1 if factor == 1 else 0, supported_y] = np.float32(1 / factor)
    expected = np.zeros(shape, np.float32)
    expected[..., 0] = coverage * np.float32(0.24 * 2 / case.step)
    np.testing.assert_allclose(actual, expected, **deskew_roundoff)
    np.testing.assert_array_equal(
        deskew_coverage(
            case.data.shape, shape, **case.geometry, downsample_factor=factor
        ),
        coverage,
    )


@pytest.mark.unit
@pytest.mark.parametrize("step_um", [0.23, 0.4, 1.2])
@pytest.mark.parametrize("point", [(4, 20), (8, 30), (12, 40)])
def test_source_rows_are_perpendicular_projections(
    step_um, point, simulation_parameters
):
    """Recover both feet and their distance weights from independent dot products."""
    microscope = simulation_parameters["microscope"]
    theta = np.deg2rad(microscope["angle_deg"])
    step = step_um / microscope["pixel_size_um"]
    tangent, normal = (
        np.array([np.sin(theta), np.cos(theta)]),
        np.array([np.cos(theta), -np.sin(theta)]),
    )
    valid, before, row0, row1, a, b, c, d = deskew_row(
        *point, 48, 64, 32, step, np.tan(theta), np.sin(theta), np.cos(theta)
    )
    assert valid
    origins = np.column_stack((np.zeros(2), np.array([before, before + 1]) * step))
    projected = (point - origins) @ tangent
    feet = origins + projected[:, None] * tangent
    np.testing.assert_allclose((point - feet) @ tangent, 0, atol=2e-14)
    weights = 1 - np.abs((point - feet) @ normal) / (step * np.sin(theta))
    rows = np.floor(projected).astype(int)
    np.testing.assert_array_equal([row0, row1], rows)
    fraction = projected - rows
    expected = weights[:, None] * np.column_stack((fraction, 1 - fraction))
    np.testing.assert_allclose([[c, d], [a, b]], expected, atol=5e-8, rtol=0)
    np.testing.assert_allclose(a + b + c + d, 1, rtol=1e-7)


@pytest.mark.unit
@pytest.mark.parametrize("factor", [1, 2, 3, 20])
@pytest.mark.parametrize("reverse, crop_scan", [(False, 7), (True, 11)])
@pytest.mark.parametrize(
    "deskew_field",
    [("constant", 0.4, (48, 97, 41)), ("affine", 1.2, (48, 97, 41))],
    indirect=True,
)
def test_scan_chunk_deskew_matches_global_grid(
    deskew_field,
    deskew_output,
    deskew_analytic_truth,
    deskew_roundoff,
    factor,
    reverse,
    crop_scan,
):
    """Match scan-core processing to the full grid and independent affine truth."""
    case = deskew_field
    storage, output = deskew_output
    options = dict(
        **case.geometry, downsample_factor=factor, reverse_deskewed_z=reverse
    )
    whole = orthogonal_deskew(case.data, **options)
    tiled = orthogonal_deskew(case.data, **options, out=output)
    assert tiled is output
    np.testing.assert_array_equal(tiled, whole)
    target = ts.array(np.full(whole.shape, np.nan, np.float32))
    consume, _ = deskew_channel_writer(
        case.data.shape, target, **case.geometry, downsample_factor=factor
    )
    for start in range(0, case.data.shape[0], crop_scan):
        end = min(start + crop_scan, case.data.shape[0])
        consume(case.data[start:end], start, end)
    streamed = target.read().result()
    if reverse:
        streamed = streamed[::-1]
    np.testing.assert_array_equal(streamed, whole)
    expected, interior = deskew_analytic_truth(
        tiled.shape, factor=factor, reverse=reverse
    )
    assert interior.any()
    np.testing.assert_allclose(tiled[interior], expected[interior], **deskew_roundoff)
    assert np.isfinite(output).all()
    assert np.isnan(storage[1::2]).all()
    assert np.isnan(storage[:, (0, -1)]).all()
    assert np.isnan(storage[:, :, (0, -1)]).all()
    explicit = orthogonal_deskew(case.data, **options, zero_initialized=False)
    np.testing.assert_array_equal(explicit, whole)


@pytest.mark.unit
@pytest.mark.parametrize(
    "option,value",
    [
        ("downsample_factor", 0),
        ("downsample_factor", 1.5),
        ("pixel_size", 0),
    ],
)
@pytest.mark.parametrize("deskew_field", [("constant", 0.4)], indirect=True)
def test_deskew_rejects_invalid_sampling(deskew_field, option, value):
    """Reject nonphysical sampling before interpolation."""
    options = {**deskew_field.geometry, option: value}
    with pytest.raises(ValueError):
        orthogonal_deskew(deskew_field.data, **options)


@pytest.mark.unit
@pytest.mark.parametrize("factor", [1, 3])
@pytest.mark.parametrize("deskew_field", [("constant", 0.4)], indirect=True)
def test_deskewed_stage_tiles_blend_without_boundary_seams(
    deskew_mosaic, factor, block_fusion
):
    """Preserve uniform fluorescence through real deskew wedges and block fusion."""
    case = deskew_mosaic
    deskewed = orthogonal_deskew(case.data, **case.geometry, downsample_factor=factor)
    fusion = block_fusion(
        [deskewed[None], deskewed[None]],
        case.positions,
        case.shape,
        support=case.support,
        x_profile=case.x_profile,
        block_shape=[1, 1, 2, 13, 5],
        output_dtype=np.dtype(np.float32),
    )
    fusion._fuse_by_blocks()
    actual = fusion.fused_ts.read().result()[0, 0]
    np.testing.assert_allclose(actual, case.expected, rtol=8e-7, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize("shape,step", [((73, 65, 49), 0.2), ((49, 65, 49), 0.4)])
def test_deskew_preserves_known_object_photon_counts(shape, step):
    """Preserve per-voxel photon counts without treating them as a density."""
    from tests.simulation.lab_scene import point_reference

    truth, _ = point_reference(shape, step)
    saved = orthogonal_deskew(
        truth, theta=30, distance=step, pixel_size=0.115, downsample_factor=1
    )
    np.testing.assert_allclose(
        saved.sum(dtype=np.float64), truth.sum(dtype=np.float64), rtol=0.1
    )
