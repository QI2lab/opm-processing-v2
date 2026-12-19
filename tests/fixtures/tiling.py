"""Analytical fields and tile layouts for deskew tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from opm_processing.imageprocessing.opmtools import (
    deskew_coverage,
    deskew_shape_estimator,
)


@pytest.fixture
def deskew_field(request, simulation_parameters, small_cpu_kernels):
    """Provide calibrated analytic fields and explicit oblique acquisition geometry."""
    kind, step_um, *shape = request.param
    microscope = simulation_parameters["microscope"]
    geometry = {
        "theta": microscope["angle_deg"],
        "distance": step_um,
        "pixel_size": microscope["pixel_size_um"],
    }
    angle = np.deg2rad(geometry["theta"])
    step = step_um / geometry["pixel_size"]
    scan, row, x = np.indices(shape[0] if shape else (24, 33, 9), dtype=float)
    if kind == "constant":
        source = np.full(scan.shape, 0.24)
    elif kind == "x":
        source = 10 + 2 * x
    elif kind == "y":
        source = 100 + scan * step + row * np.cos(angle)
    elif kind == "z":
        source = 100 + row * np.sin(angle)
    elif kind == "affine":
        source = 100 + 2 * x + scan * step + row * (np.cos(angle) + np.sin(angle))
    else:
        source = np.random.default_rng(31).uniform(0.1, 500, scan.shape)
    # A strided source also exercises camera-X addressing across output tiles.
    storage = np.zeros((*source.shape[:2], 2 * source.shape[-1]), np.float32)
    storage[..., ::2] = source
    return SimpleNamespace(
        data=storage[..., ::2], kind=kind, geometry=geometry, step=step
    )


@pytest.fixture
def deskew_analytic_truth(deskew_field):
    """Evaluate affine fluorescence and fully sampled Z-bin interiors analytically.

    Returns
    -------
    callable
        Compute known laboratory fluorescence on an output grid, including the
        30-degree photon-volume Jacobian and the mean position of each Z bin.
    """
    case = deskew_field

    def evaluate(shape, *, factor=1, reverse=False):
        """Return analytic values and the region whose interpolation stencil is supported."""
        z, y, x = np.indices(shape, dtype=float)
        first = (shape[0] - 1 - z if reverse else z) * factor
        last = first + factor - 1
        mean_z = (first + last) / 2
        theta = np.deg2rad(case.geometry["theta"])
        guard = case.step * np.cos(theta) + 2
        interior = (
            ((y - last / np.tan(theta)) / case.step > 2)
            & ((y - first / np.tan(theta)) / case.step < case.data.shape[0] - 3)
            & (first / np.sin(theta) > guard)
            & (last / np.sin(theta) < case.data.shape[1] - guard - 1)
            & (x < case.data.shape[2])
        )
        fields = {
            "constant": 0.24,
            "x": 10 + 2 * x,
            "y": 100 + y,
            "z": 100 + mean_z,
            "affine": 100 + 2 * x + y + mean_z,
        }
        expected = np.broadcast_to(
            np.asarray(fields[case.kind]) * (2 / case.step), shape
        )
        return expected, interior

    return evaluate


@pytest.fixture
def deskew_roundoff(factor):
    """Bound two float32 weighted sums and their final intensity multiplication.

    Each Z bin has at most four positive interpolation terms per source plane,
    followed by division. Comparing two evaluations gives 2e/(1-2e), where
    e=(4*factor+2)*eps; unsupported zeros remain exact.
    """
    error = (4 * factor + 2) * np.finfo(np.float32).eps
    return {"rtol": 2 * error / (1 - 2 * error), "atol": 0}


@pytest.fixture
def deskew_output(deskew_field, factor):
    """Provide a dirty strided output view on the actual production grid."""
    data, geometry = deskew_field.data, deskew_field.geometry
    shape, *_ = deskew_shape_estimator(
        data.shape, **geometry, crop_after_deskew=False, downsample_factor=factor
    )
    storage = np.full((2 * shape[0], shape[1] + 2, shape[2] + 2), np.nan, np.float32)
    return storage, storage[::2, 1:-1, 1:-1]


@pytest.fixture
def deskew_mosaic(deskew_field, factor):
    """Provide independent coverage and fluorescence for overlapping oblique tiles."""
    data = deskew_field.data
    gain = 2 / deskew_field.step
    response_shape, *_ = deskew_shape_estimator(
        data.shape,
        **deskew_field.geometry,
        crop_after_deskew=False,
        downsample_factor=factor,
    )
    support = deskew_coverage(
        data.shape, response_shape, **deskew_field.geometry, downsample_factor=factor
    )
    positions = ((0, 0, 0), (0, 13, 3))
    shape = (response_shape[0], response_shape[1] + 13, response_shape[2] + 3)
    covered = np.zeros(shape, bool)
    for _z, y, x in positions:
        covered[:, y : y + response_shape[1], x : x + data.shape[2]] |= (
            support[..., None] > 0
        )
    return SimpleNamespace(
        data=data,
        geometry=deskew_field.geometry,
        support=support,
        positions=positions,
        shape=shape,
        x_profile=np.r_[
            np.ones(data.shape[2], np.float32),
            np.zeros(response_shape[2] - data.shape[2], np.float32),
        ],
        expected=covered.astype(np.float32) * (0.24 * gain),
    )
