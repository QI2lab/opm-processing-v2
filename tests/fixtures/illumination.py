"""Known detector fields and shared camera/storage boundaries for illumination tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorstore as ts


@pytest.fixture(scope="session")
def uniform_optical_calibration():
    """Share immutable uniform-phantom means with excitation applied before blur."""
    from dataclasses import replace
    from functools import lru_cache

    from opm_processing.imageprocessing.opmpsf import centered_sensor_axes
    from tests.simulation.forward_model import Acquisition, forward_model
    from tests.simulation.lab_scene import centered_axis

    @lru_cache(maxsize=12)
    def create(
        microscope,
        shape,
        profile="uniform",
        photon_budget=(2000, 0),
        *,
        geometry="oblique",
    ):
        """Cover the entire sensor footprint and emission-PSF support before sampling."""
        # Uniform calibration has no sub-pixel structure; keep its established
        # 0.1 um optical grid instead of allocating a finer full-detector volume.
        microscope = replace(microscope, fine_spacing_um=0.1)
        pixel = microscope.pixel_size_um
        angle = np.deg2rad(microscope.angle_deg)
        scan, row, column = centered_sensor_axes(
            shape, (microscope.scan_step_um, pixel, pixel)
        )
        if geometry == "oblique":
            camera_half_extent = (
                abs(row[0] * np.sin(angle)),
                abs(scan[0]) + abs(row[0] * np.cos(angle)),
                abs(column[0]),
            )
        else:
            assert geometry == "cartesian"
            camera_half_extent = tuple(abs(axis[0]) for axis in (scan, row, column))
        axes = tuple(
            centered_axis(extent + halo + pixel, microscope.fine_spacing_um)
            for extent, halo in zip(
                camera_half_extent, microscope.psf_half_extent_zyx_um, strict=True
            )
        )
        means = forward_model(
            np.broadcast_to(np.float32(1), tuple(map(len, axes))),
            Acquisition(
                axes,
                shape,
                geometry=geometry,
                illumination_profile=profile,
                camera_photon_budget=photon_budget,
                output="expectation",
            ),
            microscope,
        )
        means.setflags(write=False)
        return means

    return create


@pytest.fixture
def illumination_fit_case(monkeypatch, topology, storage):
    """Observe calibrated samples while the installed BaSiCPy performs the fit."""
    from opm_processing.imageprocessing import flatfield

    positions = 1 if topology == "single" else 3
    gain = np.linspace(0.5, 2, 7, dtype=np.float32)
    levels = (
        8
        + 16 * np.arange(positions)[:, None, None]
        + 32 * np.arange(2)[None, :, None]
        + 8 * np.arange(3)[None, None]
    )
    raw = np.broadcast_to(
        100 + levels[..., None, None] * gain / 0.5, (positions, 2, 3, 5, 7)
    ).astype(np.uint16)
    raw = np.stack((raw, raw + 1000))
    coordinates = None if topology == "single" else np.zeros((positions, 3))
    if topology == "tiles":
        coordinates[:, 1] = np.arange(positions)
    calls = []
    fit = flatfield.BaSiC.fit

    def observe_fit(solver, images, *args, **kwargs):
        """Record the calibrated images and execute the installed optimizer."""
        if isinstance(images, np.ndarray):
            calls.append(images.copy())
        result = fit(solver, images, *args, **kwargs)
        assert solver.device == "cuda"
        return result

    monkeypatch.setattr(flatfield.BaSiC, "fit", observe_fit)
    return SimpleNamespace(
        datastore=ts.array(raw) if storage else raw,
        coordinates=coordinates,
        levels=levels,
        gain=gain,
        calls=calls,
        raw=raw,
    )
