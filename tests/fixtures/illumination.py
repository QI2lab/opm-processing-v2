"""Known detector fields and shared camera/storage boundaries for illumination tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorstore as ts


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
