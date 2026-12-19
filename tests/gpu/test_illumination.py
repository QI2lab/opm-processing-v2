"""GPU illumination fitting and acquisition-to-estimator integration."""

import numpy as np
import pytest

from opm_processing.imageprocessing.flatfield import estimate_illuminations

pytestmark = pytest.mark.usefixtures("torch_gpu")


@pytest.mark.unit
def test_estimation_worker_saves_mirror_stack_and_sends_only_status(
    tmp_path, camera_calibration, monkeypatch
):
    """Check tuned parameters and saved gradients on noisy camera exposures."""
    import multiprocessing as mp
    from contextlib import closing

    import tensorstore as ts

    from opm_processing.imageprocessing.flatfield import BaSiC, _resize_image_stack
    from opm_processing.process import (
        read_current_flatfield,
        run_estimate_illuminations,
    )
    from tests.simulation.camera import digitize

    camera = camera_calibration
    path = tmp_path / "fields.ome.tif"
    slopes = np.array([[0.2, -0.25, 0.3], [-0.3, 0.25, -0.2]])
    profiles = 1 + slopes[..., None, None] * np.linspace(-1, 1, 48)
    exposures = np.linspace(2000, 4000, 49)[:, None, None, None, None]
    means = np.broadcast_to(exposures * profiles, (49, 2, 3, 32, 48))
    raw = ts.array(digitize(means, camera)[None])
    autotune, fit = BaSiC.autotune, BaSiC.fit
    tuned = []
    expected = []

    def observe_tuning(model, images):
        """Record the parameters selected by the installed optimizer."""
        assert images.shape == (49, 16, 24)
        with pytest.warns(UserWarning, match="sort_intensity=False"):
            autotune(model, images)
        tuned.append(
            (
                id(model),
                id(images),
                model.smoothness_flatfield,
                model.smoothness_darkfield,
            )
        )

    def observe_fit(model, images, **kwargs):
        """Verify the final fit uses the same frames and optimized parameters."""
        if kwargs.get("for_autotune"):
            return fit(model, images, **kwargs)
        assert tuned[len(expected)] == (
            id(model),
            id(images),
            model.smoothness_flatfield,
            model.smoothness_darkfield,
        )
        fit(model, images, **kwargs)
        assert model.device == "cuda"
        expected.append(_resize_image_stack(model.flatfield[None], (32, 48))[0])

    monkeypatch.setattr(BaSiC, "autotune", observe_tuning)
    monkeypatch.setattr(BaSiC, "fit", observe_fit)
    receiving, sending = mp.Pipe(duplex=False)
    with closing(receiving), closing(sending):
        run_estimate_illuminations(
            raw,
            camera.offset_adu,
            camera.electrons_per_adu,
            np.zeros((49, 3)),
            None,
            None,
            sending,
            path,
            0.115,
            per_mirror_position=True,
        )
        status = receiving.recv()
        if isinstance(status, Exception):
            raise status
        assert status is None
        assert sending.closed
    assert len(tuned) == len(expected) == 6
    fields = read_current_flatfield(path, (3, 2, 32, 48))
    np.testing.assert_array_equal(fields, np.stack(expected).reshape(3, 2, 32, 48))
    contrast = fields[..., -1].mean(axis=-1) - fields[..., 0].mean(axis=-1)
    assert np.all(contrast * slopes.T > 0)


@pytest.mark.unit
@pytest.mark.parametrize("topology,storage", [("tiles", True)])
def test_mirror_fit_uses_one_plane_across_all_rois(illumination_fit_case):
    """Every BaSiC call sees the same mirror position in every acquisition ROI."""
    case = illumination_fit_case
    with pytest.warns(UserWarning, match="sort_intensity=False"):
        fields = estimate_illuminations(
            case.datastore,
            100,
            0.5,
            case.coordinates,
            detector_gain_x=case.gain,
            per_mirror_position=True,
        )
    assert fields.shape == (3, 2, 5, 7)
    for (scan, channel), images in zip(np.ndindex(3, 2), case.calls, strict=True):
        expected = case.levels[:, channel, scan, None, None]
        np.testing.assert_allclose(
            images,
            np.broadcast_to(expected, images.shape),
            rtol=4 * np.finfo(np.float32).eps,
            atol=0,
        )
    np.testing.assert_allclose(fields, 1, rtol=4 * np.finfo(np.float32).eps, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "topology,decision,storage",
    [
        pytest.param("single", None, False, id="array-single-all"),
        pytest.param("single", -1, True, id="store-single-unchecked-excluded"),
        pytest.param("tiles", None, True, id="store-tiles-all"),
        pytest.param("tiles", -1, False, id="array-tiles-unchecked-excluded"),
        pytest.param("depths", None, False, id="array-depths-all"),
        pytest.param("depths", -1, True, id="store-depths-unchecked-excluded"),
    ],
)
def test_fit_samples_preserve_calibration_and_depth_groups(
    illumination_fit_case, topology, decision
):
    """Keep time-zero camera units and every selected depth in one fit per channel."""
    case = illumination_fit_case
    mask = None
    selected = np.arange(len(case.levels))
    if decision is not None:
        mask = np.ones(case.raw.shape[:3], np.int8)
        if len(selected) > 1:
            mask[0, 1] = decision
            selected = selected[selected != 1]
        else:
            mask[1] = decision  # Later times are not used for estimation.
    with pytest.warns(UserWarning, match="sort_intensity=False"):
        actual = estimate_illuminations(
            case.datastore,
            100,
            0.5,
            case.coordinates,
            detector_gain_x=case.gain,
            signal_mask=mask,
        )
    expected_levels = [
        np.median(case.levels[selected, channel], axis=1)
        if len(selected) > 1
        else case.levels[selected[0], channel]
        for channel in range(2)
    ]
    for images, levels in zip(case.calls, expected_levels, strict=True):
        np.testing.assert_allclose(
            images,
            np.broadcast_to(levels[:, None, None], images.shape),
            rtol=4 * np.finfo(np.float32).eps,
            atol=0,
        )
    assert actual.shape == ((2, 5, 7) if case.coordinates is None else (1, 2, 5, 7))
    np.testing.assert_allclose(actual, 1, rtol=4 * np.finfo(np.float32).eps, atol=0)
