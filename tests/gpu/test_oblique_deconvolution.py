"""Compare oblique RLGC output with unblurred fluorescence on the 0.4 µm grid."""

from dataclasses import replace

import pytest
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.dataio.deconvolution import (
    TARGET_SCAN_STEP_UM,
    emission_wavelengths_from_metadata,
    psf_parameters_from_metadata,
    read_noise_from_metadata,
    scan_upsample_from_metadata,
)
from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.imageprocessing.opmpsf import generate_skewed_psf
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import bin_sensor_pixels, pixel_weights
from opm_processing.simulation.optics import _sample, illumination_profile, scan_axes


@pytest.fixture(scope="session")
def oblique_psf(simulation_parameters):
    """Reuse the production PSF for each wavelength and sensor geometry."""
    kernels = {}
    microscope = simulation_parameters["microscope"]

    def kernel(metadata):
        (wavelength,) = emission_wavelengths_from_metadata(metadata)
        key = wavelength, metadata.pixel_size_um, metadata.angle_deg
        if key not in kernels:
            parameters = psf_parameters_from_metadata(metadata).copy()
            parameters["lens"] = dict(
                microscope["psf_parameters"], NA=microscope["numerical_aperture"]
            )
            kernels[key] = generate_skewed_psf(
                wavelength,
                metadata.pixel_size_um,
                TARGET_SCAN_STEP_UM,
                metadata.angle_deg,
                parameters=parameters,
            )
        return kernels[key]

    return kernel


def _object_mask(scene, roi, axes, config, camera):
    """Select nonzero camera pixels from the unblurred object at each scan."""
    microscope = config["microscope"]
    pitch = microscope["fine_spacing_um"]
    scans, rows, columns = axes
    z, y, x = scene.axes_zyx_um
    z = z - scene.roi_z_um[roi[0]]
    x = x - scene.roi_x_um[roi[1]]
    # Keep the interpolation neighbors without converting the whole mosaic to float.
    z_limit = rows[-1] * xp.sin(xp.deg2rad(microscope["angle_deg"])) + pitch
    x_limit = columns[-1] + pitch
    zs = slice(z.searchsorted(-z_limit), z.searchsorted(z_limit, side="right"))
    xs = slice(x.searchsorted(-x_limit), x.searchsorted(x_limit, side="right"))
    density = xp.ascontiguousarray(scene.density[zs, :, xs], dtype=xp.float32)
    local_axes = z[zs], y, x[xs]
    mask = xp.empty((len(scans), *camera.shape_yx), dtype=bool)
    for i, scan in enumerate(scans):
        plane = _sample(
            density, local_axes, (scan.reshape(1), rows, columns), microscope
        )
        # Match optical_scan's removal of negative interpolation roundoff.
        xp.maximum(plane, 0, out=plane)
        binned = bin_sensor_pixels(plane[0], camera)
        assert xp.isfinite(binned).all() and (binned >= 0).all()
        mask[i] = binned > 0
    return mask


def _detector_response(x, width_um, width, profile, config):
    """Average the known dimensionless illumination over each camera column."""
    light = illumination_profile(x, width_um, profile, config)
    columns = pixel_weights(len(x), width) @ light.astype(xp.float64)
    return to_host((columns * width / len(x)).astype(xp.float32))


def _reconstruct(image, metadata, kernel, response, n_scans):
    """Deconvolve the calibrated scan and retain the centered 0.4 µm extent."""
    from opm_processing.imageprocessing.rlgc import rlgc

    factor = scan_upsample_from_metadata(metadata)
    assert metadata.scan_axis_step_um / factor == pytest.approx(0.4)
    result = rlgc(
        image,
        kernel,
        detector_response=response,
        read_noise=read_noise_from_metadata(metadata),
        scan_upsample_factor=factor,
        boundary="reflect" if factor == 1 else "zero",
    )
    assert result.shape == ((len(image) - 1) * factor + 1, *image.shape[1:])
    # The simulator rounds each half-scan out to a whole acquired interval.
    extra = len(result) - n_scans
    assert extra >= 0 and extra % 2 == 0
    start = extra // 2
    return result[start : start + n_scans]


def _in_object_fraction(volume, features):
    """Return the fraction of the entire volume's signal on the known object."""
    assert volume.shape == features.shape
    volume = xp.asarray(volume)
    assert xp.isfinite(volume).all()
    assert (volume >= 0).all()
    total = volume.sum(dtype=xp.float64)
    inside = volume[features].sum(dtype=xp.float64)
    assert xp.isfinite(total) and total > 0
    assert inside > 0
    return float(inside / total)


@pytest.mark.integration
def test_oblique_deconvolution(
    simulated_scan_pair,
    scene_name,
    optical_settings,
    exposure_ms,
    scan_mode,
    simulation_parameters,
    lab_scene_factory,
    camera_calibration,
    oblique_psf,
    request,
):
    """Measure both draws on the same object, using only native 0.4 µm camera baselines."""
    path, repeat_path = simulated_scan_pair
    root = open_group(path)
    repeat_root = open_group(repeat_path)
    metadata = inspect_acquisition(path, root=root)
    repeat_metadata = inspect_acquisition(repeat_path, root=repeat_root)
    assert replace(repeat_metadata, path=metadata.path) == metadata
    step, profile, nm = optical_settings
    config = root.attrs["opm_v2"]["configuration"]
    assert repeat_root.attrs["opm_v2"]["configuration"] == config
    assert (config["target"], config["profile"]) == (scene_name, profile)
    assert (metadata.mode, metadata.scan_axis_step_um) == (scan_mode, step)
    (channel,) = metadata.channels
    assert (channel.wavelength_nm, channel.exposure_ms) == (nm, exposure_ms)
    scene = lab_scene_factory(scene_name)
    assert metadata.tile_count == len(scene.positions)
    axes = scan_axes(scene, simulation_parameters, TARGET_SCAN_STEP_UM)
    scans, _, x = axes
    response = _detector_response(
        x, scene.roi_size_zx_um[1], metadata.shape[-1], profile, simulation_parameters
    )
    kernel = oblique_psf(metadata)
    source = open_acquisition_datastore(metadata)
    repeat_source = open_acquisition_datastore(repeat_metadata)
    for position, roi in enumerate(scene.positions):
        raw = source[0, position, 0].read().result()
        new_raw = repeat_source[0, position, 0].read().result()
        assert memoryview(raw) != memoryview(new_raw)
        features = _object_mask(
            scene, roi, axes, simulation_parameters, camera_calibration
        )
        fractions = {}
        for draw, data in (("first", raw), ("repeat", new_raw)):
            image = camera_correct(
                data, metadata.camera_offset, metadata.camera_conversion
            )
            if metadata.scan_axis_reversed:
                image = image[::-1]
            if step == TARGET_SCAN_STEP_UM:
                fractions[f"camera_{draw}"] = _in_object_fraction(image, features)
            result = _reconstruct(image, metadata, kernel, response, len(scans))
            fractions[f"rlgc_{draw}"] = _in_object_fraction(result, features)
            del image, result
        for key, value in fractions.items():
            request.node.user_properties.append((f"fraction_{key}_{position}", value))
        print(f"{path.name}  position={position}  in_object={fractions}")
