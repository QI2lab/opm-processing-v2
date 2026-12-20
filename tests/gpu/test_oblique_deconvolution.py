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
from opm_processing.simulation.camera import pixel_weights
from opm_processing.simulation.optics import illumination_profile, scan_axes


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


def _oblique_truth(scene, roi, axes, config):
    """Bin the Cartesian mass in the ROI into oblique scan, row and column cells."""
    microscope = config["microscope"]
    theta = xp.deg2rad(microscope["angle_deg"])
    pitch = microscope["fine_spacing_um"]
    scans, rows, columns = axes
    height, width = len(rows) * pitch, len(columns) * pitch
    depth = height * xp.sin(theta)
    z, y, x = scene.axes_zyx_um
    z = z - scene.roi_z_um[roi[0]]
    x = x - scene.roi_x_um[roi[1]]
    zs = slice(z.searchsorted(-depth / 2), z.searchsorted(depth / 2, side="right"))
    xs = slice(x.searchsorted(-width / 2), x.searchsorted(width / 2, side="right"))
    density = scene.density[zs, :, xs]
    k, j, i = xp.nonzero(density)
    z = z[zs][k]
    coordinates = y[j] - z / xp.tan(theta), z / xp.sin(theta), x[xs][i]
    # The camera bins the entire fine field between its outer cell edges.
    ny, nx = config["camera_shape_yx"]
    edges = (
        (xp.arange(len(scans) + 1) - len(scans) / 2) * TARGET_SCAN_STEP_UM,
        (xp.arange(ny + 1) - ny / 2) * (height / ny),
        (xp.arange(nx + 1) - nx / 2) * (width / nx),
    )
    mass = density[k, j, i].astype(xp.float64) * pitch**3
    truth, _ = xp.histogramdd(coordinates, bins=edges, weights=mass)
    return truth


def _reconstruct(raw, metadata, kernel, response, n_scans):
    """Restore scan direction and retain the common centered 0.4 µm extent."""
    from opm_processing.imageprocessing.rlgc import rlgc

    image = camera_correct(raw, metadata.camera_offset, metadata.camera_conversion)
    if metadata.scan_axis_reversed:
        image = image[::-1]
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
    assert result.shape == ((len(raw) - 1) * factor + 1, *raw.shape[1:])
    # The simulator rounds each half-scan out to a whole acquired interval.
    extra = len(result) - n_scans
    assert extra >= 0 and extra % 2 == 0
    start = extra // 2
    return xp.asarray(result[start : start + n_scans], dtype=xp.float64)


def _distances(first, repeat, truth):
    """Measure both recovery errors and their paired full-volume total variation."""
    assert first.shape == repeat.shape == truth.shape
    for volume in (first, repeat, truth):
        total = volume.sum()
        assert xp.isfinite(total) and total > 0
        assert (volume >= 0).all()
        volume /= total

    def tv(a, b):
        return float(xp.abs(a - b).sum() / 2)

    return {
        "first_truth": tv(first, truth),
        "repeat_truth": tv(repeat, truth),
        "first_repeat": tv(first, repeat),
    }


@pytest.mark.integration
def test_oblique_deconvolution(
    simulated_scan_pair,
    scene_name,
    optical_settings,
    exposure_ms,
    scan_mode,
    simulation_parameters,
    lab_scene_factory,
    oblique_psf,
    request,
):
    """Compare two camera draws with the same unblurred object at each position."""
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
    # Average the known dimensionless X response over each camera footprint.
    light = illumination_profile(
        x, scene.roi_size_zx_um[1], profile, simulation_parameters
    )
    width = metadata.shape[-1]
    columns = pixel_weights(len(x), width) @ light.astype(xp.float64)
    response = to_host((columns * width / len(x)).astype(xp.float32))
    kernel = oblique_psf(metadata)
    source = open_acquisition_datastore(metadata)
    repeat_source = open_acquisition_datastore(repeat_metadata)
    for position, roi in enumerate(scene.positions):
        raw = source[0, position, 0].read().result()
        new_raw = repeat_source[0, position, 0].read().result()
        assert memoryview(raw) != memoryview(new_raw)
        first = _reconstruct(raw, metadata, kernel, response, len(scans))
        repeat = _reconstruct(new_raw, repeat_metadata, kernel, response, len(scans))
        truth = _oblique_truth(scene, roi, axes, simulation_parameters)
        distances = _distances(first, repeat, truth)
        del raw, new_raw, first, repeat, truth
        for key, value in distances.items():
            request.node.user_properties.append((f"tv_{key}_{position}", value))
        print(f"{path.name}  position={position}  TV={distances}")
