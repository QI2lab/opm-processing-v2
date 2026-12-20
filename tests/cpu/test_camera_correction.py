"""Verify calibrated photons at fluorescent features in simulated OPM scans."""

import pytest

from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.simulation.backend import to_host, xp
from tests.fixtures.camera import expected_camera_charge


@pytest.mark.unit
def test_camera_correction(
    camera_volume,
    optical_volume,
    simulation_parameters,
    scene_roi,
    lab_scene,
    camera_calibration,
    exposure_ms,
    scan_mode,
):
    """Recover the digitized Poisson and Gaussian realization on the specimen."""
    _, roi = scene_roi
    camera = camera_calibration
    features = _feature_pixels(lab_scene, roi, optical_volume, simulation_parameters)
    if scan_mode == "stage":
        features = features[::-1]
    assert features.any()

    gain = camera.electrons_per_adu
    corrected = camera_correct(to_host(camera_volume), camera.offset_adu, gain)
    assert corrected.shape == camera_volume.shape
    assert corrected.dtype == xp.float32

    charges = expected_camera_charge(
        optical_volume, camera, roi, exposure_ms, scan_mode
    )
    charge = xp.concatenate(
        [frame[mask] for frame, mask in zip(charges, features, strict=True)]
    )
    # All ADC codes at or below the offset map to zero corrected photons.
    codes = xp.rint(camera.offset_adu + charge / gain)
    codes = xp.clip(codes, camera.offset_adu, 2**camera.bit_depth - 1)
    expected = (codes - camera.offset_adu).astype(xp.float32) * xp.float32(gain)
    xp.testing.assert_array_equal(xp.asarray(corrected)[features], expected)


def _feature_pixels(scene, roi_zx, planes, config):
    """Project true emitters onto their nearest recorded oblique plane and pixel."""
    p = config["microscope"]
    theta = xp.deg2rad(p["angle_deg"])
    rows, columns = config["camera_shape_yx"]
    scans = xp.stack([xp.asarray(plane.scan_um) for plane in planes])
    if scene.kind == "points":
        x, y, z = scene.centers_xyz_um.T
    else:
        # Only the unblurred fluorescent voxels inside this ROI define features.
        z, y, x = scene.axes_zyx_um
        z = z - scene.roi_z_um[roi_zx[0]]
        x = x - scene.roi_x_um[roi_zx[1]]
        depth, width = scene.roi_size_zx_um
        zs = slice(z.searchsorted(-depth / 2), z.searchsorted(depth / 2))
        xs = slice(x.searchsorted(-width / 2), x.searchsorted(width / 2))
        k, j, i = xp.nonzero(scene.density[zs, :, xs])
        z, y, x = z[zs][k], y[j], x[xs][i]

    crossing = y - z / xp.tan(theta)
    plane = xp.searchsorted((scans[1:] + scans[:-1]) / 2, crossing)
    row_um = (y - scans[plane]) * xp.cos(theta) + z * xp.sin(theta)
    # The camera integrates the entire fine field between its outer cell edges.
    height = len(planes[0].row_um) * p["fine_spacing_um"]
    width = len(planes[0].x_um) * p["fine_spacing_um"]
    row = xp.floor((row_um / height + 0.5) * rows).astype(int)
    col = xp.floor((x / width + 0.5) * columns).astype(int)
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < columns)
    mask = xp.zeros((len(scans), rows, columns), dtype=bool)
    mask[plane[inside], row[inside], col[inside]] = True
    return mask
