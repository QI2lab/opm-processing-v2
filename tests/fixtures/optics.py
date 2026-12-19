"""Physical specimens and shared production optics for reconstruction."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opm_processing.imageprocessing.opmpsf import centered_sensor_axes
from tests.simulation.forward_model import (
    Acquisition,
    Microscope,
    camera_psf,
    emission_psf,
    forward_model,
)
from tests.simulation.objects import deposit_point
from tests.simulation.scenes import OpticalScene, freeze_metadata

CHANNELS_NM = (405, 488, 561, 637, 730)
ILLUMINATION_PROFILES = ("uniform", "edge-taper")


@dataclass(frozen=True)
class CameraObservation:
    """One immutable optical scene and its independent detector observation."""

    ground_truth: OpticalScene
    microscope: Microscope
    expectation: np.ndarray
    raw: np.ndarray


@dataclass(frozen=True)
class AnalyticalCameraField:
    """Known analytical concentration on an immutable physical Cartesian grid."""

    axes: tuple[np.ndarray, ...]
    field: np.ndarray
    shape: tuple[int, int, int]
    center: tuple[float, float, float]


@pytest.fixture(scope="session")
def simulation_parameters():
    """Load the shared physical acquisition and specimen configuration."""
    return freeze_metadata(
        json.loads(
            (Path(__file__).resolve().parent / "configs/simulation.json").read_text()
        )
    )


@pytest.fixture(scope="session")
def camera_calibration(simulation_parameters):
    """Use the ORCA-Fusion BT Fast scan RMS and recorded offset and conversion."""
    from tests.simulation.camera import Camera

    return Camera(**simulation_parameters["microscope"]["camera"])


@pytest.fixture(scope="session")
def microscope_parameters(simulation_parameters, camera_calibration):
    """Provide immutable microscope settings from the shared acquisition calibration."""
    options = dict(simulation_parameters["microscope"], camera=camera_calibration)
    options["psf_half_extent_zyx_um"] = tuple(options["psf_half_extent_zyx_um"])
    return Microscope(**options)


@pytest.fixture(scope="session")
def independent_photon_scene_factory(microscope_parameters, simulation_parameters):
    """Cache independent fine-grid scenes without retaining an entire parameter sweep."""
    from tests.simulation.scenes import prepare_scene

    @lru_cache(maxsize=2)
    def build(
        kind="points",
        *,
        large=False,
        integration_scan_planes=None,
        spacing=None,
        wavelength_um=None,
    ):
        """Reuse physical scenes on the shared calibrated fine grid."""
        microscope = microscope_parameters
        if wavelength_um is not None:
            microscope = replace(microscope, wavelength_um=wavelength_um)
        if spacing is not None:
            microscope = replace(microscope, fine_spacing_um=spacing)
        if kind == "sensor-sphere":
            # Leave room for the axial PSF at both poles on a 256-row sensor.
            sphere = simulation_parameters["specimens"]["sphere"]
            return prepare_scene(
                "sphere",
                microscope,
                parameters=dict(
                    sphere, features=dict(sphere["features"], diameter_um=8.0)
                ),
            )
        specimen = simulation_parameters["specimens"][kind]
        if large and kind == "line-pairs":
            z, _, x = specimen["half_extent_zyx_um"]
            length = simulation_parameters["large_scene"]["line_length_um"]
            features = dict(specimen["features"])
            if integration_scan_planes is not None:
                integration = simulation_parameters["integration_line_pairs"]
                z = max(
                    z,
                    simulation_parameters["specimens"]["points"]["half_extent_zyx_um"][
                        0
                    ],
                )
                if (
                    integration_scan_planes
                    == simulation_parameters["whole_scan_planes"]
                ):
                    # At feature Z=0, both endpoints and their full optical
                    # support fit even the coarse camera's common scan range.
                    length = integration["whole_line_length_um"]
                # Two finite cylinders straddle actual X tile borders; scan
                # subsampling cannot remove this independent border coverage.
                x = integration["half_extent_x_um"]
                features.update(
                    pair_gap_um=integration["pair_gap_um"],
                    offset_x_um=integration["offset_x_um"],
                )
            specimen = {
                "half_extent_zyx_um": (
                    z,
                    length / 2 + microscope_parameters.psf_half_extent_zyx_um[1],
                    x,
                ),
                "features": dict(features, length_um=length),
            }
        return prepare_scene(kind, microscope, parameters=specimen)

    return build


@pytest.fixture(scope="session")
def optical_camera_data(simulation_parameters, independent_photon_scene_factory):
    """Share immutable optical means independently of detector realizations."""

    @lru_cache(maxsize=8)
    def optical_data(
        shape,
        *,
        kind="points",
        large=False,
        integration=False,
        illumination_profile="uniform",
        wavelength_um=None,
        step=0.4,
        geometry="oblique",
        budget=None,
    ):
        """Reuse unit-exposure optics independently of electronic gain and noise."""
        scene = independent_photon_scene_factory(
            kind,
            large=large,
            integration_scan_planes=shape[0] if integration else None,
            wavelength_um=wavelength_um,
        )
        microscope = replace(scene.microscope, scan_step_um=step)
        expectation = forward_model(
            scene.density,
            Acquisition(
                scene.axes,
                shape,
                geometry=geometry,
                illumination_profile=illumination_profile,
                illumination_half_width_um=scene.illumination_half_width_um,
                camera_photon_budget=(
                    tuple(simulation_parameters["photon_budgets"][0])
                    if budget is None
                    else budget
                ),
                output="expectation",
            ),
            microscope,
        )
        return scene, microscope, freeze_metadata(expectation)

    return optical_data


@pytest.fixture(scope="session")
def simulated_camera(simulation_parameters, optical_camera_data):
    """Cache native noisy fields while preserving acquired scan coordinates."""
    from tests.simulation.camera import digitize

    @lru_cache(maxsize=2)
    def render(
        shape=None,
        *,
        kind="points",
        large=False,
        integration=False,
        illumination_profile="uniform",
        wavelength_um=None,
        step=0.4,
        conversion=None,
        geometry="oblique",
        exposure=1.0,
        seed=42,
        budget=None,
        detector_gain_x=None,
    ):
        """Digitize the shared optical means with the requested detector seed."""
        if not np.isfinite(exposure) or exposure < 0:
            raise ValueError("Exposure must be finite and nonnegative")
        if shape is None:
            shape = (
                simulation_parameters["whole_scan_planes"],
                *simulation_parameters["camera_shape_yx"],
            )
        native_step = simulation_parameters["microscope"]["scan_step_um"]
        if step > native_step:
            factor = round(step / native_step)
            if not np.isclose(step, factor * native_step, rtol=1e-6, atol=0):
                raise ValueError(
                    "Coarse camera sampling must select native scan planes"
                )
            native = render(
                shape,
                kind=kind,
                large=large,
                integration=integration,
                illumination_profile=illumination_profile,
                wavelength_um=wavelength_um,
                step=native_step,
                conversion=conversion,
                geometry=geometry,
                exposure=exposure,
                seed=seed,
                budget=budget,
                detector_gain_x=detector_gain_x,
            )
            return CameraObservation(
                ground_truth=native.ground_truth,
                microscope=replace(native.microscope, scan_step_um=step),
                expectation=native.expectation[::factor],
                raw=native.raw[::factor],
            )
        scene, microscope, expectation = optical_camera_data(
            shape,
            kind=kind,
            large=large,
            integration=integration,
            illumination_profile=illumination_profile,
            wavelength_um=wavelength_um,
            step=step,
            geometry=geometry,
            budget=budget,
        )
        if conversion is not None:
            microscope = replace(
                microscope,
                camera=replace(microscope.camera, electrons_per_adu=conversion),
            )
        if exposure != 1:
            expectation = freeze_metadata(expectation * exposure)
        if detector_gain_x is not None:
            expectation = freeze_metadata(expectation * np.asarray(detector_gain_x))
        raw = digitize(expectation, microscope.camera, seed=seed)
        return CameraObservation(
            ground_truth=scene,
            microscope=microscope,
            expectation=expectation,
            raw=freeze_metadata(raw),
        )

    return render


@pytest.fixture(scope="session")
def cartesian_registration_pair(
    independent_photon_scene_factory, simulation_parameters
):
    """Observe known emitters on registration's orthogonal Cartesian ZYX grid.

    Both acquisitions share one known emission dose and calibrated microscope.
    Independent detector realizations avoid matching a reused camera-noise field.
    """
    from opm_processing.imageprocessing.camera import camera_correct
    from tests.simulation.camera import digitize

    @lru_cache(maxsize=4)
    def optical_data(applied_shift):
        """Reuse two immutable optical means at the prescribed physical shift."""
        scene = independent_photon_scene_factory("points")
        microscope = scene.microscope
        shape = (
            simulation_parameters["whole_scan_planes"],
            *simulation_parameters["camera_shape_yx"],
        )
        spacing = np.array(
            (
                microscope.scan_step_um,
                microscope.pixel_size_um,
                microscope.pixel_size_um,
            )
        )
        axes = centered_sensor_axes(shape, spacing)
        dose = forward_model(
            scene.density,
            Acquisition(
                scene.axes,
                shape,
                geometry="cartesian",
                camera_photon_budget=(10000, 30),
                output="object",
            ),
            microscope,
        )
        means = []
        for displacement in (np.zeros(3), np.array(applied_shift)):
            sensor_axes = tuple(
                axis - shift * step
                for axis, shift, step in zip(axes, displacement, spacing, strict=True)
            )
            mean = forward_model(
                dose,
                Acquisition(
                    scene.axes,
                    shape,
                    sensor_axes=sensor_axes,
                    geometry="cartesian",
                    output="expectation",
                ),
                microscope,
            )
            means.append(mean)
        return (
            microscope.camera,
            freeze_metadata(means),
            freeze_metadata(-np.array(applied_shift)),
        )

    @lru_cache(maxsize=2)
    def render(applied_shift, *, noise=True):
        """Draw independent exposures and use production camera calibration."""
        camera, means, expected = optical_data(applied_shift)
        images = []
        for index, mean in enumerate(means):
            observed = (
                camera_correct(
                    digitize(mean, camera, seed=42 + index),
                    camera.offset_adu,
                    camera.electrons_per_adu,
                )
                if noise
                else mean.astype(np.float32)
            )
            images.append(observed)
        return (*freeze_metadata(images), expected)

    return render


@pytest.fixture(scope="session")
def optical_psf(microscope_parameters):
    """Share one immutable calibrated PSF between optical operator units."""
    microscope = replace(
        microscope_parameters,
        fine_spacing_um=0.04,
        psf_half_extent_zyx_um=(3.0, 2.0, 2.0),
    )
    psf, _ = camera_psf(microscope)
    return freeze_metadata(psf.astype(np.float32))


@pytest.fixture(scope="session")
def ideal_photon_camera(camera_calibration):
    """Use the shared camera digitizer for ideal, unsigned photon observations."""
    return replace(
        camera_calibration, read_noise_e=0, electrons_per_adu=1, offset_adu=0
    )


@pytest.fixture
def camera_adc_case(
    independent_photon_scene_factory,
    mean,
    noise,
    full_model,
    camera_calibration,
    simulation_parameters,
):
    """Compare calibrated pixel draws with independent exact ADC moments."""
    from tests.simulation.camera import digitize
    from tests.simulation.camera_statistics import adc_moments

    camera = replace(camera_calibration, read_noise_e=noise)
    if full_model:
        scene = independent_photon_scene_factory()
        raw = forward_model(
            scene.density,
            Acquisition(
                scene.axes,
                (1, *simulation_parameters["camera_shape_yx"]),
                exposure=0,
                background_electrons=mean,
                seed=637,
            ),
            replace(scene.microscope, camera=camera),
        )
    else:
        raw = digitize(
            np.full(1_000_000, float(mean)), camera, seed=637 if mean == 0 else 31
        )
    return SimpleNamespace(raw=raw, camera=camera, moments=adc_moments(mean, camera))


@pytest.fixture
def measured_psf_calibration(tmp_path, psf_format):
    """Persist prescribed normalized calibration pixels through actual file writers."""
    import tifffile

    path = tmp_path / f"measured_psf.{psf_format}"
    kernel = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    kernel /= kernel.sum()

    write = (
        partial(np.save, path)
        if psf_format == "npy"
        else partial(tifffile.imwrite, path, photometric="minisblack", metadata=None)
    )
    write(kernel)
    return SimpleNamespace(path=path, kernel=kernel, write=write)


@pytest.fixture
def uniform_detector_scene(
    microscope_parameters, uniform_optical_calibration, simulation_parameters
):
    """Form a uniform physical emitter field with the existing optical model."""

    def create(projection=False):
        """Fix the emission dose before applying detector sensitivity and noise."""
        microscope = replace(
            microscope_parameters,
            fine_spacing_um=0.1,
            scan_step_um=0.4,
            quantum_efficiency=0.3,
            camera=replace(microscope_parameters.camera, electrons_per_adu=0.5),
        )
        shape = (
            1 if projection else simulation_parameters["whole_scan_planes"],
            *simulation_parameters["camera_shape_yx"],
        )
        means = uniform_optical_calibration(
            microscope,
            shape,
            geometry="cartesian" if projection else "oblique",
            photon_budget=(12000 / microscope.quantum_efficiency, 0),
        )
        np.testing.assert_allclose(means, 12000, rtol=2e-5)
        return SimpleNamespace(
            microscope=microscope,
            means=means,
            shape=shape,
        )

    return create


@pytest.fixture
def uniform_response_case(scan_planes, detector_shape):
    """Share prescribed constant fluorescence and an asymmetric detector response."""
    from scipy import ndimage

    response = np.broadcast_to(
        np.tile(np.array((0.25, 0.5, 1, 2), np.float32), detector_shape[1] // 4),
        detector_shape,
    )
    truth = np.full((scan_planes, *response.shape), 1200, np.float32)
    psf = np.ones((1 if scan_planes == 1 else 3, 3, 3), np.float32)
    psf /= psf.sum()
    measured = ndimage.convolve(truth, psf, mode="reflect") * response
    return SimpleNamespace(response=response, truth=truth, psf=psf, measured=measured)


@pytest.fixture
def uniform_detector_acquisition(
    tmp_path,
    opm_v2_acquisition_factory,
    uniform_detector_scene,
):
    """Write a planar fluorescent acquisition with nonuniform detector sensitivity."""
    from opm_processing.dataio.acquisition import ChannelMetadata
    from opm_processing.process import write_flatfield
    from tests.simulation.camera import digitize

    scene = uniform_detector_scene(projection=True)
    shape = scene.shape
    response = np.broadcast_to(
        np.repeat(np.array((0.25, 0.5, 1, 2), np.float32), shape[-1] // 4), shape[-2:]
    ).copy()
    # Detector sensitivity changes quantum efficiency after optical integration.
    # Nominal QE .3 times the largest relative response remains below one.
    assert scene.microscope.quantum_efficiency * response.max() < 1
    means = scene.means * response
    raw = digitize(means, scene.microscope.camera, seed=31)
    assert raw.max() < np.iinfo(np.uint16).max
    dataset = opm_v2_acquisition_factory(
        raw[None, None, None],
        name="uniform_detector",
        mode="projection",
        camera_offset=scene.microscope.camera.offset_adu,
        camera_conversion=scene.microscope.camera.electrons_per_adu,
        camera_read_noise_e=scene.microscope.camera.read_noise_e,
        channels=(ChannelMetadata(0, "637", 637, 10, 10),),
        scan_axis_step_um=scene.microscope.scan_step_um,
        stage_positions_zxy=((0, 0, 0),),
    )
    write_flatfield(
        tmp_path / "uniform_detector_flatfield.ome.tif",
        response[None, None],
        scene.microscope.pixel_size_um,
    )
    options = {
        "deconvolve": True,
        "flatfield_correction": True,
        "save_float32": False,
        "z_downsample_level": 1,
        "max_projection": False,
        "create_fused_max_projection": False,
        "write_fused_max_projection_tiff": False,
    }
    return SimpleNamespace(
        dataset=dataset,
        scene=scene,
        expectation=means,
        options=options,
        output=tmp_path / "uniform_detector_decon_projection.ome.zarr",
    )


@pytest.fixture(scope="session")
def fine_optical_images(microscope_parameters):
    """Blur a finite fluorescent object in physical space before sampling.

    A Gaussian fluorophore density describes a smooth, finite-size bead, not
    the optical PSF. The blur is the vectorial diffraction PSF. All three grids
    use the same physical object, wavelength, support and photon-density units.
    """
    result = []
    for spacing in (0.0575, 0.02875, 0.014375):
        # Shared physical boundaries must also coincide across refinements;
        # otherwise changes in zero-filled support masquerade as sampling error.
        microscope = replace(
            microscope_parameters,
            fine_spacing_um=spacing,
            psf_half_extent_zyx_um=(24 * 0.0575, 16 * 0.0575, 16 * 0.0575),
        )
        axes, psf = emission_psf(microscope, spacing)
        z, y, x = np.meshgrid(*axes, indexing="ij", sparse=True)
        center = (0.07, 0.11, -0.04)
        sigma = 0.12
        density = np.exp(
            -sum(
                (coord - origin) ** 2
                for coord, origin in zip((x, y, z), center, strict=False)
            )
            / (2 * sigma**2)
        ) / ((2 * np.pi) ** 1.5 * sigma**3)
        image = forward_model(
            density,
            Acquisition(axes, output="irradiance"),
            microscope,
        )
        result.append((axes, psf, image))
    return freeze_metadata(result)


@pytest.fixture(scope="session")
def linear_camera_field():
    """Known concentration ramp, with an even row count and shifted XYZ origin."""
    axes = tuple(np.linspace(-5, 5, 101) for _ in range(3))
    z, y, x = np.meshgrid(*axes, indexing="ij", sparse=True)
    return AnalyticalCameraField(
        axes=freeze_metadata(axes),
        field=freeze_metadata(100 + 2 * x + 3 * y + 5 * z),
        shape=(7, 12, 9),
        center=(0.03, -0.12, 0.21),
    )


@pytest.fixture(scope="session")
def quadratic_camera_field():
    """Share a quadratic irradiance with a known trilinear interpolation bound."""
    axes = tuple(np.arange(-40, 41) * 0.0025 for _ in range(3))
    z, y, x = np.meshgrid(*axes, indexing="ij", sparse=True)
    return AnalyticalCameraField(
        axes=freeze_metadata(axes),
        field=freeze_metadata(10 + 2 * x**2 + y**2 + z**2),
        shape=(1, 1, 1),
        center=(0, 0, 0),
    )


@pytest.fixture
def discrete_optical_case(factor, nonuniform):
    """Blur a prescribed positive 3D object for full and tiled operator units."""
    from scipy import ndimage

    scan, row, column = np.indices((31, 24, 26), dtype=float)
    truth = (
        100 + 50 * np.cos(scan / 3) ** 2 + 30 * np.sin((row + column) / 4) ** 2
    ).astype(np.float32)
    psf = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    psf /= psf.sum()
    response = (
        np.broadcast_to(np.linspace(0.3, 2, truth.shape[-1]), truth.shape[-2:])
        if nonuniform
        else np.ones(truth.shape[-2:])
    )
    boundary = "reflect" if factor is None else "constant"
    expectation = ndimage.convolve(truth, psf, mode=boundary) * response
    measured = expectation if factor is None else expectation[::factor]
    return SimpleNamespace(
        measured=measured.astype(np.float32),
        psf=psf,
        response=response,
        truth=truth,
        expectation=expectation,
    )


@pytest.fixture
def production_psf_parameters(microscope_parameters):
    """Provide explicit optical support and taper calibration for generated kernels."""
    microscope = microscope_parameters
    return {
        "lens": dict(microscope.psf_parameters, NA=microscope.numerical_aperture),
        "skewed_depth_um": 0.0,
        "projection_depth_um": 0.0,
        "projection_nz": 3,
        "projection_dz_um": microscope.fine_spacing_um,
        "projection_nxy": 15,
        "taper_sigma_px_3d": 4.0,
        "taper_sigma_px_2d": 4.0,
        "depth_scale_um": 100.0,
        "depth_width_scale": 4.0,
        "support_fwhms": 4.0,
        "grid_oversampling": 2,
    }


@pytest.fixture(params=[(0.4, (5, 17, 17)), (1.2, (3, 17, 17))])
def production_point_acquisition(
    request, microscope_parameters, production_psf_parameters
):
    """Share production optics between fine-grid simulation and deconvolution.

    Kernel probabilities are conditioned on the finite camera ROI. Unit-mass
    normalization is fixed before sampling camera data and does not fit brightness.
    An infinite taper width selects the untapered PSF used by this simulation.
    """
    from opm_processing.imageprocessing.opmpsf import generate_skewed_psf

    step, shape = request.param
    microscope = replace(
        microscope_parameters,
        scan_step_um=step,
        pixel_samples=12,
        psf_half_extent_zyx_um=(0.6, 2.2, 2.2),
    )
    expectations = []
    for spacing in (0.02, 0.01):
        axis = np.arange(-1, 2) * spacing
        density = np.zeros((3, 3, 3))
        deposit_point(density, (axis,) * 3, (0, 0, 0), 1)
        expectations.append(
            forward_model(
                density,
                Acquisition(
                    (axis,) * 3,
                    shape,
                    output="expectation",
                    camera_photon_budget=(1000, 0),
                ),
                replace(microscope, fine_spacing_um=spacing),
            )
        )
    parameters = dict(production_psf_parameters, taper_sigma_px_3d=np.inf)
    kernels = {}
    for samples in (1, 2, 3):
        kernel = generate_skewed_psf(
            microscope.wavelength_um,
            microscope.pixel_size_um,
            step,
            microscope.angle_deg,
            parameters=dict(parameters, grid_oversampling=samples),
        )
        region = tuple(
            slice((n - size) // 2, (n + size) // 2)
            for n, size in zip(kernel.shape, shape, strict=True)
        )
        kernel = kernel[region]
        kernels[samples] = kernel / kernel.sum()
    return SimpleNamespace(
        expectations=freeze_metadata(expectations),
        kernels=freeze_metadata(kernels),
    )


@pytest.fixture(scope="session")
def noisy_scene_masks(microscope_parameters, independent_photon_scene_factory):
    """Reuse fixed physical apertures independently of dose and illumination."""
    from opm_processing.imageprocessing.opmpsf import (
        camera_grid_center,
        get_skewed_coords,
        integrate_camera_pixels,
    )

    @lru_cache(maxsize=2)
    def create(kind, shape, integration, *, large=True):
        """Sample the original object and its finite optical support once."""
        microscope = microscope_parameters
        scene = independent_photon_scene_factory(
            kind,
            large=large,
            integration_scan_planes=shape[0] if integration else None,
        )
        sensor_axes = centered_sensor_axes(
            shape,
            (
                microscope.scan_step_um,
                microscope.pixel_size_um,
                microscope.pixel_size_um,
            ),
        )
        columns = sensor_axes[2]
        supported = (columns >= scene.axes[2][0] - microscope.pixel_size_um / 2) & (
            columns <= scene.axes[2][-1] + microscope.pixel_size_um / 2
        )
        source = np.zeros(shape, bool)
        if supported.any():
            source[..., supported] = (
                integrate_camera_pixels(
                    scene.density,
                    scene.axes,
                    (*sensor_axes[:2], columns[supported]),
                    pixel_size_um=microscope.pixel_size_um,
                    theta_deg=microscope.angle_deg,
                    samples=microscope.pixel_samples,
                    area_integral=False,
                )
                > 0
            )
        theta = np.deg2rad(microscope.angle_deg)
        x, y, z = get_skewed_coords(
            shape, microscope.pixel_size_um, microscope.scan_step_um, theta
        )
        center = camera_grid_center(
            shape,
            microscope.pixel_size_um,
            microscope.scan_step_um,
            microscope.angle_deg,
        )
        dark = np.zeros(shape, bool)
        for coordinate, gt_axis, psf_axis, half_footprint in zip(
            (z - center[0], y - center[1], x - center[2]),
            scene.axes,
            scene.psf_axes,
            microscope.pixel_size_um / 2 * np.array((np.sin(theta), np.cos(theta), 1)),
            strict=True,
        ):
            dark |= (coordinate + half_footprint < gt_axis[0] + psf_axis[0]) | (
                coordinate - half_footprint > gt_axis[-1] + psf_axis[-1]
            )
        assert dark.any()
        for array in (source, dark):
            array.setflags(write=False)
        return source, dark

    return create


@pytest.fixture(
    scope="session",
    params=[
        pytest.param(
            (kind, profile, wavelength, 0, exposure_ms),
            id=f"{kind}-{wavelength}nm-{profile}-{exposure_ms}ms",
        )
        for kind in ("points", "sensor-sphere")
        for wavelength in CHANNELS_NM
        for profile in ILLUMINATION_PROFILES
        for exposure_ms in (0.5, 10)
    ]
    + [
        pytest.param(
            (kind, profile, 637, budget, None), id=f"{kind}-{profile}-dose{budget}"
        )
        for kind in ("points", "line-pairs", "sphere", "siemens-star")
        for profile in ILLUMINATION_PROFILES
        for budget in range(3)
    ],
)
def physical_camera_sample(
    request,
    simulation_parameters,
    independent_photon_scene_factory,
    simulated_camera,
    noisy_scene_masks,
):
    """Expose the same native optical field at two durations and retain dose controls."""
    from tests.simulation.scenes import acquisition_shape

    kind, profile, wavelength_nm, budget_index, exposure_ms = request.param
    wavelength_um = wavelength_nm / 1000
    scene = independent_photon_scene_factory(kind, wavelength_um=wavelength_um)
    scans, _, _ = acquisition_shape(scene, include_psf=True)
    height, width = simulation_parameters["camera_shape_yx"]
    # The archived 10-um sphere needs the wider 384-row camera crop.
    shape = (scans, 384 if kind == "sphere" else height, width)
    budget = tuple(simulation_parameters["photon_budgets"][budget_index])
    seed = simulation_parameters["camera_seed"]
    # The nominal photon budget is per 10 ms, before shot and read noise.
    exposure = 1.0 if exposure_ms is None else exposure_ms / 10
    if exposure_ms is not None:
        # Independent exposures, with seed + 1 reserved for held-out measurements.
        seed += 1000 * wavelength_nm + round(10 * exposure_ms)
    observation = simulated_camera(
        shape,
        kind=kind,
        illumination_profile=profile,
        wavelength_um=wavelength_um,
        exposure=exposure,
        budget=budget,
        seed=seed,
    )
    source, dark = noisy_scene_masks(kind, shape, False, large=False)
    assert source.any() and dark.any()
    return SimpleNamespace(
        observation=observation,
        kind=kind,
        exposure=exposure,
        exposure_ms=exposure_ms,
        source=source,
        dark=dark,
        profile=profile,
        budget=budget,
        seed=seed,
    )


@pytest.fixture(scope="session")
def noisy_extended_scene(
    request,
    microscope_parameters,
    simulation_parameters,
    simulated_camera,
    noisy_scene_masks,
):
    """Observe fixed extended emitters with calibrated noisy camera exposures."""
    config = simulation_parameters
    kind, profile, budget, layout = request.param[:4]
    integration = len(request.param) > 4 and request.param[4]
    microscope = replace(
        microscope_parameters, scan_step_um=config["microscope"]["scan_step_um"]
    )
    shape = (
        config[f"{layout}_scan_planes"],
        *config["camera_shape_yx"],
    )
    observation = simulated_camera(
        shape,
        kind=kind,
        large=True,
        integration=integration,
        illumination_profile=profile,
        step=microscope.scan_step_um,
        conversion=microscope.camera.electrons_per_adu,
        budget=tuple(config["photon_budgets"][budget]),
        seed=config["camera_seed"],
    )
    expectation, raw = observation.expectation, observation.raw
    source, dark = noisy_scene_masks(kind, shape, integration)
    assert not np.any(expectation, where=dark)
    for array in (expectation, raw):
        array.setflags(write=False)
    return microscope, expectation, raw, source, dark


@pytest.fixture(scope="session")
def planar_point_model():
    """Return two known emitters and the normalized central YX PSF used to blur them.

    Returns
    -------
    tuple
        Float32 YX truth, normalized YX PSF and asymmetric SYX PSF whose central
        plane defines native 2D reconstruction. Other planes must not contribute.
    """
    y, x = np.mgrid[-3:4, -3:4]
    central = np.exp(-(y**2 + x**2) / 8).astype(np.float32)
    central /= central.sum()
    psf = np.stack((np.ones_like(central), central * 7, np.ones_like(central) * 100))
    truth = np.zeros((41, 43), np.float32)
    truth[12, 13] = 2000
    truth[28, 30] = 3000
    return truth, central, psf


@pytest.fixture(scope="session")
def reconstruction_psf(acquisition_metadata):
    """Cache production optical kernels with the original bounded tail crop."""
    from opm_processing.dataio.deconvolution import psf_parameters_from_metadata
    from opm_processing.imageprocessing.opmpsf import generate_skewed_psf

    parameters = psf_parameters_from_metadata(acquisition_metadata)

    @lru_cache(maxsize=3)
    def generate(wavelength, scan_step):
        """Retain at least 99.85 percent of the full production kernel energy."""
        psf = generate_skewed_psf(
            em_wvl=wavelength,
            pixel_size_um=0.115,
            scan_axis_step_um=scan_step,
            theta_deg=30,
            parameters=parameters,
        ).copy()
        psf /= psf.sum()
        slices = []
        for axis, size in enumerate(psf.shape):
            marginal = psf.sum(axis=tuple(i for i in range(3) if i != axis))
            center = size // 2
            radius = next(
                r
                for r in range(center + 1)
                if marginal[center - r : center + r + 1].sum() >= 0.9995
            )
            slices.append(slice(center - radius, center + radius + 1))
        cropped = psf[tuple(slices)]
        assert cropped.sum() >= 0.9985
        return (cropped / cropped.sum()).astype(np.float32)

    return generate


@pytest.fixture(scope="session")
def specimen():
    """Restore the original voxel-integrated bead and filament regression object."""
    from tests.simulation.objects import fluorescent_specimen

    return fluorescent_specimen((73, 65, 49), 0.2)


@pytest.fixture(scope="session")
def hollow_shell_deskew():
    """Restore the original analytical shell with complete optical context."""
    from scipy.ndimage import convolve, map_coordinates

    from opm_processing.imageprocessing.opmtools import deskew_shape_estimator

    geometry = {"theta": 30, "distance": 0.4, "pixel_size": 0.115}
    shape = (20, 40, 40)
    lab_shape, _, _, _ = deskew_shape_estimator(
        shape, **geometry, crop_after_deskew=False, downsample_factor=1
    )
    z, y, x = np.indices(lab_shape, dtype=np.float32)
    # Translate the original shell away from all camera/scan boundaries.
    center, radii = (9.5, 51.0, 20.0), (3.5, 13.0, 6.5)
    radius = np.sqrt(
        sum(
            ((coordinate - c) / r) ** 2
            for coordinate, c, r in zip((z, y, x), center, radii, strict=True)
        )
    )
    truth = (7000 * np.exp(-0.5 * ((radius - 1) / 0.13) ** 2)).astype(np.float32)
    scan, row, column = np.indices(shape, dtype=np.float32)
    sharp = map_coordinates(
        truth,
        (row * np.sin(np.pi / 6), scan * 0.4 / 0.115 + row * np.cos(np.pi / 6), column),
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    ).astype(np.uint16)
    pz, py, px = np.mgrid[-2:3, -3:4, -3:4]
    psf = np.exp(-0.5 * (pz**2 + (py**2 + px**2) / 1.5**2)).astype(np.float32)
    psf /= psf.sum()
    observed = (
        np.random.default_rng(91)
        .poisson(convolve(sharp.astype(np.float32), psf, mode="constant"))
        .astype(np.float32)
    )
    return SimpleNamespace(
        truth=truth,
        observed=observed,
        psf=psf,
        geometry=geometry,
        center=center,
        radii=radii,
    )


@pytest.fixture(scope="session", params=("x", "y", "z"))
def rayleigh_pair(request, optical_psf, microscope_parameters):
    """Restore physical first-minimum pairs using the existing optical simulator."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.signal import find_peaks

    from tests.simulation.objects import centered_axis

    microscope = replace(
        microscope_parameters,
        fine_spacing_um=0.04,
        psf_half_extent_zyx_um=(3.0, 2.0, 2.0),
    )
    psf_axes, intensity = emission_psf(microscope, microscope.fine_spacing_um)
    field = RegularGridInterpolator(psf_axes, intensity, bounds_error=True)
    direction = np.eye(3)["xyz".index(request.param)]
    radius = np.arange(0, 1.8001, 0.005)
    profile = field(radius[:, None] * direction[::-1])
    minima, _ = find_peaks(-profile)
    assert minima.size, "Optical support must contain a directional first minimum"
    separation = radius[minima[0]]
    xyz = direction * separation / 2
    theta = np.deg2rad(microscope.angle_deg)
    offset = np.array(
        (
            (xyz[1] - xyz[2] / np.tan(theta)) / microscope.scan_step_um,
            xyz[2] / (microscope.pixel_size_um * np.sin(theta)),
            xyz[0] / microscope.pixel_size_um,
        )
    )
    shape = (
        2 * np.ceil((np.array(optical_psf.shape) - 1) / 2 + abs(offset)).astype(int) + 1
    )
    shape[0] = ((shape[0] - 1 + 11) // 12) * 12 + 1
    axes = tuple(centered_axis(e, microscope.fine_spacing_um) for e in (4.0, 3.0, 3.0))
    density = np.zeros(tuple(map(len, axes)), np.float32)
    for sign in (-1, 1):
        deposit_point(density, axes, direction * sign * separation / 2, 100000)
    expectation = forward_model(
        density, Acquisition(axes, tuple(shape), output="expectation"), microscope
    )
    return SimpleNamespace(
        psf=optical_psf,
        expectation=expectation,
        offset=offset,
        separation=separation,
        axis=request.param,
    )


@pytest.fixture(scope="session")
def complete_sparse_optical_volume(
    microscope_parameters,
    simulation_parameters,
    acquisition_metadata,
    uniform_optical_calibration,
):
    """Sample one bead and filament phantom before blur and on the oblique grid."""
    from opm_processing.dataio.deconvolution import psf_parameters_from_metadata
    from opm_processing.imageprocessing.opmpsf import generate_skewed_psf
    from tests.simulation.objects import centered_axis, fluorescent_specimen

    p = microscope_parameters
    # Even row and column counts keep the specimen centered on the full sensor.
    # Sixty intervals give both coarse scans the same endpoints and PSF margins.
    original, beads = fluorescent_specimen((61, 66, 50), p.scan_step_um)
    target_yx = simulation_parameters["camera_shape_yx"]
    padding = [(0, 0)]
    for size, target in zip(original.shape[1:], target_yx, strict=True):
        assert target >= size
        extra = target - size
        padding.append((extra // 2, extra - extra // 2))
    truth = np.pad(original, padding)
    psf = generate_skewed_psf(
        p.wavelength_um,
        p.pixel_size_um,
        p.scan_step_um,
        p.angle_deg,
        parameters=psf_parameters_from_metadata(acquisition_metadata),
    )
    for coordinates, size, support in zip(
        np.nonzero(truth), truth.shape, psf.shape, strict=True
    ):
        assert coordinates.min() >= support // 2
        assert coordinates.max() < size - support // 2
    axes = tuple(centered_axis(e, p.fine_spacing_um) for e in (1.0, 3.5, 1.6))
    density, _ = fluorescent_specimen(
        tuple(map(len, axes)), p.fine_spacing_um, cartesian=True
    )
    _, detection = camera_psf(p)
    signal = forward_model(
        density / detection, Acquisition(axes, truth.shape, output="expectation"), p
    )
    np.testing.assert_allclose(signal.sum(), truth.sum(), rtol=0.1)
    # Uniform fluorescence extends beyond the sensor, independently of the emitters.
    background = uniform_optical_calibration(
        p, truth.shape, photon_budget=(simulation_parameters["photon_budgets"][0][1], 0)
    )
    return SimpleNamespace(
        truth=truth + background,
        beads=beads,
        source=truth,
        background=background,
        expectation=signal + background,
        camera=p.camera,
        source_extent_zyx=tuple(
            axis[-1] + halo
            for axis, halo in zip(axes, p.psf_half_extent_zyx_um, strict=True)
        ),
    )


@pytest.fixture
def planar_camera_acquisition(
    request,
    planar_point_model,
    acquisition_metadata,
    microscope_parameters,
    simulation_parameters,
    opm_v2_acquisition_factory,
):
    """Image focal-plane emitters through the optical model and record raw ADUs."""
    from opm_processing.dataio.acquisition import ChannelMetadata
    from opm_processing.dataio.deconvolution import psf_parameters_from_metadata
    from opm_processing.imageprocessing.camera import camera_correct
    from opm_processing.imageprocessing.opmpsf import generate_proj_psf
    from tests.simulation.camera import digitize
    from tests.simulation.objects import centered_axis

    mode = request.param
    microscope = microscope_parameters
    camera = microscope.camera
    original, _, _ = planar_point_model
    padding = []
    for size, target in zip(
        original.shape, simulation_parameters["camera_shape_yx"], strict=True
    ):
        extra = target - size
        assert extra >= 0
        padding.append((extra // 2, extra - extra // 2))
    point_truth = np.pad(original, padding)
    points_yx = np.argwhere(point_truth > 0)
    # Optical blur acts on the physical emitter density before pixel integration.
    shape = (1, *point_truth.shape)
    pixel = microscope.pixel_size_um
    _, y, x = centered_sensor_axes(shape, (microscope.scan_step_um, pixel, pixel))
    axes = tuple(
        centered_axis(extent, microscope.fine_spacing_um)
        for extent in simulation_parameters["specimens"]["points"]["half_extent_zyx_um"]
    )
    density = np.zeros(tuple(map(len, axes)), np.float32)
    efficiency = microscope.detection_efficiency * microscope.quantum_efficiency
    for row, column in points_yx:
        deposit_point(
            density, axes, (x[column], y[row], 0), point_truth[row, column] / efficiency
        )
    channels = tuple(
        ChannelMetadata(c, f"{nm}nm", nm, 10.0, 10.0) for c, nm in enumerate((561, 637))
    )
    signals = []
    for channel in channels:
        wavelength = channel.wavelength_nm / 1000
        kernel = generate_proj_psf(
            wavelength,
            pixel,
            parameters=psf_parameters_from_metadata(acquisition_metadata),
        )[0]
        for coordinates, size, support in zip(
            points_yx.T, point_truth.shape, kernel.shape, strict=True
        ):
            assert coordinates.min() >= support // 2
            assert coordinates.max() < size - support // 2
        signals.append(
            forward_model(
                density,
                Acquisition(axes, shape, geometry="cartesian", output="expectation"),
                replace(microscope, wavelength_um=wavelength),
            )[0]
        )
    truth = np.empty((2, 2, 2, 1, *point_truth.shape), np.float32)
    raw = np.empty(truth.shape, np.uint16)
    for time, position, channel in np.ndindex(2, 2, 2):
        dose = 1 + time / 4 + channel / 2 + position / 8
        obj = point_truth * dose
        truth[time, position, channel, 0] = obj
        expectation = dose * signals[channel] + 0.25
        raw[time, position, channel, 0] = digitize(
            expectation, camera, seed=31 + 100 * time + 10 * position + channel
        )
    assert raw.max() < np.iinfo(np.uint16).max
    dataset = opm_v2_acquisition_factory(
        raw,
        name="planar_points",
        mode=mode,
        channels=channels,
        camera_offset=camera.offset_adu,
        camera_conversion=camera.electrons_per_adu,
        camera_read_noise_e=camera.read_noise_e,
        stage_positions_zxy=((0.0, 0.0, 0.0), (0.0, 20.0, 0.0)),
    )
    return SimpleNamespace(
        dataset=dataset,
        truth=truth,
        photons=camera_correct(raw, camera.offset_adu, camera.electrons_per_adu),
        mode=mode,
        points_yx=points_yx,
    )
