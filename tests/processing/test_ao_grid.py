"""Grid-AO extraction from the stage plans of the 4 × 4 sphere mosaic."""

import json
import warnings
from itertools import product, repeat
from pathlib import Path
from types import SimpleNamespace

import opm_v2.handlers.opm_data_handler  # noqa: F401 - import before pyfakefs
import pytest
import tensorstore as ts
import zarr
from fsspec.implementations.local import LocalFileSystem
from matplotlib import font_manager, get_data_path, pyplot
from opm_v2.utils.position_tools import (
    oblique_camera_extents_um,
    plan_ao_grid,
    rounded_geometry_metadata,
    tile_footprints_um,
)
from opm_v2.utils.script_io import save_json
from pyfakefs.fake_filesystem_unittest import Patcher
from shapely.geometry import Polygon, mapping

from opm_processing.dataio.acquisition import inspect_acquisition
from opm_processing.dataio.ao_grid import read_ao_grid
from opm_processing.dataio.ao_results import (
    AOOptimizationResult,
    read_ao_layers,
    select_roi_ao,
)
from opm_processing.dataio.ngff import tczyx_image_metadata
from opm_processing.dataio.position_collection import create_position_collection
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.dataio.roi import roi_from_world_rectangle
from opm_processing.imageprocessing.coordinates import (
    STAGE_COORDINATE_VERSION,
    stage_positions_to_image_coordinates,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.lab_scene import _sphere_layout
from opm_processing.simulation.saving import _camera_events, save_acquisition

# prysm 0.21.1 reads its version through pkg_resources before pyfakefs starts.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "default",
        "pkg_resources is deprecated as an API",
        DeprecationWarning,
        r"prysm$",
    )
    from opm_processing.export_roi_ao import export_roi_ao

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def sphere_scan(simulation_parameters, camera_calibration):
    """Use the mosaic positions and 105-plane stage trajectory without rendering pixels."""
    settings = simulation_parameters["microscope"]
    pitch, angle = settings["pixel_size_um"], settings["angle_deg"]
    rows, columns = simulation_parameters["camera_shape_yx"]
    scan_extent, depth = oblique_camera_extents_um(rows, pitch, angle)
    width = columns * pitch
    z, x, centers = _sphere_layout(
        simulation_parameters["lab_scenes"],
        (depth, width),
        simulation_parameters["specimens"]["sphere"]["features"]["diameter_um"],
    )
    step = settings["scan_step_um"]
    scans = (xp.arange(-52, 53) * step).tolist()
    layout = SimpleNamespace(
        roi_z_um=z.tolist(),
        roi_x_um=x.tolist(),
        sphere_x_um=centers[:, 0].tolist(),
        positions=tuple(product(range(len(z)), range(len(x)))),
    )
    events = _camera_events(
        layout, scans, "stage", 488, step, 10.0, camera_calibration, angle
    )
    frame = to_host(
        xp.full((rows, columns), camera_calibration.offset_adu, dtype=xp.uint16)
    )
    return layout, events, frame, scan_extent, width


@pytest.fixture(scope="module")
def ao_plans(sphere_scan, simulation_parameters, request):
    """Plan nine measurements at each of the four physical depths."""
    layout, events, _, scan_extent, width = sphere_scan
    start = events[0].metadata["Stage"]["x_pos"]
    x = layout.roi_x_um
    plans = []
    for layer, height in enumerate(layout.roi_z_um):
        positions = [
            {
                "x": start,
                "lab_scan_um": start,
                "y": y,
                "z": -height,
                "scan_reference_z_um": -height,
                "depth_index": layer,
            }
            for y in x
        ]
        tiles = tile_footprints_um(
            positions,
            scan_displacements_um=-2 * start,
            camera_scan_extent_um=scan_extent,
            tile_width_um=width,
        )
        x0, x1 = tiles[0, :2]
        y0, y1 = tiles[0, 2], tiles[-1, 3]
        vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if getattr(request, "param", "rectangle") == "concave":
            # opm-v2's L-shaped region scaled to the sphere mosaic.
            x_cut, y_cut = x0 + (x1 - x0) / 5, y0 + (y1 - y0) / 5
            vertices[2:3] = [(x1, y_cut), (x_cut, y_cut), (x_cut, y1)]
        plans.append(
            plan_ao_grid(
                positions,
                position_indices=range(layer * len(x), (layer + 1) * len(x)),
                num_scan_positions=3,
                num_tile_positions=3,
                grid_bounds_um={"x": [x0, x1], "y": [y0, y1]},
                spatial_geometry={"roi_geometry_um": mapping(Polygon(vertices))},
                tile_bounds_um=tiles,
                angle_deg=simulation_parameters["microscope"]["angle_deg"],
                camera_zstage_orientation="positive",
            )
        )
    return plans


@pytest.fixture(scope="module")
def ao_states():
    """Identify each cell by starting defocus and three spherical updates in µm OPD."""
    amplitude = xp.arange(1, 37).reshape(4, 9, 1) / 1000
    states = xp.zeros((4, 9, 4, 32))
    for step, mode in enumerate((2, 7, 14, 23)):
        states[:, :, step:, mode] = (step + 1) * amplitude
    return to_host(states)


@pytest.fixture(scope="module")
def memory_folder(ao_plans):
    """Keep Python metadata and the native arrays in one in-memory filesystem."""
    context, open_store = ts.Context(), ts.open

    def open_in_memory(spec, **kwargs):
        # TensorStore bypasses pyfakefs. Share its native array headers with yaozarrs.
        path = Path(spec["kvstore"]["path"])
        memory = {"driver": "memory", "path": path.as_posix()}
        future = open_store({**spec, "kvstore": memory}, context=context, **kwargs)
        if kwargs.get("create") or spec.get("create"):
            fs.fs.create_file(
                path / "zarr.json", contents=future.result().kvstore["zarr.json"]
            )
        return future

    with pyplot.ioff(), Patcher() as fs, pytest.MonkeyPatch.context() as patch:
        fs.fs.add_real_directory(get_data_path(), read_only=True)
        patch.setenv("CUPY_CACHE_IN_MEMORY", "1")
        patch.setattr(ts, "open", open_in_memory)
        patch.setattr(
            LocalFileSystem, "cat_file", lambda _, path, **kw: Path(path).read_bytes()
        )
        yield Path("spheres.ome.zarr").resolve()
        # Release cached FreeType handles before the in-memory fonts disappear.
        font_manager._get_font.cache_clear()


@pytest.fixture(scope="module")
def stage_acquisition(sphere_scan, ao_plans, simulation_parameters, memory_folder):
    """Save the planned acquisition polygon and camera metadata with the real writer."""
    _, events, frame, _, _ = sphere_scan
    region = ao_plans[0]["spatial_geometry"]["roi_geometry_um"]
    polygon = {"vertices": region["coordinates"][0][:-1]}
    sizes = {"t": 1, "p": 16, "z": 105, "c": 1}
    save_acquisition(
        memory_folder,
        repeat(frame, len(events)),
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=simulation_parameters["microscope"]["pixel_size_um"],
        acquisition_metadata={
            "OPM": {"channel_ids": ["405nm", "488nm", "561nm", "637nm", "730nm"]},
            "acq_config": {
                "opm_mode": "stage",
                "AO": {
                    "ao_mode": "grid at start",
                    "active_channel_id": "561nm",
                    "num_scan_positions": 3,
                    "num_tile_positions": 3,
                },
            },
            "resolved_spatial_plan": {"regions": [{"polygon": polygon}]},
        },
    )
    return inspect_acquisition(memory_folder)


@pytest.fixture(scope="module")
def recorded_grid(ao_plans, ao_states, stage_acquisition):
    """Store prescribed modal states under the opm-v2 layer paths."""
    raw = stage_acquisition.path
    root = raw.with_name(f"{raw.stem}_ao_grid_results")
    for depth, plan in enumerate(ao_plans):
        layer = root / f"time_0_z_{depth}_ao_grid_results"
        save_json(
            rounded_geometry_metadata(plan["stage_positions"]),
            layer / "exp_stage_positions.json",
        )
        save_json(plan["ao_stage_positions"], layer / "ao_stage_positions.json")
        save_json(
            {
                "schema_version": 1,
                "units": "um",
                "correction_scope": "entire_tile",
                "position_indices": plan["position_indices"],
                "tile_ao_indices": plan["tile_ao_indices"],
                "cell_regions_um": plan["cell_regions_um"],
            },
            layer / "ao_grid_geometry.json",
        )
        for index, target in enumerate(plan["ao_stage_positions"]):
            path = layer / f"grid_pos_{index}" / "ao_results.zarr"
            readback = {axis: target[axis] for axis in "xyz"}
            # One recorded increment distinguishes readback from command.
            readback["x"] += 0.001
            zarr.open_group(
                path,
                mode="w",
                attributes={
                    "stage_position": readback,
                    "channel_states": [False, False, True, False, False],
                    "num_iterations": 1,
                    "modes_to_optimize": [7, 14, 23],
                },
            )
            history = ao_states[depth, index]
            for name, data in (
                ("starting_coeffs", history[0]),
                ("optimal_coeffs", history[1:]),
            ):
                array = ts.open(
                    {
                        "driver": "zarr3",
                        "kvstore": {"driver": "file", "path": str(path / name)},
                    },
                    shape=data.shape,
                    dtype=ts.float64,
                    create=True,
                ).result()
                array.write(data).result()
    return stage_acquisition


@pytest.fixture
def acquisition(request):
    """Start the shared fake filesystem after pytest plugins load their resources."""
    return request.getfixturevalue("recorded_grid")


@pytest.mark.parametrize("depth", range(4))
def test_recorded_ao_corrections(acquisition, ao_plans, ao_states, depth):
    """Recover global tile assignments and every saved state, including unused cells."""
    layers = read_ao_layers(acquisition, acquisition.path)
    layer, assignments, _, _ = layers[0, depth]
    plan = ao_plans[depth]
    assert assignments == dict(
        zip(plan["position_indices"], plan["tile_ao_indices"], strict=True)
    )
    for index, history in enumerate(ao_states[depth]):
        result = AOOptimizationResult(
            layer / f"grid_pos_{index}" / "ao_results.zarr", 0, index
        )
        xp.testing.assert_array_equal(result.starting_coefficients, history[0])
        xp.testing.assert_array_equal(result.optimal_coefficients, history[1:])
        xp.testing.assert_array_equal(result.final_coefficients, history[-1])


@pytest.fixture(scope="module")
def registered_preview(recorded_grid, sphere_scan):
    """Record the sphere mosaic at its known unshifted tile origins."""
    folder = recorded_grid.path.parent
    processed = folder / "spheres_deskewed.ome.zarr"
    preview = folder / "spheres_max_z_fused.ome.zarr"
    pitch = recorded_grid.pixel_size_um
    spacing = (2 * pitch, pitch, pitch)
    _, _, _, scan_extent, width = sphere_scan
    coordinates = {
        "opm_processing_coordinates": {
            "version": STAGE_COORDINATE_VERSION,
            "placement_stage_positions_zxy_um": recorded_grid.stage_positions_zxy,
        }
    }
    collection = create_position_collection(
        processed,
        (1, 16, 1, 64, 588, 1900),
        spacing,
        attributes=coordinates,
        stage_positions=recorded_grid.stage_positions_zxy,
        spatial_offset_um=(0, -scan_extent / 2, -width / 2),
    )
    origins = xp.asarray(
        stage_positions_to_image_coordinates(recorded_grid.stage_positions_zxy)
    ) + xp.asarray(collection.spatial_origins_zyx_um)
    tiles = [
        {
            "time_index": 0,
            "position_index": index,
            "origin_zyx_um": origin,
        }
        for index, origin in enumerate(origins.tolist())
    ]
    state = ProcessingState.create(
        processing_state_path(folder, "spheres"), recorded_grid.path
    )
    state.initialize_run(processed, configuration={}, overwrite=True)
    state.save_registration(processed, configuration={}, pairwise_metrics={})
    state.complete_registration(
        processed, fused_path=folder / "spheres_fused.ome.zarr", tiles=tiles
    )
    state.set_registered_max_projection(processed, max_projection_path=preview)
    image = tczyx_image_metadata([spacing], [tiles[0]["origin_zyx_um"]])
    zarr.open_group(
        preview,
        mode="w",
        attributes={
            **coordinates,
            "ome": image.model_dump(mode="json", exclude_none=True),
        },
    )
    return preview


@pytest.fixture
def preview(request):
    """Load the registered preview after pytest plugins initialize."""
    return request.getfixturevalue("registered_preview")


@pytest.mark.parametrize(
    "ao_plans", ["rectangle", "concave"], indirect=True, scope="module"
)
def test_registered_ao_grid(preview, ao_plans):
    """Compare intended centers with opm-v2, keeping stage readback independent."""
    grid = read_ao_grid(preview, timepoint=0)
    for index, (marker, target) in enumerate(
        zip(grid["stars"], ao_plans[0]["ao_stage_positions"], strict=True)
    ):
        assert marker["index"] == index
        assert (marker["display_row"], marker["display_column"]) == divmod(index, 3)
        # Polygon edges and stage commands are each recorded to the nearest nm.
        center_nm = xp.rint(1000 * xp.asarray(marker["world_yx_um"]))
        planned_nm = xp.rint(1000 * xp.asarray([-target["lab_scan_um"], target["y"]]))
        xp.testing.assert_allclose(center_nm, planned_nm, rtol=0, atol=1)
        saved = marker["saved_actual_sample"]
        assert saved["planned_stage_xyz_um"] == [target[axis] for axis in "xyz"]
        assert saved["stage_readback_xyz_um"] == [
            round(target["x"] + 0.001, 3),
            target["y"],
            target["z"],
        ]


@pytest.fixture
def sphere_roi(preview, sphere_scan, simulation_parameters, first, last):
    """Enclose the requested spheres in the registered mosaic."""
    x = sphere_scan[0].sphere_x_um
    radius = simulation_parameters["specimens"]["sphere"]["features"]["diameter_um"] / 2
    return roi_from_world_rectangle(
        preview, [(-radius, x[first] - radius), (radius, x[last] + radius)]
    )


@pytest.mark.parametrize(
    "first, last, columns, candidate_count",
    [
        # In the first row of spheres, even indices are inside tiles.
        (0, 0, [0], 1),
        (2, 2, [1], 1),
        (4, 4, [2], 1),
        (6, 6, [3], 1),
        # Include the shared sphere from either side of each change in correction.
        (0, 1, [0], 2),
        (1, 2, [1], 2),
        (4, 5, [2], 2),
        (5, 6, [3], 2),
        # Both central tiles use the same correction.
        (2, 4, [1, 2], 1),
    ],
)
def test_select_roi_ao(
    acquisition, sphere_roi, ao_plans, ao_states, columns, candidate_count
):
    """Select the dominant recorded correction at every depth, counting overlap once."""
    y0, y1, x0, x1 = sphere_roi.bounds_yx_um
    area = (y1 - y0) * (x1 - x0)
    records = select_roi_ao(acquisition, sphere_roi)
    for depth, (record, plan) in enumerate(zip(records, ao_plans, strict=True)):
        index = plan["tile_ao_indices"][columns[0]]
        assert record["depth_index"] == depth
        assert len(record["candidate_areas_um2"]) == candidate_count
        assert record["region_index"] == index
        assert record["position_indices"] == [
            plan["position_indices"][i] for i in columns
        ]
        assert record["area_um2"] == pytest.approx(area, rel=xp.finfo(xp.float64).eps)
        result = AOOptimizationResult(
            Path(record["result_path"]), record["ao_time_index"], record["region_index"]
        )
        xp.testing.assert_array_equal(
            result.final_coefficients, ao_states[depth, index, -1]
        )


@pytest.mark.parametrize("first, last, column", [(0, 0, 0), (2, 4, 1), (6, 6, 3)])
def test_export_roi_ao(acquisition, sphere_roi, ao_plans, ao_states, column):
    """Export each assigned cell relative to its own starting state at depth zero."""
    output = acquisition.path.parent / f"roi_{column}"
    export_roi_ao(acquisition, sphere_roi, output)
    saved = json.loads((output / "ao_corrections.json").read_text(encoding="utf-8"))
    for depth, (record, plan) in enumerate(
        zip(saved["corrections"], ao_plans, strict=True)
    ):
        index = plan["tile_ao_indices"][column]
        start = xp.asarray(ao_states[0, index, 0])
        final = xp.asarray(ao_states[depth, index, -1])
        assert record["depth_index"] == depth
        assert record["wavelength_nm"] == 561
        xp.testing.assert_array_equal(record["final_coefficients"], final)
        xp.testing.assert_array_equal(record["original_starting_coefficients"], start)
        xp.testing.assert_array_equal(record["relative_coefficients"], final - start)
