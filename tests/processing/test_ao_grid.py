"""Grid-AO extraction from the stage plans of the 4 × 4 sphere mosaic."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import tensorstore as ts
import zarr
from fsspec.implementations.local import LocalFileSystem
from opm_v2.utils.position_tools import (
    oblique_camera_extents_um,
    plan_ao_grid,
    tile_footprints_um,
)
from opm_v2.utils.script_io import save_json
from pyfakefs.fake_filesystem_unittest import Patcher

from opm_processing.dataio.ao_results import AOOptimizationResult, read_ao_layers
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.lab_scene import _sphere_layout

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def ao_plans(simulation_parameters):
    """Plan nine measurements per depth on the 105-plane, 0.4 µm stage scan."""
    settings = simulation_parameters["microscope"]
    pitch, angle = settings["pixel_size_um"], settings["angle_deg"]
    rows, columns = simulation_parameters["camera_shape_yx"]
    scan_extent, depth = oblique_camera_extents_um(rows, pitch, angle)
    width = columns * pitch
    z, x, _ = _sphere_layout(
        simulation_parameters["lab_scenes"],
        (depth, width),
        simulation_parameters["specimens"]["sphere"]["features"]["diameter_um"],
    )
    start = 52 * settings["scan_step_um"]  # 105 planes centered on zero
    plans = []
    for layer, height in enumerate(z.tolist()):
        positions = [
            {
                "x": start,
                "lab_scan_um": start,
                "y": y,
                "z": -height,
                "scan_reference_z_um": -height,
                "depth_index": layer,
            }
            for y in x.tolist()
        ]
        tiles = tile_footprints_um(
            positions,
            scan_displacements_um=-2 * start,
            camera_scan_extent_um=scan_extent,
            tile_width_um=width,
        )
        plans.append(
            plan_ao_grid(
                positions,
                position_indices=range(layer * len(x), (layer + 1) * len(x)),
                num_scan_positions=3,
                num_tile_positions=3,
                grid_bounds_um={"x": tiles[0, :2], "y": [tiles[0, 2], tiles[-1, 3]]},
                tile_bounds_um=tiles,
                angle_deg=angle,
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
def recorded_grid(ao_plans, ao_states):
    """Store prescribed modal states in memory under the opm-v2 layer paths."""
    context, open_store = ts.Context(), ts.open

    def open_in_memory(spec, **kwargs):
        # TensorStore bypasses pyfakefs. Share its native array headers with yaozarrs.
        path = Path(spec["kvstore"]["path"])
        memory = {"driver": "memory", "path": path.as_posix()}
        future = open_store({**spec, "kvstore": memory}, context=context, **kwargs)
        if kwargs.get("create"):
            fs.fs.create_file(
                path / "zarr.json", contents=future.result().kvstore["zarr.json"]
            )
        return future

    with Patcher() as fs, pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts, "open", open_in_memory)
        patch.setattr(
            LocalFileSystem, "cat_file", lambda _, path, **kw: Path(path).read_bytes()
        )
        raw = Path("spheres.ome.zarr").resolve()
        root = raw.with_name(f"{raw.stem}_ao_grid_results")
        positions = []
        for depth, plan in enumerate(ao_plans):
            layer = root / f"time_0_z_{depth}_ao_grid_results"
            positions.extend(
                (p["z"], p["lab_scan_um"], p["y"]) for p in plan["stage_positions"]
            )
            save_json(plan["stage_positions"], layer / "exp_stage_positions.json")
            save_json(plan["ao_stage_positions"], layer / "ao_stage_positions.json")
            save_json(
                {
                    "schema_version": 1,
                    "units": "um",
                    "correction_scope": "entire_tile",
                    "position_indices": plan["position_indices"],
                    "tile_ao_indices": plan["tile_ao_indices"],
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
        yield SimpleNamespace(path=raw, stage_positions_zxy=positions)


@pytest.mark.parametrize("depth", range(4))
def test_recorded_ao_corrections(recorded_grid, ao_plans, ao_states, depth):
    """Recover global tile assignments and every saved state, including unused cells."""
    layers = read_ao_layers(recorded_grid, recorded_grid.path)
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
