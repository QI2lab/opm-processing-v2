"""ROI selection and resume across a gap between tiles."""

import json

import pytest

pytestmark = [pytest.mark.usefixtures("cupy_gpu")]


@pytest.mark.unit
@pytest.mark.filterwarnings(
    "default:pkg_resources is deprecated as an API\\.:DeprecationWarning:prysm"
)
@pytest.mark.parametrize("normalize", [True, False])
def test_save_and_resume_rectangles_across_tile_gap(
    stage_coordinate_case,
    napari_model,
    monkeypatch,
    invoke_cli,
    small_cpu_kernels,
    normalize,
):
    """Keep drawn IDs across a gap and export only the clipped, covered regions."""
    import napari

    from opm_processing.dataio.roi import PhysicalRoi
    from opm_processing.process import process_skewed

    case = stage_coordinate_case
    process_skewed(
        case.dataset.path, acquisition=case.dataset.metadata, z_downsample_level=1
    )
    monkeypatch.setattr(napari, "Viewer", lambda: napari_model)

    def draw():
        """Cross the top edge, draw in the gap and off-canvas, then on tile zero."""
        shapes = napari_model.layers.selection.active
        for y0, y1 in ((-2, 8), (20, 25), (-10, -5), (52, 58)):
            shapes.add([[y0, 0], [y0, 4], [y1, 4], [y1, 0]], shape_type="rectangle")

    monkeypatch.setattr(napari, "run", draw)
    directory = case.directory / "roi_exports"
    for _ in range(2):
        result = invoke_cli(
            "export-rois",
            case.directory,
            registration_channel=0,
            tiff=True,
            normalize_depth_intensity=None if normalize else False,
        )
        for name in ("roi_001", "roi_004"):
            report = directory / name / "sample_depth_histograms.json"
            assert json.loads(report.read_text())["enabled"] is normalize
        assert "Skipping roi_002" in result.output
        assert "Skipping roi_003" in result.output
        manifest = json.loads((directory / "selections.json").read_text())
        assert manifest["rois"] == [f"roi_{i:03d}/roi.json" for i in range(1, 5)]
        saved = [PhysicalRoi.read(directory / path) for path in manifest["rois"]]
        assert [roi.position_indices for roi in saved] == [(1,), None, None, (0,)]
        assert saved[0].bounds_yx_um == (-160, -152, 20, 24)
        assert saved[2].bounds_yx_um == (-170, -165, 20, 24)
        assert sorted(p.name for p in directory.glob("*/*.ome.tiff")) == [
            "sample_roi_001.ome.tiff",
            "sample_roi_004.ome.tiff",
        ]
        monkeypatch.setattr(napari, "run", lambda: pytest.fail("Unexpected redraw"))
