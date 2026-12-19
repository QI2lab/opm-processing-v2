"""Select maximum-Z ROIs, reconstruct raw regions, and export OME-Zarr/TIFF."""

import json
import shutil
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Annotated

import numpy as np
import typer
from yaozarrs import open_group, v05

from opm_processing.export_ome_tiff import (
    export_image,
    load_export_metadata,
    resolve_export_image,
)

if TYPE_CHECKING:
    from napari.components import ViewerModel
    from napari.layers import Image

from opm_processing.dataio.acquisition import (
    acquisition_stem,
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.dataio.deconvolution import (
    load_deconvolution_psfs,
    scan_upsample_from_metadata,
)
from opm_processing.dataio.position_collection import open_image_array
from opm_processing.dataio.processing_state import (
    ProcessingState,
    image_processing_state_path,
)
from opm_processing.dataio.roi import (
    ROI_PREVIEW_SUFFIXES,
    PhysicalRoi,
    projection_tile_footprints,
    roi_from_image_pixel_rectangle,
)
from opm_processing.process import (
    call_estimate_illuminations,
    flatfield_shape,
    read_current_flatfield,
    write_flatfield,
)
from opm_processing.process_roi import process_roi

app = typer.Typer(pretty_exceptions_enable=False)


def selection_paths_match(manifest: dict, acquisition: Path, preview: Path) -> bool:
    """Match saved selections after relocating their acquisition and preview.

    Parameters
    ----------
    manifest : dict
        Saved acquisition and preview paths from selections.json.
    acquisition : pathlib.Path
        Raw store selected from the current command input.
    preview : pathlib.Path
        Current preview used for the saved physical rectangles.

    Returns
    -------
    bool
        True for the same paths or the same relative layout under a new root.
    """
    path_type = (
        PureWindowsPath if PureWindowsPath(manifest["preview_path"]).drive else Path
    )
    saved_preview = path_type(manifest["preview_path"])
    saved_source = path_type(manifest["source_path"])
    if saved_preview.name != preview.name:
        return False
    if saved_source == acquisition:
        return True
    try:
        relative_source = saved_source.relative_to(saved_preview.parent)
    except ValueError:
        return False
    return preview.parent.joinpath(*relative_source.parts) == acquisition


def resolve_roi_source(root_path: Path) -> Path:
    """Find an existing maximum-Z preview for one acquisition.

    Parameters
    ----------
    root_path : pathlib.Path
        Raw acquisition, processed directory, or explicit maximum-Z store.

    Returns
    -------
    pathlib.Path
        Fused preview or single-position maximum-Z collection.

    Raises
    ------
    ValueError
        Input is ambiguous or no supported preview exists.
    """
    root_path = root_path.expanduser().resolve()
    suffixes = ROI_PREVIEW_SUFFIXES
    if any(root_path.name.endswith(suffix) for suffix in suffixes):
        if root_path.is_dir():
            return root_path
    store = (root_path / "zarr.json").is_file() or (root_path / ".zgroup").is_file()
    directory = root_path.parent if store else root_path
    stem = acquisition_stem(root_path) if store else None
    for suffix in suffixes:
        candidates = sorted(directory.glob(f"{stem or '*'}{suffix}"))
        candidates = [candidate for candidate in candidates if candidate.is_dir()]
        if len(candidates) > 1:
            raise ValueError(
                "Multiple previews found; pass the intended maximum-Z OME-Zarr path"
            )
        if candidates:
            return candidates[0]
    try:
        raw = inspect_acquisition(root_path).path
    except (ValueError, FileNotFoundError):
        raw = root_path
    raise ValueError(
        f"No deskewed maximum-Z preview found in {directory}. Create one first:\n"
        f'uv run process "{raw}" --no-deconvolve'
    )


def configure_roi_projection(viewer: "ViewerModel", layers: list["Image"]) -> None:
    """Show a full-depth maximum projection using napari's Z slice margins.

    Parameters
    ----------
    viewer : napari.components.ViewerModel
        Viewer containing the acquired time, channel and spatial dimensions.
    layers : list of napari.layers.Image
        Image layers whose full Z extent will be projected.
    """
    viewer.dims.ndisplay = 2
    viewer.dims.order = tuple(range(viewer.dims.ndim))
    z_axis = viewer.dims.ndim - 3
    start, stop, step = viewer.dims.range[z_axis]
    for layer in layers:
        layer.projection_mode = "max"
    viewer.dims.set_point(z_axis, (start + stop) / 2)
    thickness = [0.0] * viewer.dims.ndim
    # Dims ranges are inclusive world coordinates. Pad by one sample on each
    # side so napari's rounded slice bounds include both boundary planes at
    # every pyramid level, including translated stacks with odd Z sizes.
    thickness[z_axis] = stop - start + 2 * step
    viewer.dims.thickness = tuple(thickness)


def rectangle_bounds(
    vertices: np.ndarray, shape: tuple[int, ...], *, keep_outside: bool = False
) -> tuple[int, int, int, int]:
    """Round outward on the level-zero grid and clip to the image extent.

    Parameters
    ----------
    vertices : numpy.ndarray
        Four axis-aligned rectangle vertices in level-zero data coordinates.
    shape : tuple of int
        Full image dimensions, ending in YX.
    keep_outside : bool
        Retain a wholly outside rectangle at its drawn location for saving.

    Returns
    -------
    tuple[int, int, int, int]
        Clipped start-inclusive, stop-exclusive bounds y0, y1, x0, x1.

    Raises
    ------
    ValueError
        The rectangle is invalid, rotated, nonfinite or outside the image
        when keep_outside is false.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[0] != 4 or vertices.shape[1] < 2:
        raise ValueError("Expected four rectangle vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("ROI coordinates must be finite")
    if not np.allclose(vertices[:, :-2], vertices[0, :-2], rtol=0, atol=1e-7):
        raise ValueError("Draw rectangles in the YX view")
    points = vertices[:, -2:]
    if np.any(np.ptp(points, axis=0) <= 1e-7) or not np.all(
        np.isclose(points, points.min(axis=0), rtol=0, atol=1e-7)
        | np.isclose(points, points.max(axis=0), rtol=0, atol=1e-7)
    ):
        raise ValueError("ROIs must be axis-aligned YX rectangles")
    start = np.floor(points.min(axis=0) + 1e-7)
    stop = np.ceil(points.max(axis=0) - 1e-7)
    low = np.maximum(0, start)
    high = np.minimum(shape[-2:], stop)
    if np.any(high <= low):
        if not keep_outside or np.any(stop <= start):
            raise ValueError("ROI does not intersect the image")
        low, high = start, stop
    return int(low[0]), int(high[0]), int(low[1]), int(high[1])


def select_rois(
    source: Path,
    shape: tuple[int, ...],
    *,
    figure_path: Path | None = None,
    saved_rois: list[PhysicalRoi] | None = None,
    ao_grid: bool = False,
    ao_root: Path | None = None,
) -> list[tuple[int, int, int, int]]:
    """Use napari's image transform to obtain level-zero data coordinates.

    Image world_to_data uses the base image transform, regardless of the
    pyramid level currently rendered. Never multiply by the active level's
    downsampling factor.

    Parameters
    ----------
    source : pathlib.Path
        Maximum-Z image or single-position collection to open in napari.
    shape : tuple of int
        Level-zero image dimensions, ending in YX.
    figure_path : pathlib.Path or None
        Save a JPEGli overview using the chosen napari channel display.
    saved_rois : list of PhysicalRoi or None
        Existing physical rectangles to display read-only when adding a missing figure.
    ao_grid : bool
        Add the approved acquisition-polygon grid to the overview.
    ao_root : pathlib.Path or None
        Explicit AO result root for the optional grid overlay.

    Returns
    -------
    list of tuple[int, int, int, int]
        Selected rectangles as level-zero y0, y1, x0, x1 bounds.
    """
    import napari
    from napari.settings import get_settings

    root = open_group(source)
    metadata = root.ome_metadata()
    if isinstance(metadata, v05.Bf2Raw):
        series = root["OME"].ome_metadata().series
        if len(series) != 1:
            raise ValueError("ROI viewing requires a fused or single-position preview")
    viewer = napari.Viewer()
    layers = viewer.open(str(source), plugin="napari-ome-zarr")
    reference = layers[0]
    if isinstance(metadata, v05.Bf2Raw):
        placement = projection_tile_footprints(source)[0]["origin_zyx_um"]
        for layer in layers:
            layer.translate = (*layer.translate[:-3], *placement)
    elif isinstance(metadata, v05.Image):
        multiscale = metadata.multiscales[0]
        translation = multiscale.datasets[0].translation_transform
        if translation is not None:
            placement = tuple(
                value
                for axis, value in zip(
                    multiscale.axes, translation.translation, strict=True
                )
                if axis.type != "channel"
            )
            for layer in layers:
                layer.translate = placement
    configure_roi_projection(viewer, layers)
    # Each ROI spans all Z and timepoints. A 2D overlay also avoids napari's
    # integer shape-slice keys hiding rectangles at fractional world Z values.
    rois = viewer.add_shapes(
        name="export ROIs",
        ndim=2,
        # Shapes keeps float32 vertices. Store local pixel coordinates rather
        # than large stage coordinates, preserving subpixel drawing precision.
        scale=reference.scale[-2:],
        translate=reference.translate[-2:],
        units=reference.units[-2:],
        shape_type="rectangle",
        edge_color="white",
        edge_width=3,
        face_color=[1, 1, 1, 0.15],
    )
    rois.mode = "add_rectangle"
    if saved_rois is not None:
        for roi in saved_rois:
            y0, y1, x0, x1 = roi.bounds_yx_um
            rois.add(
                [
                    rois.world_to_data(vertex)
                    for vertex in ((y0, x0), (y0, x1), (y1, x1), (y1, x0))
                ],
                shape_type="rectangle",
            )
        rois.editable = False
        rois.mode = "pan_zoom"

    def current_bounds() -> list[tuple[int, int, int, int]]:
        """Read the actual shapes through the image's calibrated transform."""
        if any(kind != "rectangle" for kind in rois.shape_type):
            raise ValueError("Only rectangle ROIs are supported")
        return [
            rectangle_bounds(
                np.asarray(
                    [
                        reference.world_to_data(rois.data_to_world(vertex))
                        for vertex in vertices
                    ]
                ),
                shape,
                keep_outside=True,
            )
            for vertices in rois.data
        ]

    errors = []
    if figure_path is not None:
        from qtpy.QtCore import QEvent, QObject

        from opm_processing.roi_figures import export_roi_overview

        class CaptureOverview(QObject):
            """Export before Qt destroys the viewer's selected display state."""

            exporting = False

            def eventFilter(self, watched: QObject, event: QEvent) -> bool:
                """Capture the overview on close without swallowing errors."""
                if event.type() == QEvent.Type.Close and self.exporting:
                    event.ignore()
                    return True
                if event.type() == QEvent.Type.Close:
                    self.exporting = True
                    errors.clear()
                    try:
                        bounds = [
                            box
                            for box in current_bounds()
                            if 0 <= box[0] < shape[-2] and 0 <= box[2] < shape[-1]
                        ]
                        if bounds:
                            typer.echo("Exporting JPEGli ROI overview...")
                            export_roi_overview(
                                viewer,
                                layers,
                                source,
                                bounds,
                                figure_path,
                                ao_grid=ao_grid,
                                ao_root=ao_root,
                            )
                    except Exception as error:
                        errors.append(error)
                    finally:
                        self.exporting = False
                return False

        capture = CaptureOverview(viewer.window._qt_window)
        viewer.window._qt_window.installEventFilter(capture)
    typer.echo(
        "Saved ROIs are fixed. Adjust channels/colors/contrast and close napari to save the overview."
        if saved_rois is not None
        else "Viewing a full-Z maximum projection. Right-click the Z slider to adjust "
        "slice thickness. Draw YX rectangles, then close napari to export all Z, "
        "channels, and timepoints."
    )
    settings = get_settings().application
    confirm_close = settings.confirm_close_window
    settings.confirm_close_window = False
    try:
        napari.run()
    finally:
        settings.confirm_close_window = confirm_close
    if errors:
        raise RuntimeError("Could not export the ROI overview") from errors[-1]
    return current_bounds()


@app.command(
    help="Draw multiple XY ROIs on an existing maximum-Z preview. Close napari to process their raw data and export full-depth OME-Zarr images, optionally with OME-TIFF."
)
def export_rois(
    root_path: Annotated[
        Path,
        typer.Argument(
            help="Raw acquisition, processed directory, or maximum-Z preview."
        ),
    ],
    registration_channel: Annotated[
        int,
        typer.Option(
            min=0, help="Required zero-based channel index for ROI registration."
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(help="Destination; defaults to roi_exports beside the preview."),
    ] = None,
    deconvolve: Annotated[
        bool,
        typer.Option(
            "--deconvolve/--no-deconvolve",
            help="Crop raw tiles with PSF and registration support before deconvolution and deskewing.",
        ),
    ] = False,
    tiff: Annotated[
        bool, typer.Option(help="Also write compressed OME-BigTIFF; retain OME-Zarr.")
    ] = False,
    figures: Annotated[
        bool,
        typer.Option(
            help="Also save a JPEGli ROI overview; both AO pupil types export automatically."
        ),
    ] = False,
    ao_grid: Annotated[
        bool,
        typer.Option(
            help="Add the saved acquisition polygon, equal-area Grid-AO lines and intended-center stars to the overview; implies --figures."
        ),
    ] = False,
    ao_root: Annotated[
        Path | None,
        typer.Option(help="Saved AO grid directory; default automatic discovery."),
    ] = None,
    ao_wavelength_nm: Annotated[
        float | None,
        typer.Option(
            min=0, help="AO phase display wavelength; default recorded AO illumination."
        ),
    ] = None,
    flatfield_correction: bool = False,
    content_aware: Annotated[
        bool, typer.Option(help="Use GPU DCT-entropy weighting in ROI overlaps.")
    ] = False,
    save_float32: bool = False,
    z_downsample_level: Annotated[int, typer.Option(min=1)] = 1,
    decon_crop_scan: Annotated[int | None, typer.Option(min=1)] = None,
    decon_gpu_id: Annotated[int, typer.Option(min=0)] = 0,
    decon_verbose: Annotated[
        int,
        typer.Option(min=0, help="Deconvolution diagnostics: 0 off (default), 1 on."),
    ] = 0,
    decon_psf_paths: list[Path] | None = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Reuse saved selections and compatible checkpoints. --no-resume redraws and restarts.",
        ),
    ] = True,
    workers: Annotated[int, typer.Option(min=1, help="TIFF compression workers.")] = 4,
    flatfield_without_fixed_gain: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            resolve_path=True,
            help="Apply a full-camera BaSiC TIFF fitted without the fixed stage gain. Disables the automatic gain for this run.",
        ),
    ] = None,
    fit_flatfield_without_fixed_gain: Annotated[
        bool,
        typer.Option(
            "--fit-flatfield-without-fixed-gain",
            help="Fit BaSiC once on CUDA from the full raw acquisition. Disable the automatic stage gain.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Keep the destination's saved rectangles and rebuild all their outputs from scratch.",
        ),
    ] = False,
    normalize_depth_intensity: Annotated[
        bool,
        typer.Option(
            "--normalize-depth-intensity/--no-normalize-depth-intensity",
            help="Histogram-match each cropped depth layer to the first acquired depth per channel before blending.",
        ),
    ] = True,
) -> None:
    """Draw multiple XY ROIs, process their raw volumes, and export each result.

    Parameters
    ----------
    root_path : pathlib.Path
        Raw acquisition, processed directory, or existing maximum-Z preview.
    output : pathlib.Path or None
        Destination directory; None selects roi_exports beside the preview.
    deconvolve : bool
        Apply RLGC before orthogonal deskewing; disabled by default.
    tiff : bool
        Export OME-TIFF in addition to the final OME-Zarr image.
    figures : bool
        Also save a JPEGli overview. Both AO pupil types export automatically.
    ao_grid : bool
        Add the approved acquisition-polygon grid and intended stars to the overview.
    ao_root : pathlib.Path or None
        Explicit saved AO grid directory when automatic discovery is insufficient.
    ao_wavelength_nm : float or None
        Phase display wavelength override in nanometers.
    flatfield_correction : bool
        Reuse or estimate a detector-response flatfield.
    content_aware : bool
        Use GPU content-aware fusion of the processed ROI tiles.
    save_float32 : bool
        Preserve float32 intensities instead of writing uint16.
    z_downsample_level : int
        Output Z binning factor; one retains native orthogonal sampling.
    decon_crop_scan : int or None
        Retained scan planes per reconstruction chunk; None selects automatically.
    decon_gpu_id : int
        CUDA device index for RLGC.
    decon_verbose : int
        Reconstruction diagnostics: zero (default) disables them; one enables them.
    decon_psf_paths : list[pathlib.Path] or None
        Channel-ordered measured PSFs; None uses recorded theoretical calibration.
    registration_channel : int
        Required zero-based channel used for local registration of the ROI.
    resume : bool
        Reuse saved selections and compatible processing checkpoints.
    workers : int
        TIFF compression workers.
    flatfield_without_fixed_gain : pathlib.Path or None
        Full-acquisition field fitted without the automatic stage-camera gain.
    fit_flatfield_without_fixed_gain : bool
        Fit a new full-camera field on CUDA before processing any selected tiles.
    overwrite : bool
        Require saved rectangles and replace their outputs without resuming.
    normalize_depth_intensity : bool
        Match each channel's cropped depth histograms during fusion.
    """
    figures = figures or ao_grid
    source = resolve_roi_source(root_path)
    footprints = projection_tile_footprints(source)
    if not footprints:
        raise ValueError("The preview has no source tile footprints")
    suffix = next(
        suffix for suffix in ROI_PREVIEW_SUFFIXES if source.name.endswith(suffix)
    )
    stem = source.name.removesuffix(suffix)
    state = ProcessingState.read(image_processing_state_path(source, stem))
    acquisition = inspect_acquisition(state.source_path())
    acquisition.validate_processing_calibration()
    if acquisition.is_2d:
        raise ValueError("ROI reconstruction requires a raw oblique 3D acquisition")
    if registration_channel >= len(acquisition.channels):
        raise ValueError("Registration channel is outside the acquired channel range")
    if fit_flatfield_without_fixed_gain and flatfield_without_fixed_gain is not None:
        raise ValueError("Cannot supply a flatfield and request a new fit together")
    if fit_flatfield_without_fixed_gain or flatfield_without_fixed_gain is not None:
        calibration = acquisition.deconvolution or {}
        if calibration.get("detector_gain_x") is not None:
            raise ValueError("Cannot override an explicitly recorded detector_gain_x")
        acquisition = replace(
            acquisition, deconvolution={**calibration, "detector_gain_x": None}
        )
    if flatfield_without_fixed_gain is not None:
        expected_shape = flatfield_shape(acquisition)
        if read_current_flatfield(flatfield_without_fixed_gain, expected_shape) is None:
            raise ValueError(
                "Expected a current BaSiC flatfield fitted without detector gain "
                f"with positive finite values and shape {expected_shape} (ZCYX)"
            )
        typer.echo(
            f"Using flatfield without fixed gain: {flatfield_without_fixed_gain}"
        )
    destination = (
        output.expanduser().resolve() if output else source.parent / "roi_exports"
    )
    manifest_path = destination / "selections.json"
    overview_path = destination / "roi_overview.jpg"
    if overwrite and not manifest_path.is_file():
        raise ValueError(f"--overwrite requires saved rectangles in {manifest_path}")
    reuse_selections = resume or overwrite
    saved_manifest = manifest_path
    if resume and output is not None and not saved_manifest.is_file():
        saved_manifest = source.parent / "roi_exports" / "selections.json"
    if reuse_selections and saved_manifest.is_file():
        manifest = json.loads(saved_manifest.read_text(encoding="utf-8"))
        if not selection_paths_match(manifest, acquisition.path, source):
            raise ValueError(
                "Saved selections belong to a different acquisition or preview; choose another --output"
            )
        selections = [destination / name for name in manifest["rois"]]
        if overwrite and any(
            path.resolve().parent.parent != destination for path in selections
        ):
            raise ValueError("Cannot overwrite ROIs outside the destination folders")
        if saved_manifest != manifest_path:
            for name, target in zip(manifest["rois"], selections, strict=True):
                PhysicalRoi.read(saved_manifest.parent / name).write(target)
        if figures:
            old_overview = saved_manifest.parent / overview_path.name
            legacy_overview = overview_path.with_suffix(".png")
            if not legacy_overview.is_file():
                legacy_overview = saved_manifest.parent / legacy_overview.name
            if not overview_path.is_file() and old_overview.is_file():
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old_overview, overview_path)
                if old_overview.with_suffix(".json").is_file():
                    shutil.copy2(
                        old_overview.with_suffix(".json"),
                        overview_path.with_suffix(".json"),
                    )
            if not overview_path.is_file() and not legacy_overview.is_file():
                select_rois(
                    source,
                    tuple(open_image_array(resolve_export_image(source)).shape),
                    figure_path=overview_path,
                    saved_rois=[PhysicalRoi.read(path) for path in selections],
                    ao_grid=ao_grid,
                    ao_root=ao_root,
                )
            elif not overview_path.is_file() or ao_grid:
                from PIL import Image

                from opm_processing.roi_figures import write_roi_overview

                destination.mkdir(parents=True, exist_ok=True)
                saved = json.loads(
                    (overview_path if overview_path.is_file() else legacy_overview)
                    .with_suffix(".json")
                    .read_text()
                )
                if not overview_path.is_file() or (
                    ao_grid and not saved.get("ao_grid")
                ):
                    if ao_grid:
                        from opm_processing.dataio.ao_grid import read_ao_grid

                        saved["ao_grid"] = read_ao_grid(
                            source, saved["time_index"], ao_root
                        )
                    input_path = (
                        legacy_overview if legacy_overview.is_file() else overview_path
                    )
                    # These saved overviews can exceed PIL's image-size safeguard.
                    pixel_limit = Image.MAX_IMAGE_PIXELS
                    try:
                        Image.MAX_IMAGE_PIXELS = None
                        image = Image.open(input_path)
                    finally:
                        Image.MAX_IMAGE_PIXELS = pixel_limit
                    with image:
                        write_roi_overview(image, overview_path, saved)
    else:
        shape = tuple(open_image_array(resolve_export_image(source)).shape)
        bounds = select_rois(
            source,
            shape,
            **(
                {"figure_path": overview_path, "ao_grid": ao_grid, "ao_root": ao_root}
                if figures
                else {}
            ),
        )
        if not bounds:
            typer.echo("No ROIs selected; no files exported.")
            return
        rois = [
            roi_from_image_pixel_rectangle(
                source, np.asarray([[y0, x0], [y0, x1], [y1, x1], [y1, x0]])
            )
            for y0, y1, x0, x1 in bounds
        ]
        selections = [
            destination / f"roi_{index:03d}" / "roi.json"
            for index in range(1, len(rois) + 1)
        ]
        for roi, path in zip(rois, selections, strict=True):
            roi.write(path)
        manifest = {
            "source_path": str(acquisition.path),
            "preview_path": str(source),
            "rois": [path.relative_to(destination).as_posix() for path in selections],
        }
    if not manifest_path.is_file() or not reuse_selections:
        destination.mkdir(parents=True, exist_ok=True)
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)

    # Keep every selection in the manifest and retain its number on resume.
    active = []
    for index, selection in enumerate(selections, 1):
        roi = PhysicalRoi.read(selection)
        if not roi.position_indices:
            typer.echo(
                f"Skipping {selection.parent.name} because it does not intersect any acquired tiles."
            )
            continue
        active.append((index, selection, roi))
    if not active:
        return

    if fit_flatfield_without_fixed_gain:
        datastore = open_acquisition_datastore(acquisition)
        typer.echo(
            f"Fitting BaSiC on CUDA device {decon_gpu_id} from the full acquisition "
            f"({datastore.shape[1]} positions) without fixed gain."
        )
        flatfields = call_estimate_illuminations(
            datastore,
            acquisition.camera_offset,
            acquisition.camera_conversion,
            np.asarray(acquisition.stage_positions_zxy, dtype=float),
            detector_gain_x=None,
            signal_mask=None,
            gpu_id=decon_gpu_id,
            per_mirror_position=flatfield_shape(acquisition)[0] > 1,
        )
        flatfield_without_fixed_gain = (
            destination / f"{stem}_flatfield_no_fixed_gain.ome.tif"
        )
        write_flatfield(
            flatfield_without_fixed_gain, flatfields, acquisition.pixel_size_um
        )
        del flatfields

    from opm_processing.dataio.ao_results import read_ao_layers
    from opm_processing.export_roi_ao import export_roi_ao

    ao_layers = read_ao_layers(acquisition, source, ao_root)
    colorbar_path = None
    for _, selection, roi in active:
        report = export_roi_ao(
            acquisition,
            roi,
            selection.parent,
            ao_root=ao_root,
            wavelength_nm=ao_wavelength_nm,
            ao_layers=ao_layers,
            colorbar_path=colorbar_path,
        )
        if report["status"] == "unavailable":
            typer.echo(
                f"AO figures unavailable for {selection.parent.name}: {report['reason']}"
            )
        elif colorbar_path is None:
            colorbar_path = selection.parent / report["corrections"][0]["colorbar"]
    prepared_psfs = (
        load_deconvolution_psfs(
            acquisition,
            decon_psf_paths,
            reconstruction_step_um=acquisition.scan_axis_step_um
            / scan_upsample_from_metadata(acquisition),
        )
        if deconvolve
        else None
    )
    for index, selection, _ in active:
        result = process_roi(
            acquisition.path,
            selection,
            output=selection.parent,
            deconvolve=deconvolve,
            flatfield_correction=flatfield_correction,
            illumination_path=flatfield_without_fixed_gain,
            content_aware=content_aware,
            normalize_depth_intensity=normalize_depth_intensity,
            save_float32=save_float32,
            z_downsample_level=z_downsample_level,
            decon_crop_scan=decon_crop_scan,
            decon_gpu_id=decon_gpu_id,
            decon_verbose=decon_verbose,
            decon_psf_paths=decon_psf_paths,
            acquisition=acquisition,
            prepared_psfs=prepared_psfs,
            registration_channel=registration_channel,
            resume=resume and not overwrite,
            export_ao=False,
        )
        typer.echo(f"Created {result}")
        if tiff:
            target = selection.parent / f"{stem}_roi_{index:03d}.ome.tiff"
            template, provenance = load_export_metadata(result)
            export_image(result, target, template, provenance, workers=workers)
            typer.echo(f"Created {target}")


def main() -> None:
    """Run the interactive ROI processing and export CLI."""
    app()
