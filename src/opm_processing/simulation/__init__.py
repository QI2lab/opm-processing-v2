"""Generate computational OPM images and opm-v2 OME-Zarr acquisitions."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from opm_processing.simulation.backend import xp
    from opm_processing.simulation.camera import ScanMode
    from opm_processing.simulation.lab_scene import Target
    from opm_processing.simulation.optics import Profile


def load_config() -> dict:
    """Load a fresh copy of the packaged specimen, optical and detector settings."""
    return json.loads(files(__name__).joinpath("simulation.json").read_text("utf-8"))


def simulate_acquisition(
    path: Path,
    target: Target,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    exposure_ms: float,
    mode: ScanMode,
    config: Mapping | None = None,
) -> Path:
    """Generate a complete single-channel acquisition, one ROI at a time.

    Parameters
    ----------
    path
        Destination for a new opm-v2 OME-Zarr acquisition.
    target
        One of points, sphere, spheres, siemens-star or line-pairs.
    wavelength_nm
        Channel wavelength used for both excitation and emission.
    profile
        Lateral illumination, either uniform, edge-taper or edge-taper-dip.
    scan_step_um
        Distance in micrometers between successive scan planes.
    exposure_ms
        Camera integration time in milliseconds.
    mode
        Mirror or stage acquisition order, specified as "mirror" or "stage".
    config
        Physical settings. Defaults to the packaged configuration.

    Returns
    -------
    pathlib.Path
        Finalized acquisition containing all target positions and scan planes.
    """
    from opm_processing.simulation.backend import to_host
    from opm_processing.simulation.camera import Camera, capture_scan
    from opm_processing.simulation.lab_scene import make_lab_scene
    from opm_processing.simulation.optics import render_scan
    from opm_processing.simulation.saving import save_simulation

    if config is None:
        config = load_config()
    scene = make_lab_scene(target, config)
    camera = Camera.from_config(config)

    def capture_roi(roi: tuple[int, int]) -> xp.ndarray:
        planes = render_scan(
            scene,
            config,
            wavelength_nm=wavelength_nm,
            profile=profile,
            scan_step_um=scan_step_um,
            roi_zx=roi,
        )
        return capture_scan(
            planes, camera, exposure_ms=exposure_ms, mode=mode, roi_zx=roi
        )

    frames = (to_host(frame) for roi in scene.positions for frame in capture_roi(roi))
    return save_simulation(
        path,
        frames,
        scene,
        config,
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
        exposure_ms=exposure_ms,
        mode=mode,
    )
