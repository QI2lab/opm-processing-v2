"""Manifest, lifecycle and illumination fixtures for streaming acquisitions."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from tifffile import imwrite

from opm_processing.dataio.live import (
    LIVE_MANIFEST_SCHEMA,
    LiveManifest,
)
from opm_processing.dataio.position_collection import create_position_collection

if TYPE_CHECKING:
    from pathlib import Path


def manifest_document(data_path: Path, *, timepoints: int = 2) -> dict:
    """Describe a calibrated two-channel stage acquisition before any frames arrive."""
    return {
        "schema": LIVE_MANIFEST_SCHEMA,
        "schema_version": "1.0",
        "acquisition_id": "synthetic-acquisition",
        "data_path": data_path.name,
        "mode": "stage",
        "index_sizes": {"t": timepoints, "p": 1, "c": 2, "z": 3},
        "acquisition_order": ["t", "p", "z", "c"],
        "channels": [
            {
                "name": "488nm",
                "wavelength_nm": 488.0,
                "exposure_ms": 10.0,
                "laser_power": 12.0,
            },
            {
                "name": "561nm",
                "wavelength_nm": 561.0,
                "exposure_ms": 15.0,
                "laser_power": 18.0,
            },
        ],
        "stage_positions_zxy": [[30.0, 100.0, 200.0]],
        "scan_axis": "x",
        "scan_axis_step_um": 0.4,
        "pixel_size_um": 0.115,
        "angle_deg": 30.0,
        "camera_offset": 100.0,
        "camera_e_to_adu": 0.24,
        "excess_scan_positions": 0,
        "excess_scan_start_positions": 0,
        "excess_scan_end_positions": 0,
        "orientations": {
            "camera_XYstage_orientation": "positive",
            "camera_Zstage_orientation": "negative",
            "camera_mirror_orientation": "positive",
        },
    }


def write_manifest(
    data_path: Path, *, timepoints: int = 2, document: dict | None = None
) -> LiveManifest:
    """Persist a live acquisition plan and reopen it through the real reader."""
    manifest_path = data_path.with_name(
        data_path.name.removesuffix(".ome.zarr") + ".manifest.json"
    )
    manifest_path.write_text(
        json.dumps(
            document
            if document is not None
            else manifest_document(data_path, timepoints=timepoints)
        ),
        encoding="utf-8",
    )
    return LiveManifest.read(manifest_path)


@pytest.fixture
def opm_v2_live_acquisition_factory(tmp_path, opm_v2_acquisition_factory):
    """Write complete live camera acquisitions and lifecycle files with opm-v2.

    Returns
    -------
    callable
        Persist simulated observations and the illumination supplied to processing.
    """
    from dataclasses import asdict

    from opm_processing.dataio.acquisition import ChannelMetadata

    def create(
        raw_data,
        *,
        name="sample",
        illumination=None,
        camera_conversion=0.24,
        camera_read_noise_e=None,
        **overrides,
    ):
        """Deliver actual frames through the upstream publisher and TensorStore writer."""
        path = tmp_path / f"{name}.ome.zarr"
        document = manifest_document(path, timepoints=raw_data.shape[0])
        document["data_path"] = str(path)
        document["index_sizes"] = dict(zip("tpcz", raw_data.shape[:4], strict=True))
        settings = {
            "mode": "stage",
            "channels": tuple(
                ChannelMetadata(index, f"637nm-{index}", 637.0, 10.0, 12.0)
                for index in range(raw_data.shape[2])
            ),
            "stage_positions_zxy": tuple(
                (30.0, 100.0, 200.0 + 2 * index) for index in range(raw_data.shape[1])
            ),
            "camera_conversion": camera_conversion,
            "orientations": tuple(document["orientations"].items()),
            **overrides,
        }
        document.update(
            {key: value for key, value in settings.items() if key in document}
        )
        document["camera_e_to_adu"] = settings["camera_conversion"]
        document["channels"] = [asdict(channel) for channel in settings["channels"]]
        document["stage_positions_zxy"] = [
            list(position) for position in settings["stage_positions_zxy"]
        ]
        document["orientations"] = dict(settings["orientations"])
        dataset = opm_v2_acquisition_factory(
            raw_data,
            name=name,
            live_manifest=document,
            camera_read_noise_e=camera_read_noise_e,
            **settings,
        )
        field_path = tmp_path / f"{name}_illumination.ome.tif"
        field = (
            np.ones((raw_data.shape[2], *raw_data.shape[-2:]), np.float32)
            if illumination is None
            else illumination
        )
        imwrite(field_path, field, metadata={"axes": "CYX"})
        dataset.illumination_path = field_path
        return dataset

    return create


@pytest.fixture
def live_acquisition_factory(tmp_path):
    """Return a writer for complete or partially acquired live camera objects."""

    def create(
        *,
        name="sample",
        shape=(2, 1, 2, 3, 4, 5),
        stage_positions=None,
        chunks=None,
        completed=True,
    ):
        """Persist a stage scan, lifecycle plan and measured illumination field."""
        data_path = tmp_path / f"{name}.ome.zarr"
        document = manifest_document(data_path, timepoints=shape[0])
        document["index_sizes"] = dict(zip("tpcz", shape[:4], strict=True))
        document["channels"] = document["channels"][: shape[2]]
        document["stage_positions_zxy"] = (
            list(stage_positions)
            if stage_positions is not None
            else [(30.0, 100.0, 200.0 + 2 * position) for position in range(shape[1])]
        )
        collection = create_position_collection(
            data_path,
            shape,
            (0.4, 0.115, 0.115),
            channels=tuple(channel["name"] for channel in document["channels"]),
            stage_positions=document["stage_positions_zxy"],
            attributes={
                "opm_v2": {
                    "index_sizes": document["index_sizes"],
                    "acquisition_order": document["acquisition_order"],
                    "configuration": {"acq_config": {"opm_mode": "stage"}},
                }
            },
            chunks=chunks if chunks is not None else (1, 1, 1, *shape[-2:]),
        )
        manifest = write_manifest(data_path, document=document)
        log_path = tmp_path / f"{name}.log.jsonl"
        if completed:
            log_path.write_text(
                json.dumps(
                    {"event": "completed", "acquisition_id": manifest.acquisition_id}
                )
                + "\n",
                encoding="utf-8",
            )
        illumination_path = tmp_path / f"{name}_illumination.ome.tif"
        field = np.ones((shape[2], *shape[-2:]), np.float32)
        imwrite(illumination_path, field, metadata={"axes": "CYX"})
        return SimpleNamespace(
            path=data_path,
            collection=collection,
            manifest=manifest,
            log=log_path,
            illumination_path=illumination_path,
        )

    return create
