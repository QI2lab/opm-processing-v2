"""Coverage for on-the-fly OPM tile discovery and illumination loading."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from opm_processing.dataio.acquisition import (
    inspect_acquisition,
)
from opm_processing.dataio.live import (
    ZarrTileReadiness,
    iter_live_tiles,
    read_lifecycle_event,
)
from opm_processing.process import (
    app,
    is_empty_tile,
    open_live_acquisition,
)
from tests.fixtures.live import manifest_document, write_manifest


@pytest.mark.unit
@pytest.mark.parametrize("event", ["canceled", "errored"])
def test_live_wait_stops_before_processing_on_acquisition_failure(
    tmp_path, live_acquisition_factory, event
):
    """Abort live waiting before processing a canceled or failed acquisition."""
    dataset = live_acquisition_factory(completed=False)
    dataset.illumination_path.unlink()
    dataset.log.write_text(
        json.dumps({"event": event, "acquisition_id": dataset.manifest.acquisition_id})
        + "\n",
        encoding="utf-8",
    )
    destination = tmp_path / "processed"
    result = CliRunner().invoke(
        app,
        [
            str(tmp_path),
            "--live-wait",
            "--flatfield-correction",
            "--output",
            str(destination),
        ],
    )
    assert isinstance(result.exception, RuntimeError)
    assert event in str(result.exception)
    assert not destination.exists()


@pytest.mark.unit
def test_live_wait_accepts_single_position_root_image(
    tmp_path, current_single_position_mirror_timelapse
):
    """Discover completed live data stored directly as a root NGFF image."""
    path = current_single_position_mirror_timelapse
    original = inspect_acquisition(path)
    document = manifest_document(path, timepoints=3)
    document["index_sizes"] = {"t": 3, "p": 1, "c": 1, "z": 4}
    document["channels"] = document["channels"][:1]
    document["mode"] = "mirror"
    manifest = write_manifest(path, document=document)
    acquisition, actual_manifest, _log = open_live_acquisition(tmp_path)
    assert acquisition.path == path
    assert acquisition.shape == original.shape
    assert actual_manifest == manifest
    assert ZarrTileReadiness(acquisition).ready_tiles() == {(0, 0), (1, 0), (2, 0)}


@pytest.mark.unit
def test_manifest_overlays_metadata_available_before_frame_metadata(
    tmp_path, live_acquisition_factory
) -> None:
    """Use the immutable plan when per-frame metadata has not been flushed."""
    dataset = live_acquisition_factory(completed=False)
    _collection, manifest = dataset.collection, dataset.manifest
    data_path = dataset.path
    acquisition = manifest.apply(inspect_acquisition(data_path))

    assert acquisition.mode == "stage"
    assert acquisition.camera_offset == pytest.approx(100.0)
    assert acquisition.camera_conversion == pytest.approx(0.24)
    assert acquisition.stage_positions_zxy == ((30.0, 100.0, 200.0),)
    assert acquisition.channel_names == ("488nm", "561nm")


@pytest.mark.unit
def test_chunk_presence_marks_only_a_fully_written_tile_ready(
    tmp_path, live_acquisition_factory
) -> None:
    """Require every C/Z/Y/X chunk before publishing one T/P tile."""
    dataset = live_acquisition_factory(
        name="chunks",
        stage_positions=((0.0, 0.0, 0.0),),
        chunks=(1, 1, 1, 2, 3),
        completed=False,
    )
    collection, manifest = dataset.collection, dataset.manifest
    data_path = dataset.path
    acquisition = manifest.apply(inspect_acquisition(data_path))
    readiness = ZarrTileReadiness(acquisition)

    assert readiness.ready_tiles() == set()
    collection.arrays[0][0, :, :2].write(
        np.ones((2, 2, 4, 5), dtype=np.uint16)
    ).result()
    assert readiness.ready_tiles() == set()

    collection.arrays[0][0, :, 2].write(np.ones((2, 4, 5), dtype=np.uint16)).result()
    assert readiness.ready_tiles() == {(0, 0)}


@pytest.mark.unit
@pytest.mark.parametrize("resume", [False, True], ids=["poll", "resume"])
def test_live_iterator_waits_for_unprocessed_tiles_then_stops(
    live_acquisition_factory, resume
):
    """Observe real chunk arrivals, skip durable tiles and stop on completion."""
    dataset = live_acquisition_factory(
        shape=(1, 2 if resume else 1, 2, 3, 4, 5),
        completed=True,
    )
    readiness = ZarrTileReadiness(
        dataset.manifest.apply(inspect_acquisition(dataset.path))
    )
    sleeps = []

    def acquire(seconds=None):
        """Publish native TensorStore chunks when the iterator polls acquisition."""
        if seconds is not None:
            sleeps.append(seconds)
        for array in dataset.collection.arrays:
            array.write(np.ones(array.shape, np.uint16)).result()

    if resume:
        acquire()
        with pytest.raises(ValueError, match="outside the manifest plan"):
            next(
                iter_live_tiles(
                    readiness,
                    dataset.manifest,
                    dataset.log,
                    completed_tiles={(1, 0)},
                )
            )
    tiles = list(
        iter_live_tiles(
            readiness,
            dataset.manifest,
            dataset.log,
            completed_tiles={(0, 0)} if resume else set(),
            poll_interval=30.0,
            sleeper=acquire,
        )
    )
    assert tiles == [(0, 1)] if resume else tiles == [(0, 0)]
    assert sleeps == ([] if resume else [30.0])


@pytest.mark.unit
@pytest.mark.parametrize("event", ["canceled", "errored"])
def test_live_iterator_reports_failure_after_a_delivered_tile(
    live_acquisition_factory, event
):
    """Retain delivered tiles while reporting a terminal controller failure."""
    dataset = live_acquisition_factory(shape=(1, 2, 1, 1, 2, 2), completed=False)
    dataset.collection.arrays[0].write(np.ones((1, 1, 1, 2, 2), np.uint16)).result()
    iterator = iter_live_tiles(
        ZarrTileReadiness(dataset.manifest.apply(inspect_acquisition(dataset.path))),
        dataset.manifest,
        dataset.log,
    )
    assert next(iterator) == (0, 0)
    dataset.log.write_text(
        json.dumps({"event": event, "acquisition_id": dataset.manifest.acquisition_id})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=f"{event} after 1 of 2 complete tiles"):
        next(iterator)


@pytest.mark.unit
def test_lifecycle_reader_ignores_an_incomplete_last_record(tmp_path) -> None:
    """Do not parse a JSONL record while the controller is appending it."""
    log_path = tmp_path / "sample.log.jsonl"
    log_path.write_text(
        '{"event":"started","acquisition_id":"id"}\n{"event":"compl',
        encoding="utf-8",
    )
    assert read_lifecycle_event(log_path, "id") == "started"
    with pytest.raises(ValueError, match="does not match"):
        read_lifecycle_event(log_path, "another-acquisition")


@pytest.mark.unit
def test_empty_tile_detection_uses_global_occupancy() -> None:
    """Use global occupancy to ignore sparse noise and hot pixels."""
    stack = np.zeros((5, 4, 4), dtype=np.float32)
    stack[:, 0, 0] = 10.0
    assert is_empty_tile(
        stack,
        threshold=2.0,
        min_signal_fraction=0.1,
    )
    stack[-1, 0, :4] = 2.0
    assert not is_empty_tile(
        stack,
        threshold=2.0,
        min_signal_fraction=0.1,
    )
    assert not is_empty_tile(
        stack,
        threshold=None,
        min_signal_fraction=0.1,
    )

    sparse_artifacts = np.zeros((100, 20, 20), dtype=np.float32)
    sparse_artifacts[:10, :10, :10] = 10.0
    assert is_empty_tile(
        sparse_artifacts,
        threshold=2.0,
        min_signal_fraction=0.05,
    )
    sparse_artifacts[:20, :10, :10] = 10.0
    assert not is_empty_tile(
        sparse_artifacts,
        threshold=2.0,
        min_signal_fraction=0.05,
    )
