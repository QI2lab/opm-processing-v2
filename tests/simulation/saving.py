"""Stream digitized camera frames to the opm-v2 OME-Zarr writer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_v2.handlers.opm_data_handler import OpmDataHandler
from useq import MDASequence

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    import numpy as np
    from useq import MDAEvent


def save_acquisition(
    path: Path,
    frames: Iterable[np.ndarray],
    *,
    events: Sequence[MDAEvent],
    index_sizes: dict[str, int],
    acquisition_order: Sequence[str],
    pixel_size_um: float,
    acquisition_metadata: dict,
    live_manifest: dict | None = None,
) -> Path:
    """Write one camera frame per planned event, in acquisition order.

    The caller supplies the scan plan and an iterable of digitized YX frames.
    Each frame goes directly to opm-v2 before the next frame is requested.
    """
    writer = OpmDataHandler(
        path=path,
        index_sizes=index_sizes,
        acquisition_order=acquisition_order,
        events=events,
        acquisition_metadata=acquisition_metadata,
        live_manifest=live_manifest,
    )
    sequence = MDASequence()
    try:
        writer.sequenceStarted(
            sequence, {"image_infos": [{"pixel_size_um": pixel_size_um}]}
        )
        for event, frame in zip(events, frames, strict=True):
            meta = {} if event.exposure is None else {"exposure_ms": event.exposure}
            writer.frameReady(frame, event, meta)
        writer.sequenceFinished(sequence)
    finally:
        writer.close()
    if not writer.is_finalized:
        raise RuntimeError(f"opm-v2 did not finalize {path}")
    return path
