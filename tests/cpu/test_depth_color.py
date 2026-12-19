"""Depth color mapping and timepoint scheduling."""

import numpy as np
import pytest
from cmap import Colormap

from opm_processing import export_projections as exporter
from opm_processing.imageprocessing.depth_color import depth_projection


@pytest.mark.unit
def test_raw_maximum_precedes_display_clipping():
    """Select the physical intensity maximum before applying display contrast."""
    volume = np.array([[[100]], [[200]]], dtype=float)
    np.testing.assert_array_equal(
        depth_projection(volume, 0, (0, 50))[0, 0],
        np.rint(Colormap("turbo").lut(256)[255, :3] * 255).astype(np.uint8),
    )
    np.testing.assert_array_equal(depth_projection(np.zeros((2, 2, 2)), 0, (0, 1)), 0)
    np.testing.assert_array_equal(
        depth_projection(np.ones((2, 1, 1)), 0, (0, 1))[0, 0],
        np.rint(Colormap("turbo").lut(256)[128, :3] * 255).astype(np.uint8),
    )


@pytest.mark.unit
def test_timepoint_workers_overlap_and_propagate_failure(tmp_path):
    """Verify concurrent work and propagation of the original worker exception."""
    from threading import Barrier, Lock

    barrier = Barrier(3, timeout=5)
    lock = Lock()
    active = 0
    maximum = 0

    def work(t):
        """Track concurrent rendering while returning a prescribed frame."""
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        barrier.wait()
        with lock:
            active -= 1

    assert sorted(exporter.run_timepoints(work, range(6), 3)) == list(range(6))
    assert maximum == 3

    with pytest.raises(FileNotFoundError):
        list(
            exporter.run_timepoints(
                lambda _: (tmp_path / "missing-frame.tiff").read_bytes(), range(100), 2
            )
        )
