"""RGB calibration checks for NVENC projection movies."""

import imageio_ffmpeg
import numpy as np
import pytest
import tifffile

from opm_processing.encode_projections import encode_sequence


@pytest.mark.unit
def test_nvenc_rgb_calibration_round_trip(tmp_path):
    """Encode on-disk color calibration objects and verify decoded output colors."""
    rgb = np.zeros((256, 384, 3), dtype=np.uint8)
    colors = [[200, 30, 40], [20, 180, 40], [40, 30, 210]]
    paths = []
    for index, color in enumerate(colors):
        rgb[:, index * 128 : (index + 1) * 128] = color
    for t in range(3):
        path = tmp_path / f"colors_t{t:04d}.tiff"
        tifffile.imwrite(
            path, rgb, photometric="rgb", metadata={"volume_interval_ms": 85}
        )
        paths.append(path)
    output = encode_sequence(paths, tmp_path / "colors.mp4")
    decoded = imageio_ffmpeg.read_frames(str(output), pix_fmt="rgb24")
    next(decoded)
    frames = list(decoded)
    assert len(frames) == 3
    for raw in frames:
        frame = np.frombuffer(raw, np.uint8).reshape(256, 384, 3)
        for index, color in enumerate(colors):
            np.testing.assert_allclose(frame[128, index * 128 + 64], color, atol=4)
