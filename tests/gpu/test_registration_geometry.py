"""Fractional translation of aligned registration views."""

import numpy as np
import pytest

from opm_processing.imageprocessing.tilefusion import _aligned_registration_views

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("cupy_gpu")]


@pytest.mark.parametrize("offsets", ((0.5, -1.3), (0.5, -1.3, 2.4), (1, -2, 3)))
def test_aligned_registration_views_preserve_fractional_translation(cupy_gpu, offsets):
    """Recover an analytic intensity ramp without rounding shifts or scoring padding."""
    shape = (11, 13, 17)[-len(offsets) :]
    coordinates = np.indices(shape, dtype=np.float32)
    slopes = np.arange(1, len(offsets) + 1, dtype=np.float32)
    fixed = 100 + np.einsum("i,i...->...", slopes, coordinates)
    moving = fixed + np.dot(slopes, offsets)
    reference, aligned = _aligned_registration_views(
        cupy_gpu.asarray(fixed), cupy_gpu.asarray(moving), offsets
    )
    # For a linear field, interpolation recovers the exact continuous object.
    assert reference.shape == tuple(
        length - int(np.ceil(abs(offset)))
        for length, offset in zip(shape, offsets, strict=False)
    )
    np.testing.assert_allclose(
        cupy_gpu.asnumpy(reference), cupy_gpu.asnumpy(aligned), atol=2e-5, rtol=0
    )
