"""Illumination correction with known simulator fields on planes and stacks."""

import pytest
from tests.fixtures.optics import PROFILES

from opm_processing.imageprocessing.camera import illumination_correct
from opm_processing.simulation.backend import to_host, xp

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("profile", PROFILES)
def test_illumination_correction(profile, illumination_fields):
    """Recover the uniform input across the entire field, including dim regions."""
    field = illumination_fields[profile]
    # A power of two scales the float32 profile exactly.
    uniform = xp.full(field.shape, 1024, dtype=xp.float32)
    illuminated = uniform * field
    corrected = illumination_correct(to_host(illuminated), to_host(field))
    xp.testing.assert_array_equal(xp.asarray(corrected), uniform)


@pytest.mark.parametrize("profile", PROFILES)
def test_shared_illumination_correction(profile, illumination_fields):
    """A shared field must preserve the brightness of each plane in the stack."""
    field = illumination_fields[profile]
    levels = xp.asarray([512, 1024], dtype=xp.float32)
    stack = xp.broadcast_to(levels[:, None, None], (len(levels), *field.shape))
    corrected = illumination_correct(to_host(stack * field), to_host(field))
    xp.testing.assert_array_equal(xp.asarray(corrected), stack)


def test_mirror_illumination_correction(illumination_fields):
    """Each mirror plane must be corrected with its own illumination profile."""
    fields = xp.stack(tuple(illumination_fields.values()))
    stack = xp.full(fields.shape, 1024, dtype=xp.float32)
    corrected = illumination_correct(to_host(stack * fields), to_host(fields))
    xp.testing.assert_array_equal(xp.asarray(corrected), stack)
