"""Correctness tests for the CUDA image-processing paths.

Unavailable CUDA hardware skips these tests.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from scipy.stats import entropy

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("cupy_gpu")]


@pytest.mark.parametrize(
    "p_values,q_values",
    [([0, 1, 3, 20], [4, 0, 2, 1]), ([0, 0, 0], [0, 0, 0]), ([2, 2, 2], [9, 9, 9])],
)
@pytest.mark.parametrize("array_backend", ["gpu", "host"])
def test_kld_matches_independent_probability_definition(
    cupy_gpu, p_values, q_values, array_backend
):
    """The production CUDA divergence implements normalized directed relative entropy."""
    cp = cupy_gpu if array_backend == "gpu" else np
    to_numpy = cupy_gpu.asnumpy if array_backend == "gpu" else np.asarray
    rlgc = importlib.import_module("opm_processing.imageprocessing.rlgc")
    p = cp.asarray(p_values, dtype=cp.float32)
    q = cp.asarray(q_values, dtype=cp.float32)
    scratch = cp.empty_like(p)

    expected = entropy(
        np.asarray(p_values, dtype=np.float64) + 1e-4,
        np.asarray(q_values, dtype=np.float64) + 1e-4,
    )
    actual = rlgc._kl_div_into(p, q, scratch)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(to_numpy(p), p_values)
    np.testing.assert_array_equal(to_numpy(q), q_values)


@pytest.mark.parametrize("scale", (0.01, 1, 1000))
@pytest.mark.parametrize("array_backend", ["gpu", "host"])
def test_split_kl_scores_match_direct_probability_definition(
    cupy_gpu, scale, array_backend
):
    """Check prescribed prediction-to-split relative entropy and pseudocount."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    xp = cupy_gpu if array_backend == "gpu" else np
    rng = np.random.default_rng(51)
    prediction = (rng.uniform(0, 30, (3, 5, 7)) * scale).astype(np.float32)
    prediction[0] = 0
    halves = [rng.poisson(3, prediction.shape).astype(np.float32) for _ in range(2)]
    expected = [
        entropy(
            (prediction.astype(np.float64) + 1e-4).ravel(),
            (half.astype(np.float64) + 1e-4).ravel(),
        )
        for half in halves
    ]
    actual = solver.split_kl_scores(
        *(xp.asarray(value) for value in (prediction, *halves)),
        xp.empty_like(xp.asarray(prediction)),
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)
