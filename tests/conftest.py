"""Enforce test categories and load fixtures grouped by processing responsibility."""

from pathlib import Path

import pytest

pytest_plugins = ("tests.fixtures.optics", "tests.fixtures.camera")


def pytest_collection_modifyitems(items):
    """Require unit or integration tests and consistent execution hardware.

    Parameters
    ----------
    items : list of pytest.Item
        Collected tests to validate.

    Raises
    ------
    pytest.UsageError
        If a test lacks an allowed classification, uses a forbidden category, or
        requires CUDA from the CPU suite.
    """
    for item in items:
        execution = item.path.relative_to(Path(__file__).parent).parts[0]
        if execution not in ("cpu", "gpu", "simulator", "processing"):
            raise pytest.UsageError(
                f"{item.nodeid}: tests must be in tests/cpu, tests/gpu, "
                "tests/simulator or tests/processing"
            )
        # Shared tests run on whichever array backend is available.
        xp = getattr(item.module, "xp", None)
        if execution == "processing" and item.get_closest_marker("gpu"):
            execution = "gpu"
        elif xp is not None and xp.__name__ == "cupy":
            execution = "gpu"
        elif execution in ("simulator", "processing"):
            execution = "cpu"
        opposite = "gpu" if execution == "cpu" else "cpu"
        if item.get_closest_marker(opposite):
            raise pytest.UsageError(
                f"{item.nodeid}: hardware marker contradicts its directory"
            )
        if item.get_closest_marker(execution) is None:
            item.add_marker(getattr(pytest.mark, execution))
        if execution == "cpu" and "cupy_gpu" in item.fixturenames:
            raise pytest.UsageError(f"{item.nodeid}: CUDA fixtures belong in tests/gpu")
        if any(
            item.get_closest_marker(name)
            for name in ("smoke", "api", "regression", "benchmark")
        ):
            raise pytest.UsageError(
                f"{item.nodeid}: only unit and integration tests are permitted"
            )
        categories = [
            name for name in ("unit", "integration") if item.get_closest_marker(name)
        ]
        if len(categories) != 1:
            raise pytest.UsageError(
                f"{item.nodeid}: select exactly one of unit or integration"
            )
