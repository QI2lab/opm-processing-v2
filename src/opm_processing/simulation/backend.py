"""Use the visible CUDA device for simulation, or NumPy and SciPy on CPU."""

import os

import numpy as np

cp = None
if os.getenv("CUDA_VISIBLE_DEVICES") != "-1":
    try:
        import cupy as cp
    except ModuleNotFoundError as error:
        if error.name != "cupy":
            raise

gpu = cp is not None and cp.is_available()
xp = cp if gpu else np

if gpu:
    from cupyx.scipy import ndimage, signal, sparse
    from cupyx.scipy.interpolate import PPoly
else:
    from scipy import ndimage, signal, sparse
    from scipy.interpolate import PPoly

__all__ = ["PPoly", "gpu", "ndimage", "signal", "sparse", "to_host", "xp"]


def to_host(array: xp.ndarray) -> np.ndarray:
    """Hand camera data to the host-only acquisition writer."""
    return cp.asnumpy(array) if gpu else array
