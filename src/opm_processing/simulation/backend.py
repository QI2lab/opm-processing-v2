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
    from cupyx.scipy import ndimage, signal, sparse, special
    from cupyx.scipy.interpolate import PPoly
else:
    from scipy import ndimage, signal, sparse, special
    from scipy.interpolate import PPoly

ndtr = special.ndtr

__all__ = [
    "PPoly",
    "gpu",
    "ndimage",
    "ndtr",
    "signal",
    "sparse",
    "special",
    "to_host",
    "xp",
]


def to_host(array: xp.ndarray) -> np.ndarray:
    """Hand camera data to host-only processing or acquisition I/O."""
    return cp.asnumpy(array) if gpu else array
