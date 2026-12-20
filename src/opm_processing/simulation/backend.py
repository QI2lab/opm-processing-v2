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
    from cupyx.scipy.special import ndtr
else:
    from scipy import ndimage, signal, sparse
    from scipy.interpolate import PPoly
    from scipy.special import ndtr

__all__ = ["PPoly", "gpu", "ndimage", "ndtr", "signal", "sparse", "to_host", "xp"]


def to_host(array: xp.ndarray) -> np.ndarray:
    """Hand camera data to host-only processing or acquisition I/O."""
    return cp.asnumpy(array) if gpu else array
