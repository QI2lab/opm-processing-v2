"""Use the visible CUDA device for simulation, or NumPy and SciPy on CPU."""

from pyotf.backend import gpu, to_host, xp

if gpu:
    from cupyx.scipy import ndimage, signal, sparse, special
    from cupyx.scipy.fft import irfftn, next_fast_len
    from cupyx.scipy.interpolate import PPoly
else:
    from scipy import ndimage, signal, sparse, special
    from scipy.fft import irfftn, next_fast_len
    from scipy.interpolate import PPoly

ndtr = special.ndtr

__all__ = [
    "PPoly",
    "gpu",
    "irfftn",
    "ndimage",
    "ndtr",
    "next_fast_len",
    "release_buffers",
    "signal",
    "sparse",
    "special",
    "to_host",
    "xp",
]


def release_buffers() -> None:
    """Release unused device and pinned transfer buffers between operations."""
    if gpu:
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()
