"""Window functions for FID apodization."""

import numpy as np
from scipy.signal import windows

from ..utils.config import WindowConfig


def apply_window(fid: np.ndarray, config: WindowConfig) -> np.ndarray:
    """Apply window function to FID prior to FFT.

    Args:
        fid: Complex FID array (first dimension is time).
        config: Window function parameters.

    Returns:
        Windowed FID.
    """
    n = len(fid)
    t = np.arange(n) / n

    func = config.function
    if func == "none":
        return fid

    if func == "em":
        # Exponential multiplication: exp(-LB * pi * t)
        lb = config.em_lb_hz
        w = np.exp(-lb * np.pi * np.arange(n))
    elif func == "gm":
        # Gaussian multiplication
        lb = config.em_lb_hz
        gf = config.gm_gf
        a = np.exp(-lb * np.pi * np.arange(n))
        gb = gf / (lb + 1e-10) if lb else 0
        b = np.exp(-gb * (np.arange(n) - n / 2) ** 2 / (n / 2) ** 2)
        w = a * b
    elif func == "sine":
        w = np.sin(np.pi * t)
    elif func == "sine2":
        w = np.sin(np.pi * t) ** 2
    else:
        raise ValueError(f"Unknown window function: {func}")

    if fid.ndim > 1:
        w = w[:, np.newaxis]
    return fid * w.astype(fid.dtype)
