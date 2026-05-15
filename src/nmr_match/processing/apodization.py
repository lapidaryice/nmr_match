"""Window functions for FID apodization."""

import numpy as np

from ..utils.config import WindowConfig


def apply_window(fid: np.ndarray, config: WindowConfig, sw_hz: float = 1.0) -> np.ndarray:
    """Apply window function to FID prior to FFT.

    Args:
        fid: Complex FID array (first dimension is time).
        config: Window function parameters.
        sw_hz: Spectral width in Hz, used to convert sample index to time.

    Returns:
        Windowed FID.
    """
    n = len(fid)
    t = np.arange(n) / sw_hz  # time in seconds

    func = config.function
    if func == "none":
        return fid

    if func == "em":
        # Exponential multiplication: exp(-LB * pi * t)
        lb = config.em_lb_hz
        w = np.exp(-lb * np.pi * t)
    elif func == "gm":
        # Gaussian multiplication
        lb = config.em_lb_hz
        gf = config.gm_gf
        a = np.exp(-lb * np.pi * t)
        gb = gf / (lb + 1e-10) if lb else 0
        b = np.exp(-gb * (t - t[-1] / 2) ** 2 / (t[-1] / 2) ** 2)
        w = a * b
    elif func == "sine":
        w = np.sin(np.pi * np.arange(n) / n)
    elif func == "sine2":
        w = np.sin(np.pi * np.arange(n) / n) ** 2
    else:
        raise ValueError(f"Unknown window function: {func}")

    if fid.ndim > 1:
        w = w[:, np.newaxis]
    return fid * w.astype(fid.dtype)
