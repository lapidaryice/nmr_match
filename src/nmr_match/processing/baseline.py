"""Baseline correction for NMR spectra.

Uses nmrglue's baseline correction routines: constant baseline filter
(cbf), polynomial fitting, median filter, and solvent filters.
"""

import numpy as np
from scipy.ndimage import median_filter

from ..utils.config import BaselineConfig


def correct_baseline(spectrum: np.ndarray, config: BaselineConfig) -> np.ndarray:
    """Apply baseline correction to a real-valued frequency-domain spectrum.

    Supported methods:
      - cbf: Constant baseline filter (nmrglue). Fits and subtracts a
        constant baseline. Fast and robust.
      - poly: Polynomial baseline fit in frequency domain.
      - sol_sine: Solvent suppression sine-bell filter (nmrglue).
      - median: Median filter subtraction (scipy).
      - constant: Subtract the mean of the lowest 10% of points.
      - none: No correction.

    Args:
        spectrum: Real-valued frequency-domain spectrum (fftshifted).
        config: Baseline correction parameters.

    Returns:
        Baseline-corrected spectrum.
    """
    if config.method == "none":
        return spectrum

    # --- nmrglue cbf (constant baseline filter) ---
    if config.method == "cbf":
        try:
            from nmrglue.process.proc_bl import cbf
            return cbf(spectrum)
        except Exception:
            pass

    # --- nmrglue sol_sine ---
    if config.method == "sol_sine":
        try:
            from nmrglue.process.proc_bl import sol_sine
            return sol_sine(spectrum, w=config.solvent_filter_width)
        except Exception:
            pass

    # --- Polynomial fit ---
    if config.method == "poly":
        try:
            from nmrglue.process.proc_bl import poly_fd
            return poly_fd(spectrum)
        except Exception:
            pass

    # --- Median filter ---
    if config.method in ("median", "poly", "sol_sine", "cbf"):
        window = config.median_window
        baseline = median_filter(spectrum, size=window)
        return spectrum - baseline

    # --- Constant offset ---
    if config.method == "constant":
        n = max(1, len(spectrum) // 10)
        sorted_data = np.sort(spectrum)
        baseline = np.mean(sorted_data[:n])
        return spectrum - baseline

    return spectrum
