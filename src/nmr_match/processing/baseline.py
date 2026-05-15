"""Baseline correction for NMR spectra using nmrglue's sol_sine filter."""

import numpy as np
from scipy.ndimage import median_filter

from ..utils.config import BaselineConfig


def correct_baseline(spectrum: np.ndarray, config: BaselineConfig) -> np.ndarray:
    """Apply baseline correction to a real-valued frequency-domain spectrum.

    Uses nmrglue's solvent sine-bell filter when method='sol_sine'.
    Supports median filter and constant offset as fallback methods.

    Args:
        spectrum: Real-valued frequency-domain spectrum.
        config: Baseline correction parameters.

    Returns:
        Baseline-corrected spectrum.
    """
    if config.method == "none":
        return spectrum

    if config.method == "sol_sine":
        try:
            from nmrglue.process.proc_bl import sol_sine
            return sol_sine(spectrum, w=config.solvent_filter_width)
        except Exception:
            pass

    if config.method in ("sol_sine", "median"):
        window = config.median_window
        baseline = median_filter(spectrum, size=window)
        return spectrum - baseline

    if config.method == "constant":
        n = max(1, len(spectrum) // 10)
        sorted_data = np.sort(spectrum)
        baseline = np.mean(sorted_data[:n])
        return spectrum - baseline

    return spectrum
