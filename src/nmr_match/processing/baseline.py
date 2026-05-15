"""Baseline correction for NMR spectra."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import UnivariateSpline

from ..utils.config import BaselineConfig


def correct_baseline(spectrum: np.ndarray, config: BaselineConfig) -> np.ndarray:
    """Apply baseline correction to a real-valued frequency-domain spectrum.

    Supports median filter, polynomial spline, and constant offset methods.
    """
    if config.method == "none":
        return spectrum

    if config.method == "sol_sine":
        # Use median filter as robust alternative to solvent sine filter
        window = max(config.solvent_filter_width * 4, 51)
        baseline = median_filter(spectrum, size=window)
        return spectrum - baseline

    if config.method == "median":
        window = config.median_window
        baseline = median_filter(spectrum, size=window)
        return spectrum - baseline

    if config.method == "constant":
        n = max(1, len(spectrum) // 10)
        sorted_data = np.sort(spectrum)
        baseline = np.mean(sorted_data[:n])
        return spectrum - baseline

    return spectrum
