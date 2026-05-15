"""Peak picking for NMR spectra."""

import numpy as np
from scipy.signal import find_peaks

from ..utils.config import PeakPickingConfig
from ..processing.transform import ppm_to_hz


def pick_peaks(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    config: PeakPickingConfig,
) -> tuple[np.ndarray, dict]:
    """Find peaks in a processed NMR spectrum.

    Args:
        spectrum: Real-valued processed spectrum.
        ppm_scale: PPM axis corresponding to spectrum.
        obs_freq_mhz: Observer frequency for Hz/ppm conversion.
        config: Peak picking parameters.

    Returns:
        (peak_indices, properties): indices of peaks and their properties
        (from scipy.signal.find_peaks).
    """
    max_val = np.max(spectrum)
    if max_val <= 0:
        return np.array([], dtype=int), {}

    height = max_val * config.height_fraction
    prominence = max_val * config.prominence_fraction
    distance = max(1, int(config.distance_ppm * obs_freq_mhz))

    peaks, props = find_peaks(
        spectrum,
        height=height,
        prominence=prominence,
        distance=distance,
        width=config.min_width_hz / obs_freq_mhz * len(spectrum),
    )

    return peaks, props
