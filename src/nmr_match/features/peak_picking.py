"""Peak picking for NMR spectra."""

import numpy as np
from scipy.signal import find_peaks

from ..utils.config import PeakPickingConfig


def pick_peaks(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    config: PeakPickingConfig,
) -> tuple[np.ndarray, dict]:
    """Find peaks in a processed NMR spectrum.

    Args:
        spectrum: Real-valued processed spectrum.
        ppm_scale: PPM axis corresponding to spectrum (high to low).
        obs_freq_mhz: Observer frequency in MHz.
        config: Peak picking parameters.

    Returns:
        (peak_indices, properties): indices of peaks and their properties.
    """
    max_val = np.max(spectrum)
    if max_val <= 0:
        return np.array([], dtype=int), {}

    n_points = len(spectrum)
    sw_ppm = ppm_scale[0] - ppm_scale[-1]
    if sw_ppm <= 0:
        return np.array([], dtype=int), {}

    # Scale factors: convert ppm/Hz config to sample-space units
    ppm_per_point = sw_ppm / n_points
    hz_per_point = sw_ppm * obs_freq_mhz / n_points

    height = max_val * config.height_fraction
    prominence = max_val * config.prominence_fraction
    distance = max(1, int(config.distance_ppm / ppm_per_point))
    width = max(1, config.min_width_hz / hz_per_point)

    peaks, props = find_peaks(
        spectrum,
        height=height,
        prominence=prominence,
        distance=distance,
        width=width,
    )

    return peaks, props
