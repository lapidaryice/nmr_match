"""Peak integration for NMR spectra."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import peak_widths

from ..utils.config import IntegrationConfig


def integrate_peaks(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    peak_indices: np.ndarray,
    config: IntegrationConfig,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Integrate peaks in a processed spectrum.

    Args:
        spectrum: Real-valued processed spectrum.
        ppm_scale: PPM axis.
        peak_indices: Indices of detected peaks.
        config: Integration parameters.

    Returns:
        (areas, left_bounds_ppm, right_bounds_ppm, fwhm_hz_list):
        Lists of integrated areas, bounds, and FWHM values.
    """
    if len(peak_indices) == 0:
        return [], [], [], []

    # Get peak widths at relative height (FWHM when rel_height=0.5)
    widths, width_heights, left_ips, right_ips = peak_widths(
        spectrum, peak_indices, rel_height=config.rel_height
    )

    areas = []
    left_bounds = []
    right_bounds = []
    fwhm_list = []

    for i, pk_idx in enumerate(peak_indices):
        left_idx = max(0, int(left_ips[i]))
        right_idx = min(len(spectrum) - 1, int(right_ips[i]) + 1)
        if right_idx <= left_idx:
            right_idx = left_idx + 1

        x = ppm_scale[left_idx:right_idx]
        y = spectrum[left_idx:right_idx]

        # Keep only positive values for integration
        y_pos = np.clip(y, 0, None)
        area = trapezoid(y_pos, x)

        areas.append(area)
        left_bounds.append(ppm_scale[left_idx])
        right_bounds.append(ppm_scale[right_idx])
        fwhm_list.append(widths[i] if widths[i] > 0 else 0.0)

    if config.normalize and areas:
        total = sum(areas)
        if total > 0:
            areas = [a / total for a in areas]

    return areas, left_bounds, right_bounds, fwhm_list
