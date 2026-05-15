"""Chemical shift referencing for NMR spectra.

Calibrates the ppm axis using deuterated solvent residual peaks or TMS.
When the solvent peak is suppressed or not visible, the spectrum is left
unreferenced (all spectra on the same instrument share the same ppm axis,
so relative peak positions remain consistent for library matching).
"""

import logging

import numpy as np
from scipy.signal import find_peaks

from ..utils.config import ReferencingConfig as ReferenceConfig

logger = logging.getLogger(__name__)


def reference_spectrum(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    config: ReferenceConfig,
    solvent_shifts: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate the ppm axis to a known reference peak.

    Strategy (in order):
    1. If method='manual', apply the user-specified shift.
    2. If method='tms', search for TMS near 0 ppm.
    3. If method='solvent', search for the known solvent residual peak.
    4. Fallback: keep the default ppm axis unchanged.

    The solvent peak is identified by searching a window around the
    expected position for a dominant peak (>5% of spectrum max).
    """
    if config.method == "none":
        return spectrum, ppm_scale

    if config.method == "manual":
        return spectrum, ppm_scale + config.manual_shift_ppm

    target_ppm = None

    if config.method == "tms":
        target_ppm = 0.0

    elif config.method == "solvent" and solvent_shifts:
        solv_name = config.solvent
        if solv_name in solvent_shifts:
            target_ppm = solvent_shifts[solv_name].get("h1_shift")

    if target_ppm is None:
        return spectrum, ppm_scale

    offset = _find_reference_offset(spectrum, ppm_scale, target_ppm,
                                    config.tms_search_window_ppm)
    if offset is None:
        logger.debug("Referencing: solvent peak not found, keeping default ppm axis")
        return spectrum, ppm_scale

    logger.debug(f"Referencing: found peak at {target_ppm - offset:.2f} ppm, "
                 f"shifted to {target_ppm:.2f} ppm (offset={offset:.2f})")
    return spectrum, ppm_scale + offset


def _find_reference_offset(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    target_ppm: float,
    search_window_ppm: float = 2.0,
    min_height_ratio: float = 0.03,
) -> float | None:
    """Find the offset needed to calibrate the reference peak.

    Searches for a dominant peak near target_ppm. The tallest peak in
    the window must be at least min_height_ratio of the overall spectrum
    maximum (default 3%) to be accepted.

    Returns the offset (target_ppm - found_ppm) or None if no peak found.
    """
    overall_max = np.max(spectrum)
    if overall_max <= 0:
        return None

    # Define search window
    mask = ((ppm_scale > target_ppm - search_window_ppm) &
            (ppm_scale < target_ppm + search_window_ppm))
    if not np.any(mask):
        return None

    window_data = np.copy(spectrum)
    window_data[~mask] = 0
    window_data[window_data < 0] = 0
    window_max = np.max(window_data)

    if window_max < overall_max * min_height_ratio:
        logger.debug(f"Referencing: no peak > {min_height_ratio*100:.0f}% "
                     f"of max near {target_ppm:.2f} ppm (window max={window_max:.2e})")
        return None

    # Find the tallest peak in the window
    peaks, props = find_peaks(window_data, height=window_max * 0.1, distance=3)
    if len(peaks) == 0:
        return None

    best_peak = peaks[np.argmax(props["peak_heights"])]
    found_ppm = ppm_scale[best_peak]
    offset = target_ppm - found_ppm

    # Sanity check: don't apply unreasonable shifts
    if abs(offset) > search_window_ppm * 3:
        logger.debug(f"Referencing: offset {offset:.1f} ppm too large, ignoring")
        return None

    return float(offset)
