"""Chemical shift referencing for NMR spectra."""

import numpy as np
from scipy.signal import find_peaks

from ..utils.config import ReferencingConfig as ReferenceConfig


def reference_spectrum(
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    config: ReferenceConfig,
    solvent_shifts: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply chemical shift referencing by shifting the ppm scale.

    Args:
        spectrum: Real-valued frequency-domain spectrum.
        ppm_scale: Current ppm axis (may be uncalibrated).
        obs_freq_mhz: Observer frequency in MHz.
        config: Referencing parameters.
        solvent_shifts: Dict of solvent name -> shift data.

    Returns:
        (spectrum, referenced_ppm_scale): The spectrum data is unchanged,
        but the ppm axis is shifted to match the reference.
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

    # Find the reference peak closest to the expected position
    width_ppm = config.tms_search_window_ppm
    ref_mask = (ppm_scale > target_ppm - width_ppm) & (ppm_scale < target_ppm + width_ppm)
    if not np.any(ref_mask):
        return spectrum, ppm_scale

    ref_region = np.copy(spectrum)
    ref_region[~ref_mask] = 0
    ref_region[ref_region < 0] = 0

    peaks, props = find_peaks(ref_region, height=np.max(ref_region) * 0.1)
    if len(peaks) == 0:
        return spectrum, ppm_scale

    best_peak = peaks[np.argmax(props["peak_heights"])]
    found_ppm = ppm_scale[best_peak]
    offset = target_ppm - found_ppm

    return spectrum, ppm_scale + offset
