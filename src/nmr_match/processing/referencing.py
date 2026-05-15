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

    The spectrum data is unchanged; only the ppm axis is shifted.
    When the solvent peak cannot be confidently identified (e.g. due to
    solvent suppression), no shift is applied.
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

    # Search window around expected solvent position
    width_ppm = config.tms_search_window_ppm
    ref_mask = (ppm_scale > target_ppm - width_ppm) & (ppm_scale < target_ppm + width_ppm)
    if not np.any(ref_mask):
        return spectrum, ppm_scale

    ref_region = np.copy(spectrum)
    ref_region[~ref_mask] = 0
    ref_region[ref_region < 0] = 0

    region_max = np.max(ref_region)
    overall_max = np.max(spectrum)
    if overall_max <= 0 or region_max <= 0:
        return spectrum, ppm_scale

    # Only reference if solvent peak is at least 5% of overall max,
    # avoiding spurious matches to noise when solvent is suppressed
    if region_max < overall_max * 0.05:
        return spectrum, ppm_scale

    peaks, props = find_peaks(ref_region, height=region_max * 0.1)
    if len(peaks) == 0:
        return spectrum, ppm_scale

    best_peak = peaks[np.argmax(props["peak_heights"])]
    found_ppm = ppm_scale[best_peak]
    offset = target_ppm - found_ppm

    # Sanity check: don't shift more than 3 ppm
    if abs(offset) > 3.0:
        return spectrum, ppm_scale

    return spectrum, ppm_scale + offset
