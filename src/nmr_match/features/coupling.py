"""Coupling constant (J) extraction from multiplet fine structure."""

import numpy as np
from scipy.signal import find_peaks

from ..models.peak import Peak


def refine_coupling(
    peak: Peak,
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    j_search_range_hz: float = 15.0,
    j_tolerance_hz: float = 0.3,
) -> Peak:
    """Refine coupling constants by analyzing fine structure around a peak.

    For peaks labeled as multiplets, scan the local region for sub-peaks
    and extract J values from the splitting pattern.

    Args:
        peak: A single peak to refine.
        spectrum: Processed spectrum.
        ppm_scale: PPM axis.
        obs_freq_mhz: Observer frequency.
        j_search_range_hz: Range around the peak to search for components.
        j_tolerance_hz: Tolerance for J value matching.

    Returns:
        Peak with refined coupling_constants.
    """
    if peak.multiplicity.value == "s" or peak.multiplicity.value == "?":
        return peak

    search_range_ppm = j_search_range_hz / obs_freq_mhz
    mask = (ppm_scale > peak.shift_ppm - search_range_ppm) & \
           (ppm_scale < peak.shift_ppm + search_range_ppm)

    if not np.any(mask):
        return peak

    local_spec = np.copy(spectrum)
    local_spec[~mask] = 0
    local_spec[local_spec < 0] = 0

    sub_peaks, sub_props = find_peaks(
        local_spec,
        height=np.max(local_spec) * 0.1,
        distance=1,
    )

    if len(sub_peaks) < 2:
        return peak

    # Sort by intensity, keep top components
    heights = sub_props["peak_heights"]
    top_k = min(len(sub_peaks), 10)
    top_idx = sub_peaks[np.argsort(heights)[-top_k:]]
    shifts_hz = ppm_scale[top_idx] * obs_freq_mhz
    shifts_hz.sort()

    # Extract J values from adjacent differences
    diffs = np.diff(shifts_hz)
    j_vals = []
    for d in diffs:
        if d < 1e-6:
            continue
        matched = False
        for j in j_vals:
            if abs(d - j) < j_tolerance_hz:
                matched = True
                break
        if not matched:
            j_vals.append(round(float(d), 1))

    if j_vals:
        peak.coupling_constants = sorted(j_vals)
    return peak
