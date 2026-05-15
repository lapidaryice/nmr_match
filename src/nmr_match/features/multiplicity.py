"""Multiplicity analysis and J-coupling constant extraction."""

import numpy as np

from ..models.peak import Peak, Multiplicity
from ..utils.config import MultiplicityConfig as MultiplicitySettings
from ..processing.transform import ppm_to_hz


def _find_j_from_multiplet(peak_positions_hz: list[float], tolerance_hz: float) -> list[float]:
    """Extract coupling constants from a multiplet by adjacent peak spacing."""
    if len(peak_positions_hz) < 2:
        return []
    positions = sorted(peak_positions_hz)
    diffs = np.diff(positions)
    j_values = []
    for d in diffs:
        # Check if this difference matches any existing J value
        matched = False
        for j in j_values:
            if abs(d - j) < tolerance_hz:
                matched = True
                break
        if not matched:
            j_values.append(round(d, 1))
    return sorted(j_values)


def _classify_multiplet(n_peaks: int, j_values: list[float],
                        tolerance_hz: float) -> Multiplicity:
    """Classify multiplet pattern based on peak count and J values."""
    n = n_peaks

    if n == 1:
        return Multiplicity.SINGLET
    if n == 2:
        return Multiplicity.DOUBLET
    if n == 3:
        return Multiplicity.TRIPLET if len(j_values) <= 1 else Multiplicity.DOUBLET_OF_DOUBLETS
    if n == 4:
        if len(j_values) == 1:
            return Multiplicity.QUARTET
        elif len(j_values) == 2:
            return Multiplicity.DOUBLET_OF_DOUBLETS
        return Multiplicity.QUARTET
    if n == 5:
        return Multiplicity.QUINTET if len(j_values) <= 1 else Multiplicity.DOUBLET_OF_TRIPLETS
    if n == 6:
        return Multiplicity.SEXTET if len(j_values) <= 1 else Multiplicity.DOUBLET_OF_TRIPLETS
    if n == 7:
        return Multiplicity.SEPTET
    if n == 8:
        return Multiplicity.DOUBLET_OF_DOUBLET_OF_DOUBLETS

    return Multiplicity.UNKNOWN


def analyze_multiplicity(
    peaks: list[Peak],
    spectrum: np.ndarray,
    ppm_scale: np.ndarray,
    obs_freq_mhz: float,
    settings: MultiplicitySettings,
) -> list[Peak]:
    """Group peaks into multiplets and classify patterns.

    This is a heuristic approach: peaks within cluster_distance_hz are
    grouped as potential multiplets, then J values are extracted from
    peak spacing and matched against known patterns.

    Args:
        peaks: List of peaks (with shift_ppm, height set).
        spectrum: Processed spectrum.
        ppm_scale: PPM axis.
        obs_freq_mhz: Observer frequency in MHz.
        settings: Multiplicity analysis parameters.

    Returns:
        Updated peaks with multiplicity and coupling_constants populated.
    """
    if not peaks:
        return peaks

    n = len(peaks)
    cluster_dist_ppm = settings.cluster_distance_hz / obs_freq_mhz

    # Sort by chemical shift
    sorted_idx = sorted(range(n), key=lambda i: peaks[i].shift_ppm)
    sorted_peaks = [peaks[i] for i in sorted_idx]

    # Clustering: group nearby peaks
    clusters = []
    current_cluster = [sorted_idx[0]]

    for i in range(1, n):
        gap = abs(sorted_peaks[i].shift_ppm - sorted_peaks[i - 1].shift_ppm)
        if gap < cluster_dist_ppm:
            current_cluster.append(sorted_idx[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [sorted_idx[i]]
    clusters.append(current_cluster)

    # Classify each cluster
    for cluster_indices in clusters:
        if len(cluster_indices) <= 1:
            peaks[cluster_indices[0]].multiplicity = Multiplicity.SINGLET
            continue

        cluster_peaks = [peaks[i] for i in cluster_indices]
        # Find the strongest peak as reference
        max_h = max(p.height for p in cluster_peaks)
        if max_h <= 0:
            continue

        # Filter out tiny noise peaks within the cluster
        valid_indices = [
            i for i, p in zip(cluster_indices, cluster_peaks)
            if p.height / max_h >= settings.min_peak_ratio
        ]

        if len(valid_indices) <= 1:
            peaks[cluster_indices[0]].multiplicity = Multiplicity.SINGLET
            continue

        valid_peaks = [peaks[i] for i in valid_indices]
        positions_hz = [
            ppm_to_hz(p.shift_ppm, obs_freq_mhz) for p in valid_peaks
        ]
        j_values = _find_j_from_multiplet(positions_hz, settings.j_tolerance_hz)
        mult = _classify_multiplet(len(valid_peaks), j_values, settings.j_tolerance_hz)

        for idx in valid_indices:
            peaks[idx].multiplicity = mult
            peaks[idx].coupling_constants = j_values

    return peaks
