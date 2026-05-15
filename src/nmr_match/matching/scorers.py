"""Scoring functions for individual matching dimensions."""

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ..models.peak import Peak


def score_shift_match(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    tolerance_ppm: float,
) -> float:
    """Score chemical shift matching.

    Returns a value in [0, 1]: 1 = perfect match, 0 = no match.
    """
    if len(q_idx) == 0 or len(query_peaks) == 0:
        return 0.0

    scores = []
    for qi, ci in zip(q_idx, c_idx):
        delta = abs(query_peaks[qi].shift_ppm - candidate_peaks[ci].shift_ppm)
        # Exponential decay within tolerance
        s = max(0.0, 1.0 - delta / tolerance_ppm)
        scores.append(s)

    # Average score, penalized by unmatched ratio
    avg_score = np.mean(scores) if scores else 0.0
    coverage = len(scores) / len(query_peaks)
    return float(avg_score * coverage)


def score_intensity_correlation(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    method: str = "pearson",
) -> float:
    """Score intensity (integral) correlation between matched peaks.

    Returns a value in [0, 1].
    """
    if len(q_idx) < 2:
        return 0.5 if len(q_idx) > 0 else 0.0

    q_areas = np.array([query_peaks[i].area for i in q_idx])
    c_areas = np.array([candidate_peaks[i].area for i in c_idx])

    # If areas are all zero (e.g. from vendor peak lists without integration),
    # fall back to using peak heights
    if np.sum(q_areas) <= 0:
        q_areas = np.array([query_peaks[i].height for i in q_idx])
    if np.sum(c_areas) <= 0:
        c_areas = np.array([candidate_peaks[i].height for i in c_idx])

    # Normalize
    if np.sum(q_areas) > 0:
        q_areas = q_areas / np.sum(q_areas)
    if np.sum(c_areas) > 0:
        c_areas = c_areas / np.sum(c_areas)

    try:
        if method == "pearson":
            r, _ = pearsonr(q_areas, c_areas)
        elif method == "spearman":
            r, _ = spearmanr(q_areas, c_areas)
        else:
            # Cosine similarity
            r = np.dot(q_areas, c_areas) / (
                np.linalg.norm(q_areas) * np.linalg.norm(c_areas) + 1e-10
            )
        # Normalize from [-1, 1] to [0, 1]
        return float(max(0.0, (r + 1.0) / 2.0))
    except Exception:
        return 0.0


def score_multiplicity_match(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    exact_bonus: float = 0.10,
) -> float:
    """Score multiplicity pattern match.

    Returns a value in [0, 1].
    """
    if len(q_idx) == 0:
        return 0.0

    match_score = 0.0
    for qi, ci in zip(q_idx, c_idx):
        qm = query_peaks[qi].multiplicity
        cm = candidate_peaks[ci].multiplicity
        if qm == cm:
            # Same multiplicity (including both UNKNOWN)
            match_score += 1.0
        elif qm.value == "?" or cm.value == "?":
            # One side unknown — can't penalize, partial credit
            match_score += 0.5
        elif qm.value in ("s", "d", "t", "q") and cm.value in ("s", "d", "t", "q"):
            match_score += 0.3
        elif qm.value in ("dd", "dt", "td", "ddd") and cm.value in ("dd", "dt", "td", "ddd"):
            match_score += 0.3

    base = match_score / len(q_idx) if len(q_idx) > 0 else 0.0
    return float(min(1.0, base))


def score_coupling_match(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    tolerance_hz: float,
) -> float:
    """Score coupling constant (J) matching.

    Returns a value in [0, 1].
    """
    if len(q_idx) == 0:
        return 0.0

    j_scores = []
    for qi, ci in zip(q_idx, c_idx):
        qj = query_peaks[qi].coupling_constants
        cj = candidate_peaks[ci].coupling_constants
        if not qj and not cj:
            j_scores.append(1.0)  # Both have no J — consistent
        elif not qj or not cj:
            j_scores.append(0.0)  # One has J, the other doesn't
        else:
            # Match J values via Hungarian as well
            j_diffs = []
            for jq in qj:
                best = min(abs(jq - jc) for jc in cj)
                if best <= tolerance_hz:
                    j_diffs.append(1.0 - best / tolerance_hz)
                else:
                    j_diffs.append(0.0)
            j_scores.append(np.mean(j_diffs) if j_diffs else 0.0)

    return float(np.mean(j_scores)) if j_scores else 0.0
