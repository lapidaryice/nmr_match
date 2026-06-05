"""Scoring functions for individual matching dimensions.

All scorers return values in [0, 1]. The philosophy is:
- Score based on how well the standard (candidate) peaks appear in the sample (query)
- Extra peaks in the query (impurities) do NOT penalize the score
- Normalization is by candidate peak count (the standard we're trying to match)
"""

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ..models.peak import Peak


def score_solvent_match(query_solvent: str, candidate_solvent: str,
                        same_bonus: float = 1.0,
                        compatible_bonus: float = 0.5) -> float:
    """Score deuterated solvent match.

    Returns 1.0 for same solvent, 0.5 for compatible deuterated solvents,
    0.0 for different solvents.
    """
    if not query_solvent or not candidate_solvent:
        return 0.5  # Unknown — neutral
    q = query_solvent.lower().replace("-d6", "").replace("-d8", "").replace("d", "")
    c = candidate_solvent.lower().replace("-d6", "").replace("-d8", "").replace("d", "")
    if q == c:
        return same_bonus
    # Both deuterated but different base
    if ("dmso" in q and "dmso" in c) or ("chloroform" in q and "chloroform" in c):
        return compatible_bonus
    return 0.0


def score_shift_match(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    tolerance_ppm: float,
) -> float:
    """Score chemical shift matching.

    Normalized by candidate peak count: "what fraction of the standard's
    peaks are found at the expected positions in the sample?"
    Impurity peaks in the query that don't match are ignored.
    """
    n_cand = len(candidate_peaks)
    if n_cand == 0 or len(q_idx) == 0:
        return 0.0

    scores = []
    for qi, ci in zip(q_idx, c_idx):
        delta = abs(query_peaks[qi].shift_ppm - candidate_peaks[ci].shift_ppm)
        s = max(0.0, 1.0 - delta / tolerance_ppm)
        scores.append(s)

    # Score = average match quality * fraction of candidate peaks matched
    avg_quality = np.mean(scores) if scores else 0.0
    coverage = len(scores) / n_cand
    return float(avg_quality * coverage)


def score_intensity_correlation(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    method: str = "pearson",
) -> float:
    """Score intensity (integral or height) correlation between matched peaks."""
    if len(q_idx) < 2:
        return 0.5 if len(q_idx) > 0 else 0.0

    q_areas = np.array([query_peaks[i].area for i in q_idx])
    c_areas = np.array([candidate_peaks[i].area for i in c_idx])

    if np.sum(q_areas) <= 0:
        q_areas = np.array([query_peaks[i].height for i in q_idx])
    if np.sum(c_areas) <= 0:
        c_areas = np.array([candidate_peaks[i].height for i in c_idx])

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
            r = np.dot(q_areas, c_areas) / (
                np.linalg.norm(q_areas) * np.linalg.norm(c_areas) + 1e-10
            )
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
    """Score multiplicity pattern match."""
    if len(q_idx) == 0:
        return 0.0

    match_score = 0.0
    for qi, ci in zip(q_idx, c_idx):
        qm = query_peaks[qi].multiplicity
        cm = candidate_peaks[ci].multiplicity
        if qm == cm:
            match_score += 1.0
        elif qm.value == "?" or cm.value == "?":
            match_score += 0.5
        elif qm.value in ("s", "d", "t", "q") and cm.value in ("s", "d", "t", "q"):
            match_score += 0.3
        elif qm.value in ("dd", "dt", "td", "ddd") and cm.value in ("dd", "dt", "td", "ddd"):
            match_score += 0.3

    base = match_score / len(q_idx) if len(q_idx) > 0 else 0.0
    coverage = len(q_idx) / len(candidate_peaks) if candidate_peaks else 0.0
    return float(min(1.0, base * coverage))


def score_coupling_match(
    query_peaks: list[Peak],
    candidate_peaks: list[Peak],
    q_idx: np.ndarray,
    c_idx: np.ndarray,
    tolerance_hz: float,
) -> float:
    """Score coupling constant (J) matching."""
    if len(q_idx) == 0:
        return 0.0

    j_scores = []
    for qi, ci in zip(q_idx, c_idx):
        qj = query_peaks[qi].coupling_constants
        cj = candidate_peaks[ci].coupling_constants
        if not qj and not cj:
            j_scores.append(1.0)
        elif not qj or not cj:
            j_scores.append(0.0)
        else:
            j_diffs = []
            for jq in qj:
                best = min(abs(jq - jc) for jc in cj)
                j_diffs.append(max(0.0, 1.0 - best / tolerance_hz) if best <= tolerance_hz else 0.0)
            j_scores.append(np.mean(j_diffs) if j_diffs else 0.0)

    avg = float(np.mean(j_scores)) if j_scores else 0.0
    coverage = len(q_idx) / len(candidate_peaks) if candidate_peaks else 0.0
    return float(min(1.0, avg * coverage))
