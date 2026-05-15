"""Weighted composite scoring."""

import logging

import numpy as np

from ..models.peak import Peak
from ..models.feature_vector import FeatureVector
from ..utils.config import MatchingConfig
from .assignment import HungarianAssigner
from .scorers import (
    score_shift_match,
    score_intensity_correlation,
    score_multiplicity_match,
    score_coupling_match,
)

logger = logging.getLogger(__name__)


class CompositeScorer:
    """Computes weighted composite similarity score."""

    def __init__(self, config: MatchingConfig):
        self.config = config
        self.assigner = HungarianAssigner(config.shift.tolerance_ppm)

    def score(self, query: FeatureVector, candidate: FeatureVector) -> dict:
        """Compute all dimension scores and the composite score.

        Returns a dict with:
            composite: float [0,1]
            shift, intensity, multiplicity, coupling: float [0,1]
            matched_peaks: int
            n_unmatched: int
            assignments: list of (q_idx, c_idx, delta_ppm, mult_match)
        """
        cfg = self.config

        # 1. Peak assignment
        q_idx, c_idx, _, n_unmatched = self.assigner.assign(
            query.peaks, candidate.peaks
        )

        # 2. Dimension scores
        shift_s = score_shift_match(
            query.peaks, candidate.peaks, q_idx, c_idx, cfg.shift.tolerance_ppm
        )
        intensity_s = score_intensity_correlation(
            query.peaks, candidate.peaks, q_idx, c_idx, cfg.intensity.method
        )
        mult_s = score_multiplicity_match(
            query.peaks, candidate.peaks, q_idx, c_idx, cfg.multiplicity.exact_match_bonus
        )
        coupling_s = score_coupling_match(
            query.peaks, candidate.peaks, q_idx, c_idx, cfg.coupling.tolerance_hz
        )

        # 3. Weighted composite
        composite = (
            cfg.shift.weight * shift_s +
            cfg.intensity.weight * intensity_s +
            cfg.multiplicity.weight * mult_s +
            cfg.coupling.weight * coupling_s
        )

        # 4. Penalty for unmatched peaks
        penalty = n_unmatched * cfg.composite.unmatched_peak_penalty
        composite = max(0.0, min(1.0, composite - penalty))

        # Build assignment details
        assignments = []
        for qi, ci in zip(q_idx, c_idx):
            qm = query.peaks[qi].multiplicity
            cm = candidate.peaks[ci].multiplicity
            assignments.append({
                "query_peak_idx": int(qi),
                "candidate_peak_idx": int(ci),
                "query_shift": query.peaks[qi].shift_ppm,
                "candidate_shift": candidate.peaks[ci].shift_ppm,
                "delta_ppm": abs(query.peaks[qi].shift_ppm - candidate.peaks[ci].shift_ppm),
                "multiplicity_match": qm == cm,
            })

        return {
            "composite": round(float(composite), 4),
            "shift": round(float(shift_s), 4),
            "intensity": round(float(intensity_s), 4),
            "multiplicity": round(float(mult_s), 4),
            "coupling": round(float(coupling_s), 4),
            "matched_peaks": len(q_idx),
            "n_unmatched": n_unmatched,
            "assignments": assignments,
        }
