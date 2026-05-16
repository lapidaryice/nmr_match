"""Weighted composite scoring — main component matching.

Scoring philosophy: "Does the standard (candidate) appear in the sample (query)?"
- Extra peaks in the query (impurities) do NOT reduce the score.
- Score is normalized by candidate peak count (the standard).
- Solvent type is a matching bonus.
"""

import logging

import numpy as np

from ..models.peak import Peak
from ..models.feature_vector import FeatureVector
from ..utils.config import MatchingConfig
from .assignment import HungarianAssigner
from .scorers import (
    score_solvent_match,
    score_shift_match,
    score_intensity_correlation,
    score_multiplicity_match,
    score_coupling_match,
)

logger = logging.getLogger(__name__)


class CompositeScorer:
    """Computes weighted composite similarity score for main component matching."""

    def __init__(self, config: MatchingConfig):
        self.config = config
        self.assigner = HungarianAssigner(config.shift.tolerance_ppm)

    def score(self, query: FeatureVector, candidate: FeatureVector) -> dict:
        """Compute all dimension scores and the composite score.

        The composite score represents how well the standard (candidate)
        matches the main component in the sample (query). Impurity peaks
        in the query do not penalize the score.
        """
        cfg = self.config

        # 1. Peak assignment (Hungarian algorithm)
        q_idx, c_idx, _, _ = self.assigner.assign(
            query.peaks, candidate.peaks
        )

        # 2. Solvent match
        q_solvent = query.source_metadata.get("solvent", "")
        c_solvent = candidate.source_metadata.get("solvent", "")
        solvent_s = score_solvent_match(
            q_solvent, c_solvent,
            cfg.solvent.same_bonus, cfg.solvent.compatible_bonus
        )

        # 3. Dimension scores (all normalized by candidate = standard)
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

        # 4. Weighted composite — no penalty for unmatched query peaks (impurities)
        composite = (
            cfg.solvent.weight * solvent_s +
            cfg.shift.weight * shift_s +
            cfg.intensity.weight * intensity_s +
            cfg.multiplicity.weight * mult_s +
            cfg.coupling.weight * coupling_s
        )
        composite = max(0.0, min(1.0, composite))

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

        # Count unmatched candidate peaks (standard peaks not found in sample)
        matched_candidate = len(set(c_idx))
        n_candidate = len(candidate.peaks)
        n_missed = n_candidate - matched_candidate

        return {
            "composite": round(float(composite), 4),
            "solvent": round(float(solvent_s), 4),
            "shift": round(float(shift_s), 4),
            "intensity": round(float(intensity_s), 4),
            "multiplicity": round(float(mult_s), 4),
            "coupling": round(float(coupling_s), 4),
            "matched_peaks": len(q_idx),
            "n_candidate_peaks": n_candidate,
            "n_missed_standard_peaks": n_missed,
            "assignments": assignments,
        }
