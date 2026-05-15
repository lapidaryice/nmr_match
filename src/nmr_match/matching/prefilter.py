"""Fast coarse screening to reduce full-matching candidates."""

import logging

from ..models.feature_vector import FeatureVector
from ..library.index import LibraryIndex
from ..utils.config import PrefilterConfig

logger = logging.getLogger(__name__)


class PreFilter:
    """Fast coarse screening using peak count and spectral range."""

    def __init__(self, index: LibraryIndex, config: PrefilterConfig):
        self.index = index
        self.config = config

    def filter(self, query: FeatureVector) -> list[str]:
        """Apply cascade of cheap filters, return candidate entry_ids.

        1. Peak count filter (reject drastic mismatches)
        2. Spectral range overlap filter (Jaccard)
        3. Limit to max_candidates
        """
        n_query = query.n_peaks
        q_range = query.spectral_range

        # Stage 1: Peak count
        candidates = self.index.filter_by_peak_count(
            n_query, self.config.peak_count_tolerance
        )
        logger.debug(f"After peak count filter: {len(candidates)} candidates")

        # Stage 2: Spectral range overlap
        if len(candidates) > self.config.max_candidates:
            candidates = self.index.filter_by_range_overlap(
                q_range, self.config.range_overlap_min
            )
            logger.debug(f"After range overlap filter: {len(candidates)} candidates")

        # Stage 3: Cap
        if len(candidates) > self.config.max_candidates:
            # Keep the candidates with closest peak counts
            candidates.sort(key=lambda eid: abs(
                self.index.get_peak_count(eid) - n_query
            ))
            candidates = candidates[:self.config.max_candidates]
            logger.debug(f"Capped to {len(candidates)} candidates")

        return candidates
