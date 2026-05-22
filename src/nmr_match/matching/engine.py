"""Matching engine: top-level orchestrator for library screening."""

import logging
from collections.abc import Callable

from ..models.feature_vector import FeatureVector
from ..models.match_result import MatchResult
from ..library.store import LibraryStore
from ..library.index import LibraryIndex
from ..utils.config import MatchingConfig
from ..utils.progress import create_progress
from .prefilter import PreFilter
from .composite import CompositeScorer
from .ranker import ResultRanker

logger = logging.getLogger(__name__)


class MatchingEngine:
    """Top-level orchestrator for matching an unknown against the library."""

    def __init__(self, store: LibraryStore, index: LibraryIndex, config: MatchingConfig):
        self.store = store
        self.index = index
        self.config = config
        self.prefilter = PreFilter(index, config.prefilter)
        self.scorer = CompositeScorer(config)
        self.ranker = ResultRanker(
            config.composite.min_score,
            config.composite.max_results,
        )

    def match(self, query: FeatureVector,
              show_progress: bool = True,
              progress_callback: Callable[[int, int], None] | None = None,
              ) -> list[MatchResult]:
        """Match a query feature vector against the library.

        Args:
            query: FeatureVector from the unknown spectrum.
            show_progress: Whether to show a tqdm progress bar (CLI mode).
            progress_callback: Optional callback(current, total) for GUI mode.
        """
        # 1. Pre-filter
        candidates = self.prefilter.filter(query)
        if not candidates:
            logger.warning("No candidates passed pre-filter")
            return []

        logger.info(f"Pre-filter: {len(candidates)} candidates to score")
        total = len(candidates)

        # 2. Score each candidate
        raw_scores: dict[str, dict] = {}
        if progress_callback:
            for i, entry_id in enumerate(candidates):
                progress_callback(i, total)
                try:
                    candidate_fv = self.store.read_entry(entry_id)
                except Exception as e:
                    logger.warning(f"Failed to read entry {entry_id}: {e}")
                    continue
                score_result = self.scorer.score(query, candidate_fv)
                score_result["n_query"] = query.n_peaks
                raw_scores[entry_id] = score_result
            progress_callback(total, total)
        else:
            it = create_progress(
                candidates, desc="Scoring candidates", disable=not show_progress
            )
            for entry_id in it:
                try:
                    candidate_fv = self.store.read_entry(entry_id)
                except Exception as e:
                    logger.warning(f"Failed to read entry {entry_id}: {e}")
                    continue
                score_result = self.scorer.score(query, candidate_fv)
                score_result["n_query"] = query.n_peaks
                raw_scores[entry_id] = score_result

        # 3. Rank and filter
        results = self.ranker.rank(raw_scores, self.index)
        logger.info(f"Matching complete: {len(results)} results above threshold")

        return results
