"""In-memory index for fast library pre-filtering."""

import logging

import numpy as np

from .store import LibraryStore

logger = logging.getLogger(__name__)


class LibraryIndex:
    """Fast lookup structures for library entries.

    Builds upon LibraryStore metadata, providing O(1) lookups
    by peak count and spectral range.
    """

    def __init__(self):
        self._names: dict[str, str] = {}          # entry_id -> compound name
        self._peak_counts: dict[str, int] = {}    # entry_id -> n_peaks
        self._ranges: dict[str, tuple[float, float]] = {}  # entry_id -> (min, max) ppm
        self._entry_ids: list[str] = []

    def build(self, store: LibraryStore) -> None:
        """Build index from library store metadata."""
        metadata = store.read_all_metadata()
        self._entry_ids = []
        for m in metadata:
            eid = m["entry_id"]
            self._entry_ids.append(eid)
            self._names[eid] = m["name"]
            self._peak_counts[eid] = m["n_peaks"]
            self._ranges[eid] = m["spectral_range_ppm"]
        logger.info(f"Index built: {len(self._entry_ids)} entries")

    @property
    def entry_ids(self) -> list[str]:
        return self._entry_ids

    def get_name(self, entry_id: str) -> str:
        return self._names.get(entry_id, entry_id)

    def get_peak_count(self, entry_id: str) -> int:
        return self._peak_counts.get(entry_id, 0)

    def get_range(self, entry_id: str) -> tuple[float, float]:
        return self._ranges.get(entry_id, (0, 0))

    def filter_by_peak_count(
        self, n_query: int, tolerance: float
    ) -> list[str]:
        """Return entry_ids with peak counts within tolerance.

        tolerance = |n1 - n2| / max(n1, n2)
        """
        if n_query <= 0:
            return []
        result = []
        for eid, n_cand in self._peak_counts.items():
            if max(n_query, n_cand) == 0:
                continue
            ratio = abs(n_query - n_cand) / max(n_query, n_cand)
            if ratio <= tolerance:
                result.append(eid)
        return result

    def filter_by_range_overlap(
        self,
        query_range: tuple[float, float],
        min_overlap: float,
    ) -> list[str]:
        """Filter entries by Jaccard overlap of spectral ranges.

        Jaccard = |intersection| / |union|
        """
        q_min, q_max = min(query_range), max(query_range)
        q_range = q_max - q_min
        if q_range <= 0:
            return []
        result = []
        for eid, (c_min, c_max) in self._ranges.items():
            c_range = c_max - c_min
            if c_range <= 0:
                continue
            overlap_min = max(q_min, c_min)
            overlap_max = min(q_max, c_max)
            overlap = overlap_max - overlap_min
            union = q_range + c_range - overlap
            if union > 0 and (overlap / union) >= min_overlap:
                result.append(eid)
        return result
