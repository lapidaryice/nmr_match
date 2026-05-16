"""Result ranking and filtering."""

from ..models.match_result import MatchResult, PeakAssignment
from ..library.index import LibraryIndex


class ResultRanker:
    """Sorts match results, applies thresholds, returns top-N."""

    def __init__(self, min_score: float = 0.30, max_results: int = 10):
        self.min_score = min_score
        self.max_results = max_results

    def rank(
        self,
        raw_scores: dict[str, dict],
        index: LibraryIndex,
    ) -> list[MatchResult]:
        results = []
        for entry_id, scores in raw_scores.items():
            if scores["composite"] < self.min_score:
                continue
            assignments = [
                PeakAssignment(
                    query_peak_index=a["query_peak_idx"],
                    candidate_peak_index=a["candidate_peak_idx"],
                    query_shift_ppm=a["query_shift"],
                    candidate_shift_ppm=a["candidate_shift"],
                    delta_ppm=a["delta_ppm"],
                    multiplicity_match=a["multiplicity_match"],
                )
                for a in scores.get("assignments", [])
            ]
            results.append(MatchResult(
                rank=0,
                compound_name=index.get_name(entry_id),
                composite_score=scores["composite"],
                sub_scores={
                    "solvent": scores.get("solvent", 0),
                    "shift": scores["shift"],
                    "intensity": scores["intensity"],
                    "multiplicity": scores["multiplicity"],
                    "coupling": scores["coupling"],
                },
                matched_peaks=scores["matched_peaks"],
                total_query_peaks=scores.get("n_query", 0),
                total_candidate_peaks=scores.get("n_candidate_peaks",
                                                  index.get_peak_count(entry_id)),
                assignments=assignments,
                entry_id=entry_id,
                candidate_metadata={
                    "n_missed": scores.get("n_missed_standard_peaks", 0),
                },
            ))

        results.sort(key=lambda r: r.composite_score, reverse=True)
        results = results[:self.max_results]
        for i, r in enumerate(results):
            r.rank = i + 1

        return results
