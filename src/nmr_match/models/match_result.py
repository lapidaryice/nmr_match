from dataclasses import dataclass, field


@dataclass
class PeakAssignment:
    query_peak_index: int
    candidate_peak_index: int
    query_shift_ppm: float
    candidate_shift_ppm: float
    delta_ppm: float
    multiplicity_match: bool


@dataclass
class MatchResult:
    rank: int
    compound_name: str
    composite_score: float
    sub_scores: dict[str, float] = field(default_factory=dict)
    matched_peaks: int = 0
    total_query_peaks: int = 0
    total_candidate_peaks: int = 0
    assignments: list[PeakAssignment] = field(default_factory=list)
    entry_id: str = ""
    candidate_metadata: dict = field(default_factory=dict)
