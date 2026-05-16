from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path

import yaml


class WindowFunction(str, Enum):
    NONE = "none"
    EM = "em"
    GM = "gm"
    SINE = "sine"
    SINE_SQUARED = "sine2"


class PhaseMethod(str, Enum):
    NONE = "none"
    MAGNITUDE = "magnitude"
    PEAK_MINIMA = "peak_minima"
    ACME = "acme"


class BaselineMethod(str, Enum):
    NONE = "none"
    CBF = "cbf"
    POLY = "poly"
    SOLVENT_SINE = "sol_sine"
    MEDIAN = "median"
    CONSTANT = "constant"


class ReferenceMethod(str, Enum):
    NONE = "none"
    TMS = "tms"
    SOLVENT = "solvent"
    MANUAL = "manual"


class IntensityMetric(str, Enum):
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    COSINE = "cosine"


class OutputFormat(str, Enum):
    TABLE = "table"
    JSON = "json"
    CSV = "csv"


@dataclass
class WindowConfig:
    function: str = "em"
    em_lb_hz: float = 0.3
    gm_gf: float = 0.0


@dataclass
class PhaseConfig:
    method: str = "peak_minima"
    acme_maxiter: int = 500


@dataclass
class BaselineConfig:
    method: str = "cbf"
    solvent_filter_width: int = 512
    median_window: int = 400


@dataclass
class ReferencingConfig:
    method: str = "solvent"
    solvent: str = "CDCl3"
    tms_search_window_ppm: float = 3.0
    manual_shift_ppm: float = 0.0


@dataclass
class ProcessingConfig:
    zero_fill: int = 65536
    window: WindowConfig = field(default_factory=WindowConfig)
    phase: PhaseConfig = field(default_factory=PhaseConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    referencing: ReferencingConfig = field(default_factory=ReferencingConfig)


@dataclass
class PeakPickingConfig:
    height_fraction: float = 0.01
    prominence_fraction: float = 0.005
    distance_ppm: float = 0.005
    min_width_hz: float = 0.5


@dataclass
class IntegrationConfig:
    rel_height: float = 0.5
    normalize: bool = True


@dataclass
class MultiplicityConfig:
    cluster_distance_hz: float = 2.0
    j_tolerance_hz: float = 0.3
    min_peak_ratio: float = 0.05


@dataclass
class FingerprintConfig:
    peak_picking: PeakPickingConfig = field(default_factory=PeakPickingConfig)
    integration: IntegrationConfig = field(default_factory=IntegrationConfig)
    multiplicity: MultiplicityConfig = field(default_factory=MultiplicityConfig)


@dataclass
class PrefilterConfig:
    peak_count_tolerance: float = 0.5
    range_overlap_min: float = 0.3
    max_candidates: int = 50


@dataclass
class SolventMatchConfig:
    weight: float = 0.10
    same_bonus: float = 1.0
    compatible_bonus: float = 0.5


@dataclass
class ShiftMatchConfig:
    tolerance_ppm: float = 0.03
    weight: float = 0.30


@dataclass
class IntensityMatchConfig:
    weight: float = 0.25
    method: str = "pearson"


@dataclass
class MultiplicityMatchConfig:
    weight: float = 0.15
    exact_match_bonus: float = 0.10


@dataclass
class CouplingMatchConfig:
    weight: float = 0.20
    tolerance_hz: float = 0.5


@dataclass
class CompositeConfig:
    min_score: float = 0.30
    max_results: int = 10


@dataclass
class MatchingConfig:
    prefilter: PrefilterConfig = field(default_factory=PrefilterConfig)
    solvent: SolventMatchConfig = field(default_factory=SolventMatchConfig)
    shift: ShiftMatchConfig = field(default_factory=ShiftMatchConfig)
    intensity: IntensityMatchConfig = field(default_factory=IntensityMatchConfig)
    multiplicity: MultiplicityMatchConfig = field(default_factory=MultiplicityMatchConfig)
    coupling: CouplingMatchConfig = field(default_factory=CouplingMatchConfig)
    composite: CompositeConfig = field(default_factory=CompositeConfig)


@dataclass
class LibraryConfig:
    standards_dir: str = "./data/standards"
    output_path: str = "./data/library/standards.h5"
    compound_name_from: str = "dirname"
    parallel_workers: int = 4
    resume: bool = True


@dataclass
class OutputConfig:
    format: str = "table"
    show_assignments: bool = False
    show_sub_scores: bool = True


@dataclass
class AppConfig:
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    features: FingerprintConfig = field(default_factory=FingerprintConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    library: LibraryConfig = field(default_factory=LibraryConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _dict_to_dataclass(cls: type, data: dict) -> object:
    """Recursively convert a dict to a dataclass instance."""
    if data is None:
        return cls()
    field_types = {f.name: f.type for f in fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in field_types:
            continue
        ft = field_types[key]
        if isinstance(value, dict) and hasattr(ft, "__dataclass_fields__"):
            kwargs[key] = _dict_to_dataclass(ft, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> AppConfig:
    """Load configuration from a YAML file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _dict_to_dataclass(AppConfig, raw)


def load_solvents(path: str | Path) -> dict:
    """Load solvent reference data from a YAML file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return raw.get("solvents", {})
