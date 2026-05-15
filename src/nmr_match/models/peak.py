from dataclasses import dataclass, field
from enum import Enum


class Multiplicity(str, Enum):
    UNKNOWN = "?"
    SINGLET = "s"
    DOUBLET = "d"
    TRIPLET = "t"
    QUARTET = "q"
    QUINTET = "quin"
    SEXTET = "sext"
    SEPTET = "sept"
    DOUBLET_OF_DOUBLETS = "dd"
    DOUBLET_OF_TRIPLETS = "dt"
    TRIPLET_OF_DOUBLETS = "td"
    DOUBLET_OF_DOUBLET_OF_DOUBLETS = "ddd"


@dataclass
class Peak:
    """A detected peak in a processed NMR spectrum."""

    shift_ppm: float
    height: float
    area: float = 0.0
    fwhm_hz: float = 0.0
    multiplicity: Multiplicity = Multiplicity.UNKNOWN
    coupling_constants: list[float] = field(default_factory=list)
    left_bound_ppm: float = 0.0
    right_bound_ppm: float = 0.0
