"""Standard compound entry model."""

from dataclasses import dataclass, field


@dataclass
class StandardEntry:
    """Metadata for a standard compound in the library."""
    entry_id: str
    name: str
    solvent: str = ""
    obs_freq_mhz: float = 400.0
    n_peaks: int = 0
    spectral_range_ppm: tuple[float, float] = (0.0, 0.0)
    source_path: str = ""
    metadata: dict = field(default_factory=dict)
