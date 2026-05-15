from dataclasses import dataclass, field
import hashlib
import json

from .peak import Peak


@dataclass
class FeatureVector:
    """Extracted spectral features for matching."""

    peaks: list[Peak]
    n_peaks: int
    spectral_range: tuple[float, float]
    total_integral: float
    source_metadata: dict = field(default_factory=dict)
    checksum: str = ""

    def __post_init__(self):
        if not self.checksum:
            self.checksum = self._compute_checksum()

    def _compute_checksum(self) -> str:
        peak_data = [
            (p.shift_ppm, p.area, p.fwhm_hz, p.multiplicity.value,
             p.coupling_constants)
            for p in self.peaks
        ]
        raw = json.dumps(peak_data, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
