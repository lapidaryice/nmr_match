from dataclasses import dataclass
import numpy as np


@dataclass
class Spectrum:
    """Universal container for NMR spectrum data."""

    fid: np.ndarray
    params: dict
    metadata: dict
    ppm_scale: np.ndarray | None = None
    processed_data: np.ndarray | None = None
