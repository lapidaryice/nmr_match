from dataclasses import dataclass, field
import numpy as np


@dataclass
class Spectrum:
    """Universal container for NMR spectrum data.

    When is_processed=True, processed_data and ppm_scale are pre-populated
    from vendor-processed data (e.g. Bruker pdata/1/1r) and the processing
    pipeline is skipped.
    """

    fid: np.ndarray
    params: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    ppm_scale: np.ndarray | None = None
    processed_data: np.ndarray | None = None
    is_processed: bool = False
