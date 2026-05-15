"""Phase correction for NMR spectra.

Supports magnitude mode (default, no phasing needed) and ACME-based
automatic phase correction when nmrglue's proc_autophase is available.
"""

import numpy as np

from ..utils.config import PhaseConfig


def correct_phase(spec_complex: np.ndarray, config: PhaseConfig) -> np.ndarray:
    """Apply phase correction to a complex frequency-domain spectrum.

    Returns a real-valued, phase-corrected spectrum.
    """
    if config.method == "none":
        return spec_complex.real

    # Default: magnitude mode (robust, no phasing artifacts)
    if config.method == "magnitude":
        return np.abs(spec_complex)

    # Try ACME if requested
    if config.method == "acme":
        try:
            import nmrglue.proc_autophase as ap
            result = ap.autops(spec_complex.real, "acme", maxiter=config.acme_maxiter)
            if result is not None and np.any(result != 0):
                return result
        except (ImportError, ModuleNotFoundError, Exception):
            pass

    # Fallback: magnitude mode
    return np.abs(spec_complex)
