"""Phase correction for NMR spectra using nmrglue's ACME algorithm."""

import numpy as np

from ..utils.config import PhaseConfig


def correct_phase(spec_complex: np.ndarray, config: PhaseConfig) -> np.ndarray:
    """Apply automatic phase correction to a complex frequency-domain spectrum.

    Uses nmrglue's ACME algorithm for zero- and first-order phase correction.
    Falls back to magnitude mode if ACME is unavailable or fails.

    Args:
        spec_complex: Complex frequency-domain spectrum (after fftshift).
        config: Phase correction parameters.

    Returns:
        Real-valued, phase-corrected spectrum.
    """
    if config.method == "none":
        return spec_complex.real

    if config.method == "magnitude":
        return np.abs(spec_complex)

    # Use nmrglue's automatic phase correction (peak_minima or acme)
    method_name = config.method if config.method in ("acme", "peak_minima") else "peak_minima"
    try:
        from nmrglue.process.proc_autophase import autops
        result = autops(spec_complex.real, method_name, maxiter=config.acme_maxiter)
        if result is not None and np.any(result != 0):
            return result
    except Exception:
        pass

    return np.abs(spec_complex)
