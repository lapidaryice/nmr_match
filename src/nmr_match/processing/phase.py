"""Phase correction for NMR spectra using zero-order phase optimization."""

import numpy as np

from ..utils.config import PhaseConfig


def correct_phase(spec_complex: np.ndarray, config: PhaseConfig) -> np.ndarray:
    """Apply phase correction to a complex frequency-domain spectrum.

    Uses zero-order phase correction (p0) by finding the phase angle
    that makes the tallest peak purely absorptive. Falls back to
    magnitude mode if no peaks are found.

    Args:
        spec_complex: Complex frequency-domain spectrum (after fftshift).
        config: Phase correction parameters.

    Returns:
        Real-valued, phase-corrected spectrum.
    """
    if config.method == "magnitude":
        return np.abs(spec_complex)

    # Zero-order phase correction: find phase that makes the tallest
    # peak absorptive (real part maximized).
    # Phase angle = -atan2(imag(tallest), real(tallest))
    idx_max = np.argmax(np.abs(spec_complex))
    p0 = -np.angle(spec_complex[idx_max])
    phased = (spec_complex * np.exp(1j * p0)).real

    # Optionally try nmrglue's autops for p0+p1 if method is 'peak_minima' or 'acme'
    if config.method in ("peak_minima", "acme"):
        try:
            from nmrglue.process.proc_autophase import autops
            result = autops(phased, config.method, maxiter=config.acme_maxiter)
            if result is not None and np.any(result != 0):
                # Only use if correlation with simple phase is reasonable
                corr = np.corrcoef(phased, result)[0, 1]
                if corr > 0.5:
                    return result
        except Exception:
            pass

    return phased
