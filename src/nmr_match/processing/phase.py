"""Phase correction using nmrglue's ACME/peak_minima autophase algorithm.

Input: complex FFT result in natural order (low→high Hz, no fftshift).
Output: real-valued phased spectrum in the same order.
"""

import logging
import numpy as np

from ..utils.config import PhaseConfig

logger = logging.getLogger(__name__)


def correct_phase(spec_complex: np.ndarray, config: PhaseConfig) -> np.ndarray:
    """Apply automatic zero- and first-order phase correction.

    Pipeline:
      1. Rough p0 correction: align the tallest peak to be absorptive.
      2. Refinement: use nmrglue autops (ACME or peak_minima) to find
         optimal p0 + p1 that minimize spectral entropy / maximize peaks.
      3. If autops fails or produces garbage, use the rough p0 result.

    Args:
        spec_complex: Complex FFT result (low→high Hz, NO fftshift).
        config: Phase correction parameters.

    Returns:
        Real-valued, phase-corrected spectrum (low→high Hz order).
    """
    if config.method == "magnitude":
        return np.abs(spec_complex)

    # --- Step 1: rough p0 from tallest peak ---
    idx_max = np.argmax(np.abs(spec_complex))
    p0_rough = -np.angle(spec_complex[idx_max])
    phased_rough = (spec_complex * np.exp(1j * p0_rough)).real

    if config.method == "none":
        return phased_rough

    # --- Step 2: refine with nmrglue autops (p0 + p1) ---
    method_name = config.method if config.method in ("acme", "peak_minima") else "peak_minima"
    try:
        from nmrglue.process.proc_autophase import autops
        result = autops(phased_rough, method_name, maxiter=config.acme_maxiter, disp=False)
        if result is not None and np.any(np.abs(result) > 0):
            # Check that autops didn't produce garbage
            corr = np.corrcoef(phased_rough.ravel(), result.ravel())[0, 1]
            if corr > 0.3:
                logger.debug(f"autops {method_name}: correlation={corr:.3f}, accepted")
                return result
            else:
                logger.debug(f"autops {method_name}: correlation={corr:.3f}, rejected, using p0")
    except Exception as e:
        logger.debug(f"autops {method_name} failed: {e}")

    return phased_rough
