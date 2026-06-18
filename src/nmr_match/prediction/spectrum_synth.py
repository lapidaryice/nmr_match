"""Synthetic NMR spectrum generation from peak lists.

Generates realistic 1H NMR spectra by summing Lorentzian/Gaussian
line shapes at predicted peak positions. Output can be saved as
JCAMP-DX and fed through the standard processing/matching pipeline.
"""

import numpy as np


def lorentzian(x: np.ndarray, x0: float, intensity: float, fwhm_ppm: float) -> np.ndarray:
    """Lorentzian line shape (standard NMR peak shape)."""
    gamma = fwhm_ppm / 2.0
    return intensity * (gamma**2) / ((x - x0) ** 2 + gamma**2)


def gaussian(x: np.ndarray, x0: float, intensity: float, fwhm_ppm: float) -> np.ndarray:
    """Gaussian line shape (for reference)."""
    sigma = fwhm_ppm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return intensity * np.exp(-((x - x0) ** 2) / (2.0 * sigma**2))


def voigt(x: np.ndarray, x0: float, intensity: float, fwhm_ppm: float,
          frac_lorentzian: float = 0.7) -> np.ndarray:
    """Voigt profile: weighted mix of Lorentzian and Gaussian."""
    return (frac_lorentzian * lorentzian(x, x0, intensity, fwhm_ppm) +
            (1 - frac_lorentzian) * gaussian(x, x0, intensity, fwhm_ppm))


def _apply_splitting(x: np.ndarray, x0: float, intensity: float,
                     fwhm_ppm: float, j_hz: list[float], obs_freq: float,
                     peak_shape=lorentzian) -> np.ndarray:
    """Generate a multiplet by splitting the main peak with J-coupling.

    First-order splitting: each J value doubles the number of lines.
    """
    result = np.zeros_like(x)
    lines = [(x0, intensity)]

    for j_val in j_hz:
        j_ppm = j_val / obs_freq
        new_lines = []
        for pos, amp in lines:
            new_lines.append((pos - j_ppm / 2, amp / 2))
            new_lines.append((pos + j_ppm / 2, amp / 2))
        lines = new_lines

    for pos, amp in lines:
        result += peak_shape(x, pos, amp, fwhm_ppm)

    return result


class SpectrumSynthesizer:
    """Synthesizes a full NMR spectrum from a list of predicted peaks."""

    def __init__(self, obs_freq: float = 400.13, default_fwhm_hz: float = 0.6):
        self.obs_freq = obs_freq
        self.default_fwhm_hz = default_fwhm_hz

    def synthesize(
        self,
        peaks: list[dict],
        ppm_range: tuple[float, float] = (14.0, -1.0),
        n_points: int = 16384,
        baseline_noise: float = 0.001,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate a full spectrum from peak parameters.

        Parameters
        ----------
        peaks : list of dict
            Each dict: {'shift': float, 'intensity': float, 'fwhm_hz': float,
                        'multiplicity': str, 'j_coupling': list[float]}
        ppm_range : tuple
            (high_ppm, low_ppm) — NMR convention: high to low.
        n_points : int
            Number of points in the output spectrum.
        baseline_noise : float
            Small random noise to add for realism.

        Returns
        -------
        ppm_scale : np.ndarray
        spectrum : np.ndarray (real intensities)
        """
        ppm = np.linspace(ppm_range[0], ppm_range[1], n_points)
        spectrum = np.zeros(n_points)

        for peak in peaks:
            shift = float(peak.get("shift", 0))
            intensity = float(peak.get("intensity", 1.0))
            fwhm_hz = float(peak.get("fwhm_hz", self.default_fwhm_hz))
            fwhm_ppm = fwhm_hz / self.obs_freq
            multiplicity = peak.get("multiplicity", "s")
            j_coupling = peak.get("j_coupling", [])

            if j_coupling:
                spectrum += _apply_splitting(
                    ppm, shift, intensity, fwhm_ppm, j_coupling,
                    self.obs_freq, lorentzian
                )
            else:
                spectrum += lorentzian(ppm, shift, intensity, fwhm_ppm)

        # Add tiny baseline noise
        if baseline_noise > 0:
            spectrum += np.random.normal(0, baseline_noise * spectrum.max(), n_points)

        return ppm, spectrum

    @staticmethod
    def j_from_multiplicity(multiplicity: str, base_j: float = 7.0) -> list[float]:
        """Estimate J-coupling constants from multiplicity string.

        Common patterns:
          s  → []
          d  → [base_j]
          t  → [base_j, base_j]
          q  → [base_j, base_j, base_j]
          dd → [base_j, base_j * 0.6]
          dt → [base_j, base_j * 0.5, base_j * 0.5]
          td → [base_j, base_j * 0.5, base_j * 0.5]
          ddd→ [base_j, base_j * 0.6, base_j * 0.4]
          m  → []
        """
        code = multiplicity.lower().strip()
        if code == "s":
            return []
        elif code == "d":
            return [base_j]
        elif code == "t":
            return [base_j, base_j]
        elif code == "q":
            return [base_j, base_j, base_j]
        elif code == "dd":
            return [base_j, base_j * 0.6]
        elif code in ("dt", "td"):
            return [base_j, base_j * 0.5, base_j * 0.5]
        elif code == "ddd" or code == "dq":
            return [base_j, base_j * 0.6, base_j * 0.4]
        elif code == "m":
            return []
        else:
            return [base_j] * min(len(code), 4)
