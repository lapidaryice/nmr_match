"""FFT, zero-filling, and spectral ordering for NMR data."""

import numpy as np
from scipy.fft import fft, fftshift


def zero_fill_fid(fid: np.ndarray, target_size: int) -> np.ndarray:
    """Zero-fill FID to target_size points."""
    current = len(fid)
    if target_size <= current:
        return fid
    zf = np.zeros(target_size, dtype=fid.dtype)
    zf[:current] = fid
    return zf


def fid_to_freq(fid: np.ndarray, target_size: int | None = None) -> np.ndarray:
    """Zero-fill and FFT. Returns complex spectrum WITHOUT fftshift.

    The output has frequencies ordered low→high Hz (standard NMR convention).
    This is the correct ordering for phase correction with autops.
    Use fftshift_spectrum() afterwards for display and peak picking.
    """
    if target_size and target_size > len(fid):
        fid = zero_fill_fid(fid, target_size)
    return fft(fid)


def shift_spectrum(spec: np.ndarray) -> np.ndarray:
    """Apply fftshift to put DC (0 Hz) at the center of the spectrum."""
    return fftshift(spec)


def make_ppm_scale(sw_hz: float, obs_freq_mhz: float, n_points: int,
                   offset_ppm: float = 0.0) -> np.ndarray:
    """Generate ppm axis for a fftshifted spectrum.

    With offset_ppm=0, the axis goes from +sw/2 to -sw/2 (center at 0 ppm).
    With offset_ppm set (e.g. from Bruker OFFSET), the axis is shifted.
    """
    if obs_freq_mhz <= 0:
        raise ValueError("Observer frequency must be positive")
    half_sw_ppm = sw_hz / obs_freq_mhz / 2.0
    if offset_ppm:
        center = offset_ppm - half_sw_ppm
        return np.linspace(center + 2 * half_sw_ppm, center, n_points)
    return np.linspace(half_sw_ppm, -half_sw_ppm, n_points)


def hz_to_ppm(value_hz: float, obs_freq_mhz: float) -> float:
    return value_hz / obs_freq_mhz


def ppm_to_hz(value_ppm: float, obs_freq_mhz: float) -> float:
    return value_ppm * obs_freq_mhz
