"""FFT and zero-filling for NMR data."""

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


def fid_to_spectrum(fid: np.ndarray, target_size: int | None = None) -> np.ndarray:
    """Apply zero-filling and FFT, return complex spectrum after fftshift."""
    if target_size and target_size > len(fid):
        fid = zero_fill_fid(fid, target_size)
    spec = fft(fid)
    return fftshift(spec)


def make_ppm_scale(sw_hz: float, obs_freq_mhz: float, n_points: int) -> np.ndarray:
    """Generate ppm axis for a processed spectrum.

    Returns ppm values from high to low (standard NMR convention).
    """
    if obs_freq_mhz <= 0:
        raise ValueError("Observer frequency must be positive")
    half_sw_ppm = sw_hz / obs_freq_mhz / 2.0
    return np.linspace(half_sw_ppm, -half_sw_ppm, n_points)


def hz_to_ppm(value_hz: float, obs_freq_mhz: float) -> float:
    return value_hz / obs_freq_mhz


def ppm_to_hz(value_ppm: float, obs_freq_mhz: float) -> float:
    return value_ppm * obs_freq_mhz
