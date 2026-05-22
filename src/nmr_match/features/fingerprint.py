"""Feature extraction orchestrator."""

import logging

from dataclasses import replace

import numpy as np

from ..models.spectrum import Spectrum
from ..models.peak import Peak, Multiplicity
from ..models.feature_vector import FeatureVector
from ..utils.config import FingerprintConfig
from .. import ExtractionError
from .peak_picking import pick_peaks
from .integration import integrate_peaks
from .multiplicity import analyze_multiplicity

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extracts spectral features from a processed NMR spectrum."""

    def __init__(self, config: FingerprintConfig):
        self.config = config

    def extract(self, spectrum: Spectrum,
                pre_picked: list[Peak] | None = None) -> FeatureVector:
        """Extract FeatureVector from a processed Spectrum.

        If pre_picked is provided (e.g. from Bruker peaklist.xml), those
        peaks are used directly and peak picking is skipped.
        """
        if spectrum.processed_data is None or spectrum.ppm_scale is None:
            raise ExtractionError("Spectrum has not been processed")

        spec = spectrum.processed_data.astype(np.float64)
        ppm = spectrum.ppm_scale
        obs_freq = spectrum.params.get("obs_freq_mhz", 400.0)

        # For vendor-processed data, apply minimal cleanup
        spec = np.clip(spec, 0, None)
        if spec.max() <= 0:
            raise ExtractionError("No positive signal in spectrum")

        # 0. Use pre-picked peaks if available (Bruker peaklist.xml)
        if pre_picked:
            peaks = pre_picked
            # Look up heights and integrate from the spectrum data
            from scipy.integrate import trapezoid
            hz_per_pt = abs(ppm[1] - ppm[0]) * obs_freq
            max_search_pts = int(50.0 / hz_per_pt)  # ±50 Hz search window
            for p in peaks:
                idx = np.argmin(np.abs(ppm - p.shift_ppm))
                if p.height <= 0:
                    p.height = float(spec[idx])

                # Search for half-height within limited window
                half_h = p.height / 2.0
                half_h = max(half_h, spec[idx] * 0.1)  # minimum meaningful threshold

                left = idx
                for _ in range(max_search_pts):
                    if left <= 0 or spec[left] < half_h:
                        break
                    left -= 1

                right = idx
                for _ in range(max_search_pts):
                    if right >= len(spec) - 1 or spec[right] < half_h:
                        break
                    right += 1

                if right > left:
                    area = abs(trapezoid(spec[left:right+1], ppm[left:right+1]))
                    p.area = area
                    p.fwhm_hz = (right - left) * hz_per_pt
                    p.left_bound_ppm = ppm[left]
                    p.right_bound_ppm = ppm[right]
            # Run multiplicity and coupling analysis on pre-picked peaks
            peaks = analyze_multiplicity(
                peaks, spec, ppm, obs_freq, self.config.multiplicity
            )
            fv = FeatureVector(
                peaks=peaks,
                n_peaks=len(peaks),
                spectral_range=(min(p.shift_ppm for p in peaks),
                                max(p.shift_ppm for p in peaks)),
                total_integral=sum(p.area for p in peaks),
                source_metadata=spectrum.metadata,
            )
            logger.info(f"Used {len(peaks)} pre-picked peaks from vendor data")
            return fv

        # 1. Peak picking — retry with lower threshold if no peaks found
        pp_cfg = self.config.peak_picking
        peak_indices, peak_props = pick_peaks(spec, ppm, obs_freq, pp_cfg)
        n_found = len(peak_indices)

        if n_found == 0:
            # Retry with 10x lower height threshold for weak spectra
            from dataclasses import replace
            pp_relaxed = replace(
                pp_cfg,
                height_fraction=pp_cfg.height_fraction * 0.1,
                prominence_fraction=pp_cfg.prominence_fraction * 0.1,
            )
            peak_indices, peak_props = pick_peaks(spec, ppm, obs_freq, pp_relaxed)
            n_found = len(peak_indices)

        if n_found == 0:
            raise ExtractionError("No peaks detected in spectrum")
        elif n_found < len(peak_indices):
            logger.debug(f"Found {n_found} peaks (after retry with relaxed threshold)")

        # 2. Integration
        areas, left_bounds, right_bounds, fwhm_vals = integrate_peaks(
            spec, ppm, peak_indices, self.config.integration
        )

        # 3. Build Peak objects
        heights = peak_props.get("peak_heights", np.ones(n_found))
        peaks = []
        for i in range(n_found):
            pk = Peak(
                shift_ppm=float(ppm[peak_indices[i]]),
                height=float(heights[i]) if i < len(heights) else float(spec[peak_indices[i]]),
                area=areas[i] if i < len(areas) else 0.0,
                fwhm_hz=fwhm_vals[i] if i < len(fwhm_vals) else 0.0,
                left_bound_ppm=left_bounds[i] if i < len(left_bounds) else 0.0,
                right_bound_ppm=right_bounds[i] if i < len(right_bounds) else 0.0,
            )
            peaks.append(pk)

        # 4. Multiplicity analysis
        peaks = analyze_multiplicity(
            peaks, spec, ppm, obs_freq, self.config.multiplicity
        )

        shifts = [p.shift_ppm for p in peaks]
        spectral_range = (min(shifts), max(shifts)) if shifts else (0, 0)
        total_integral = sum(p.area for p in peaks)

        fv = FeatureVector(
            peaks=peaks,
            n_peaks=len(peaks),
            spectral_range=spectral_range,
            total_integral=total_integral,
            source_metadata=spectrum.metadata,
        )

        logger.info(f"Extracted features: {fv.n_peaks} peaks over "
                     f"{spectral_range[1]:.1f}-{spectral_range[0]:.1f} ppm")
        return fv
