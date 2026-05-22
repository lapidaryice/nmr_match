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

    # ── Public API ─────────────────────────────────────────

    def extract(self, spectrum: Spectrum,
                pre_picked: list[Peak] | None = None) -> FeatureVector:
        """Extract FeatureVector from a processed Spectrum.

        When pre_picked is provided (Bruker peaklist.xml):
          Hybrid mode — Bruker positions as skeleton, nmr_match fills in
          FWHM / area / multiplicity / J-coupling, supplements missed peaks,
          and filters noise.

        When pre_picked is None:
          Standard mode — full nmr_match peak picking pipeline.
        """
        if spectrum.processed_data is None or spectrum.ppm_scale is None:
            raise ExtractionError("Spectrum has not been processed")

        spec = spectrum.processed_data.astype(np.float64)
        ppm = spectrum.ppm_scale
        obs_freq = spectrum.params.get("obs_freq_mhz", 400.0)
        spec = np.clip(spec, 0, None)
        if spec.max() <= 0:
            raise ExtractionError("No positive signal in spectrum")

        if pre_picked:
            return self._extract_hybrid(pre_picked, spec, ppm, obs_freq,
                                        spectrum.metadata)
        else:
            return self._extract_standard(spec, ppm, obs_freq,
                                          spectrum.metadata)

    # ── Hybrid mode (Bruker skeleton + nmr_match enhancement) ─

    def _extract_hybrid(self, bruker_peaks: list[Peak], spec: np.ndarray,
                         ppm: np.ndarray, obs_freq: float,
                         metadata: dict) -> FeatureVector:
        """Bruker skeleton + nmr_match analysis + missed-peak supplement."""
        from scipy.integrate import trapezoid
        hz_per_pt = abs(ppm[1] - ppm[0]) * obs_freq

        # 1. Run nmr_match peak picking
        nmr_indices, nmr_props = pick_peaks(spec, ppm, obs_freq,
                                            self.config.peak_picking)
        if len(nmr_indices) == 0:
            pp_relaxed = replace(self.config.peak_picking,
                height_fraction=self.config.peak_picking.height_fraction * 0.1,
                prominence_fraction=self.config.peak_picking.prominence_fraction * 0.1)
            nmr_indices, nmr_props = pick_peaks(spec, ppm, obs_freq, pp_relaxed)

        # 2. Build + analyze nmr_match peaks
        nmr_peaks: list[Peak] = []
        for i, idx in enumerate(nmr_indices):
            h = float(nmr_props["peak_heights"][i]) if i < len(nmr_props.get("peak_heights", [])) else float(spec[idx])
            nmr_peaks.append(Peak(shift_ppm=float(ppm[idx]), height=h))
        nmr_peaks = analyze_multiplicity(nmr_peaks, spec, ppm, obs_freq,
                                         self.config.multiplicity)

        # 3. Integrate nmr peaks
        max_pts = int(50.0 / hz_per_pt)
        for p in nmr_peaks:
            idx = np.argmin(np.abs(ppm - p.shift_ppm))
            half_h = max(p.height / 2.0, spec[idx] * 0.1)
            left = idx
            for _ in range(max_pts):
                if left <= 0 or spec[left] < half_h: break
                left -= 1
            right = idx
            for _ in range(max_pts):
                if right >= len(spec) - 1 or spec[right] < half_h: break
                right += 1
            if right > left:
                p.area = abs(trapezoid(spec[left:right+1], ppm[left:right+1]))
                p.fwhm_hz = (right - left) * hz_per_pt

        total_area = sum(p.area for p in nmr_peaks) if nmr_peaks else 1.0

        # 4. Match Bruker peaks to nmr_match peaks
        match_tol = 0.02
        bruker_match = {}
        nmr_matched = set()
        for bi, bp in enumerate(bruker_peaks):
            best = None
            best_d = match_tol
            for ni, npk in enumerate(nmr_peaks):
                d = abs(bp.shift_ppm - npk.shift_ppm)
                if d < best_d:
                    best_d = d
                    best = ni
            bruker_match[bi] = best
            if best is not None:
                nmr_matched.add(best)

        # 5. Build final list from Bruker skeleton
        final: list[Peak] = []
        for bi, bp in enumerate(bruker_peaks):
            ni = bruker_match[bi]
            if ni is not None and 0.5 <= nmr_peaks[ni].fwhm_hz <= 25.0:
                npk = nmr_peaks[ni]
                pk = Peak(shift_ppm=bp.shift_ppm, height=npk.height,
                          area=npk.area, fwhm_hz=npk.fwhm_hz,
                          multiplicity=npk.multiplicity,
                          coupling_constants=npk.coupling_constants,
                          left_bound_ppm=npk.left_bound_ppm,
                          right_bound_ppm=npk.right_bound_ppm)
            else:
                pk = Peak(shift_ppm=bp.shift_ppm, height=bp.height)
                idx = np.argmin(np.abs(ppm - bp.shift_ppm))
                if pk.height <= 0:
                    pk.height = float(spec[idx])
                half_h = max(pk.height / 2.0, spec[idx] * 0.1)
                left = idx
                for _ in range(max_pts):
                    if left <= 0 or spec[left] < half_h: break
                    left -= 1
                right = idx
                for _ in range(max_pts):
                    if right >= len(spec) - 1 or spec[right] < half_h: break
                    right += 1
                if right > left:
                    pk.area = abs(trapezoid(spec[left:right+1], ppm[left:right+1]))
                    pk.fwhm_hz = (right - left) * hz_per_pt
            final.append(pk)

        # 6. Supplement: significant nmr_match peaks Bruker missed
        added = 0
        for ni, npk in enumerate(nmr_peaks):
            if ni in nmr_matched:
                continue
            rel = npk.area / total_area if total_area > 0 else 0
            if rel >= 0.005 and 0.5 <= npk.fwhm_hz <= 25.0:
                final.append(npk)
                added += 1

        final.sort(key=lambda p: p.shift_ppm, reverse=True)
        logger.info(f"Hybrid: {len(bruker_peaks)} Bruker skeleton + "
                     f"{added} additions = {len(final)} peaks")

        return FeatureVector(
            peaks=final, n_peaks=len(final),
            spectral_range=(final[-1].shift_ppm, final[0].shift_ppm),
            total_integral=sum(p.area for p in final),
            source_metadata=metadata,
        )

    # ── Standard mode (nmr_match only) ─────────────────────

    def _extract_standard(self, spec: np.ndarray, ppm: np.ndarray,
                           obs_freq: float, metadata: dict) -> FeatureVector:
        """Full nmr_match peak picking pipeline (no vendor data)."""
        pp_cfg = self.config.peak_picking
        peak_indices, peak_props = pick_peaks(spec, ppm, obs_freq, pp_cfg)

        if len(peak_indices) == 0:
            pp_relaxed = replace(pp_cfg,
                height_fraction=pp_cfg.height_fraction * 0.1,
                prominence_fraction=pp_cfg.prominence_fraction * 0.1)
            peak_indices, peak_props = pick_peaks(spec, ppm, obs_freq, pp_relaxed)

        if len(peak_indices) == 0:
            raise ExtractionError("No peaks detected in spectrum")

        areas, left_bounds, right_bounds, fwhm_vals = integrate_peaks(
            spec, ppm, peak_indices, self.config.integration)

        heights = peak_props.get("peak_heights", np.ones(len(peak_indices)))
        peaks = []
        for i in range(len(peak_indices)):
            pk = Peak(
                shift_ppm=float(ppm[peak_indices[i]]),
                height=float(heights[i]) if i < len(heights) else float(spec[peak_indices[i]]),
                area=areas[i] if i < len(areas) else 0.0,
                fwhm_hz=fwhm_vals[i] if i < len(fwhm_vals) else 0.0,
                left_bound_ppm=left_bounds[i] if i < len(left_bounds) else 0.0,
                right_bound_ppm=right_bounds[i] if i < len(right_bounds) else 0.0,
            )
            peaks.append(pk)

        peaks = analyze_multiplicity(peaks, spec, ppm, obs_freq,
                                     self.config.multiplicity)

        shifts = [p.shift_ppm for p in peaks]
        spectral_range = (min(shifts), max(shifts)) if shifts else (0, 0)

        fv = FeatureVector(
            peaks=peaks, n_peaks=len(peaks),
            spectral_range=spectral_range,
            total_integral=sum(p.area for p in peaks),
            source_metadata=metadata,
        )
        logger.info(f"Standard: {fv.n_peaks} peaks over "
                     f"{spectral_range[1]:.1f}-{spectral_range[0]:.1f} ppm")
        return fv
