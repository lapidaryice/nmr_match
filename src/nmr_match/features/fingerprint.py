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

        When Bruker pre-picked peaks are available, a hybrid approach is used:
          - Bruker peak positions form the skeleton (trusted, clean)
          - nmr_match refines FWHM, area, multiplicity, and J-coupling
          - Significant nmr_match peaks missed by Bruker are added
          - Noise peaks are filtered out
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

        # 0. Hybrid mode: Bruker skeleton + nmr_match enhancement
        if pre_picked:
            return self._extract_hybrid(pre_picked, spec, ppm, obs_freq,
                                        spectrum.metadata)

    def _extract_hybrid(self, bruker_peaks: list[Peak], spec: np.ndarray,
                         ppm: np.ndarray, obs_freq: float,
                         metadata: dict) -> FeatureVector:
        """Hybrid extraction: Bruker skeleton + nmr_match analysis.

        1. Run nmr_match peak picking on the full spectrum
        2. Run multiplicity analysis on nmr_match peaks
        3. Match Bruker peaks to nmr_match peaks by proximity
        4. For matched peaks: use Bruker position, nmr_match FWHM/area/mult/J
        5. Add significant nmr_match peaks that Bruker missed
        """
        from scipy.integrate import trapezoid
        hz_per_pt = abs(ppm[1] - ppm[0]) * obs_freq

        # Step 1: Run nmr_match peak picking
        pp_cfg = self.config.peak_picking
        nmr_indices, nmr_props = pick_peaks(spec, ppm, obs_freq, pp_cfg)
        if len(nmr_indices) == 0:
            # Relax threshold and retry
            pp_relaxed = replace(pp_cfg,
                height_fraction=pp_cfg.height_fraction * 0.1,
                prominence_fraction=pp_cfg.prominence_fraction * 0.1)
            nmr_indices, nmr_props = pick_peaks(spec, ppm, obs_freq, pp_relaxed)

        # Build nmr_match Peak objects
        nmr_peaks: list[Peak] = []
        for i, idx in enumerate(nmr_indices):
            pk = Peak(
                shift_ppm=float(ppm[idx]),
                height=float(nmr_props["peak_heights"][i]) if i < len(nmr_props.get("peak_heights", [])) else float(spec[idx]),
            )
            nmr_peaks.append(pk)

        # Step 2: Run multiplicity analysis on nmr_match peaks
        nmr_peaks = analyze_multiplicity(
            nmr_peaks, spec, ppm, obs_freq, self.config.multiplicity
        )

        # Integrate nmr peaks for area
        max_search_pts = int(50.0 / hz_per_pt)
        for p in nmr_peaks:
            idx = np.argmin(np.abs(ppm - p.shift_ppm))
            half_h = max(p.height / 2.0, spec[idx] * 0.1)
            left, right = idx, idx
            for _ in range(max_search_pts):
                if left <= 0 or spec[left] < half_h: break
                left -= 1
            for _ in range(max_search_pts):
                if right >= len(spec) - 1 or spec[right] < half_h: break
                right += 1
            if right > left:
                p.area = abs(trapezoid(spec[left:right+1], ppm[left:right+1]))
                p.fwhm_hz = (right - left) * hz_per_pt
                p.left_bound_ppm = ppm[left]
                p.right_bound_ppm = ppm[right]

        # Step 3: Match Bruker peaks to nmr_match peaks
        match_tol_ppm = 0.02  # 20 ppb tolerance
        bruker_matched_to: dict[int, int | None] = {}  # bruker_idx -> nmr_idx
        nmr_matched: set[int] = set()

        for bi, bp in enumerate(bruker_peaks):
            best_idx = None
            best_dist = match_tol_ppm
            for ni, npk in enumerate(nmr_peaks):
                dist = abs(bp.shift_ppm - npk.shift_ppm)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = ni
            bruker_matched_to[bi] = best_idx
            if best_idx is not None:
                nmr_matched.add(best_idx)

        # Step 4: Build final peak list
        final_peaks: list[Peak] = []
        total_area = sum(p.area for p in nmr_peaks) if nmr_peaks else 1.0

        for bi, bp in enumerate(bruker_peaks):
            ni = bruker_matched_to[bi]
            if ni is not None and 0.5 <= nmr_peaks[ni].fwhm_hz <= 25.0:
                # Bruker position + nmr_match analysis (FWHM is reasonable)
                npk = nmr_peaks[ni]
                pk = Peak(
                    shift_ppm=bp.shift_ppm,
                    height=npk.height,
                    area=npk.area,
                    fwhm_hz=npk.fwhm_hz,
                    multiplicity=npk.multiplicity,
                    coupling_constants=npk.coupling_constants,
                    left_bound_ppm=npk.left_bound_ppm,
                    right_bound_ppm=npk.right_bound_ppm,
                )
            else:
                # Bruker peak with no good nmr_match — basic integration
                pk = Peak(shift_ppm=bp.shift_ppm, height=bp.height)
                idx = np.argmin(np.abs(ppm - bp.shift_ppm))
                if pk.height <= 0:
                    pk.height = float(spec[idx])
                half_h = max(pk.height / 2.0, spec[idx] * 0.1)
                left, right = idx, idx
                for _ in range(max_search_pts):
                    if left <= 0 or spec[left] < half_h: break
                    left -= 1
                for _ in range(max_search_pts):
                    if right >= len(spec) - 1 or spec[right] < half_h: break
                    right += 1
                if right > left:
                    pk.area = abs(trapezoid(spec[left:right+1], ppm[left:right+1]))
                    pk.fwhm_hz = (right - left) * hz_per_pt
            final_peaks.append(pk)

        # Step 5: Add significant nmr_match peaks Bruker missed
        # Only keep peaks that look like real NMR signals:
        #   - Relative area >= 0.5%
        #   - FWHM between 0.5 and 25 Hz (reject noise spikes and baseline humps)
        min_rel_area = 0.005
        min_fwhm_hz = 0.5
        max_fwhm_hz = 25.0
        added = 0
        for ni, npk in enumerate(nmr_peaks):
            if ni in nmr_matched:
                continue
            rel_area = npk.area / total_area if total_area > 0 else 0
            fwhm_ok = min_fwhm_hz <= npk.fwhm_hz <= max_fwhm_hz
            if rel_area >= min_rel_area and fwhm_ok:
                final_peaks.append(npk)
                added += 1
            else:
                logger.debug(f"Filtered addition at {npk.shift_ppm:.4f}: "
                            f"area={rel_area:.3%}, FWHM={npk.fwhm_hz:.1f}")

        # Sort by shift (high to low ppm)
        final_peaks.sort(key=lambda p: p.shift_ppm, reverse=True)

        logger.info(f"Hybrid: {len(bruker_peaks)} Bruker skeleton + "
                     f"{added} nmr_match additions = {len(final_peaks)} peaks")

        return FeatureVector(
            peaks=final_peaks,
            n_peaks=len(final_peaks),
            spectral_range=(final_peaks[-1].shift_ppm, final_peaks[0].shift_ppm),
            total_integral=sum(p.area for p in final_peaks),
            source_metadata=metadata,
        )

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
