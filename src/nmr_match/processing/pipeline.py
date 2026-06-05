"""Processing pipeline orchestrator — TopSpin-quality NMR processing."""

import logging

import numpy as np

from ..models.spectrum import Spectrum
from ..utils.config import ProcessingConfig
from .apodization import apply_window
from .transform import fid_to_freq, shift_spectrum, make_ppm_scale
from .phase import correct_phase
from .baseline import correct_baseline
from .referencing import reference_spectrum

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """Orchestrates the full NMR processing chain.

    For raw FID data, the pipeline follows TopSpin's processing order:
      apodize → ZF + FFT → phase correct → fftshift → baseline → reference

    For vendor-processed data (is_processed=True), this step is skipped.
    """

    def __init__(self, config: ProcessingConfig, solvent_shifts: dict | None = None):
        self.config = config
        self.solvent_shifts = solvent_shifts or {}

    def process(self, spectrum: Spectrum) -> Spectrum:
        obs_freq = spectrum.params.get("obs_freq_mhz", 400.0)

        if spectrum.is_processed:
            # Vendor data is already FT'd + phased. Still apply baseline
            # correction and referencing so results match raw-FID processing.
            logger.debug("Vendor-processed spectrum: baseline + reference only")
            processed = correct_baseline(
                spectrum.processed_data, self.config.baseline
            )
            ppm_scale = spectrum.ppm_scale
            if ppm_scale is None:
                sw_hz = spectrum.params.get("sw_hz", 1.0)
                ppm_scale = make_ppm_scale(sw_hz, obs_freq, len(processed))
        else:
            logger.debug("Starting processing pipeline (raw FID)")

            # 1. Apodization
            sw_hz = spectrum.params.get("sw_hz", 1.0)
            fid = apply_window(spectrum.fid, self.config.window, sw_hz)
            logger.debug(f"Window: {self.config.window.function}")

            # 2. Zero-fill + FFT
            spec_complex = fid_to_freq(fid, self.config.zero_fill)
            logger.debug(f"FFT done, size={len(spec_complex)}")

            # 3. Phase correction
            processed = correct_phase(spec_complex, self.config.phase)
            logger.debug(f"Phase: {self.config.phase.method}")

            # 4. fftshift
            processed = shift_spectrum(processed)

            # 5. Baseline correction
            processed = correct_baseline(processed, self.config.baseline)
            logger.debug(f"Baseline: {self.config.baseline.method}")

            # 6. Generate ppm scale
            ppm_scale = make_ppm_scale(sw_hz, obs_freq, len(processed))

        # ── Common post-processing (both paths) ──

        # 7. Chemical shift referencing
        # Only apply solvent-based referencing when we know the solvent.
        # Using the wrong reference peak (e.g. CDCl3 on a DMSO spectrum)
        # shifts the ppm axis and breaks cross-format matching.
        ref_config = self.config.referencing
        actual_solvent = spectrum.params.get("solvent", "")
        known_solvent = actual_solvent and actual_solvent in self.solvent_shifts
        if known_solvent:
            ref_config = type(ref_config)(
                method=ref_config.method,
                solvent=actual_solvent,
                tms_search_window_ppm=ref_config.tms_search_window_ppm,
                manual_shift_ppm=ref_config.manual_shift_ppm,
            )
            processed, ppm_scale = reference_spectrum(
                processed, ppm_scale, obs_freq, ref_config, self.solvent_shifts
            )
            logger.debug(f"Reference: {ref_config.method} ({ref_config.solvent})")
        else:
            logger.debug(f"Reference: skipped (unknown solvent: \"{actual_solvent}\")")

        spectrum.processed_data = processed
        spectrum.ppm_scale = ppm_scale
        logger.info("Processing pipeline complete")
        return spectrum
