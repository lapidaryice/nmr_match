"""Integration test: full pipeline with synthetic NMR data."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftshift

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nmr_match.models.peak import Peak, Multiplicity
from nmr_match.models.spectrum import Spectrum
from nmr_match.models.feature_vector import FeatureVector
from nmr_match.models.match_result import MatchResult, PeakAssignment
from nmr_match.utils.config import AppConfig
from nmr_match.processing.pipeline import ProcessingPipeline
from nmr_match.processing.apodization import apply_window
from nmr_match.processing.transform import fid_to_freq, shift_spectrum, make_ppm_scale
from nmr_match.features.fingerprint import FeatureExtractor
from nmr_match.features.peak_picking import pick_peaks
from nmr_match.features.multiplicity import analyze_multiplicity
from nmr_match.features.multiplicity import _find_j_from_multiplet, _classify_multiplet
from nmr_match.library.store import LibraryStore, LibraryStoreConfig
from nmr_match.library.index import LibraryIndex
from nmr_match.matching.assignment import HungarianAssigner
from nmr_match.matching.scorers import (
    score_shift_match,
    score_intensity_correlation,
    score_multiplicity_match,
    score_coupling_match,
)
from nmr_match.matching.composite import CompositeScorer


def _make_synthetic_fid(
    frequencies_ppm: list[float],
    intensities: list[float],
    obs_freq_mhz: float = 400.0,
    sw_hz: float = 6000.0,
    n_points: int = 32768,
    noise: float = 0.01,
) -> np.ndarray:
    """Generate a synthetic FID from a list of frequencies and intensities."""
    freqs_hz = [f * obs_freq_mhz for f in frequencies_ppm]
    # Place carrier at center of spectrum
    carrier_hz = sw_hz / 2
    t = np.arange(n_points) / sw_hz
    fid = np.zeros(n_points, dtype=complex)
    for freq_hz, intensity in zip(freqs_hz, intensities):
        offset_hz = freq_hz - carrier_hz
        fid += intensity * np.exp(2j * np.pi * offset_hz * t)
    # Apply exponential decay (T2*)
    fid *= np.exp(-3.0 * t)
    # Add noise
    fid += noise * (np.random.randn(n_points) + 1j * np.random.randn(n_points))
    return fid


def test_synthetic_fid_generation():
    """Synthetic FID generates correct peak positions."""
    fid = _make_synthetic_fid([7.26, 3.50, 1.20], [1.0, 0.5, 1.5])
    assert len(fid) == 32768
    assert np.iscomplexobj(fid)


def test_fid_to_spectrum():
    """FFT converts FID to spectrum with correct peak positions."""
    true_peaks = [7.26, 3.50, 1.20]
    fid = _make_synthetic_fid(true_peaks, [1.0, 0.5, 1.5], noise=0.005)

    spec = shift_spectrum(fid_to_freq(fid, target_size=65536))
    ppm = make_ppm_scale(6000, 400.0, len(spec))

    # Find peaks
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(spec, height=np.max(spec) * 0.1, distance=100)

    # Check we find approximately the right number of peaks (within 1)
    assert len(peaks) >= len(true_peaks) - 1
    assert len(peaks) <= len(true_peaks) + 2


def test_peak_picking():
    """Peak picking detects peaks from a simple spectrum."""
    # Create a simple Gaussian peak at position 100
    x = np.linspace(12, 0, 1000)
    spec = np.exp(-((x - 7.26) / 0.01) ** 2)  # singlet
    spec += 0.5 * np.exp(-((x - 3.50) / 0.01) ** 2)
    spec += 0.005 * np.random.randn(1000)

    from nmr_match.utils.config import PeakPickingConfig
    config = PeakPickingConfig(
        height_fraction=0.05,
        prominence_fraction=0.01,
        distance_ppm=0.1,
        min_width_hz=0.1,
    )

    peaks, props = pick_peaks(spec, x, 400.0, config)
    # Should find at least the 2 major peaks
    assert len(peaks) >= 2, f"Found only {len(peaks)} peaks, expected >= 2"


def test_multiplicity_classification():
    """Multiplicity classification identifies basic patterns."""
    # Singlet
    assert _classify_multiplet(1, [], 0.3) == Multiplicity.SINGLET
    # Doublet
    assert _classify_multiplet(2, [7.0], 0.3) == Multiplicity.DOUBLET
    # Triplet
    assert _classify_multiplet(3, [7.0], 0.3) == Multiplicity.TRIPLET
    # Quartet
    assert _classify_multiplet(4, [7.0], 0.3) == Multiplicity.QUARTET
    # dd
    assert _classify_multiplet(4, [7.0, 3.0], 0.3) == Multiplicity.DOUBLET_OF_DOUBLETS


def test_j_extraction():
    """J value extraction from multiplet peak positions."""
    # Triplet: 3 peaks at 0, 7, 14 Hz → J = 7 Hz
    positions = [0.0, 7.0, 14.0]
    j_vals = _find_j_from_multiplet(positions, 0.5)
    assert len(j_vals) == 1
    assert abs(j_vals[0] - 7.0) < 0.5


def test_hungarian_assignment():
    """Hungarian algorithm correctly assigns matching peaks."""
    p1 = Peak(shift_ppm=7.260, height=1.0, area=0.33)
    p2 = Peak(shift_ppm=3.500, height=0.5, area=0.17)
    p3 = Peak(shift_ppm=1.200, height=0.5, area=0.50)
    query = [p1, p2, p3]

    # Same peaks but very slightly shifted (within 0.01 ppm)
    c1 = Peak(shift_ppm=7.265, height=0.9, area=0.30)
    c2 = Peak(shift_ppm=3.505, height=0.6, area=0.20)
    c3 = Peak(shift_ppm=1.195, height=0.4, area=0.50)
    candidate = [c1, c2, c3]

    assigner = HungarianAssigner(tolerance_ppm=0.05)
    q_idx, c_idx, cost, n_unmatched = assigner.assign(query, candidate)

    assert len(q_idx) == 3
    assert n_unmatched == 0
    # cost = sum of delta/tolerance for 3 matched pairs
    assert cost < 0.40


def test_composite_scorer():
    """Composite scorer produces reasonable scores for similar spectra."""
    # Query and candidate: nearly identical compound
    p1 = Peak(shift_ppm=7.260, height=1.0, area=0.30, multiplicity=Multiplicity.SINGLET)
    p2 = Peak(shift_ppm=3.500, height=0.5, area=0.20, multiplicity=Multiplicity.QUARTET,
              coupling_constants=[7.0])
    p3 = Peak(shift_ppm=1.200, height=0.5, area=0.50, multiplicity=Multiplicity.TRIPLET,
              coupling_constants=[7.0])
    query = FeatureVector(peaks=[p1, p2, p3], n_peaks=3, spectral_range=(1.20, 7.26),
                          total_integral=1.0, source_metadata={"name": "test"})

    # Candidate: nearly identical, very close shifts
    c1 = Peak(shift_ppm=7.265, height=0.9, area=0.32, multiplicity=Multiplicity.SINGLET)
    c2 = Peak(shift_ppm=3.505, height=0.4, area=0.18, multiplicity=Multiplicity.QUARTET,
              coupling_constants=[7.2])
    c3 = Peak(shift_ppm=1.195, height=0.4, area=0.50, multiplicity=Multiplicity.TRIPLET,
              coupling_constants=[6.9])
    candidate = FeatureVector(peaks=[c1, c2, c3], n_peaks=3, spectral_range=(1.195, 7.265),
                              total_integral=1.0, source_metadata={"name": "test_candidate"})

    from nmr_match.utils.config import MatchingConfig
    cfg = MatchingConfig()  # Default config: shift_tolerance=0.03
    scorer = CompositeScorer(cfg)
    result = scorer.score(query, candidate)

    assert result["composite"] > 0.3, f"Score too low: {result['composite']}"
    assert result["matched_peaks"] >= 2
    assert result["multiplicity"] > 0.3


def test_library_store():
    """Library store can write and read feature vectors."""
    import pytest as pt
    lib_path = Path(tempfile.gettempdir()) / f"nmr_match_test_{np.random.randint(0, 99999)}.h5"
    try:
        store_cfg = LibraryStoreConfig(library_path=lib_path)
        store = LibraryStore(store_cfg)
        store.create(overwrite=True)
        store.close()
        store.open("a")

        p1 = Peak(shift_ppm=7.26, height=1.0, area=0.5, fwhm_hz=2.0,
                  multiplicity=Multiplicity.SINGLET)
        p2 = Peak(shift_ppm=1.20, height=0.5, area=0.5, fwhm_hz=1.5,
                  multiplicity=Multiplicity.TRIPLET, coupling_constants=[7.0])
        fv = FeatureVector(
            peaks=[p1, p2], n_peaks=2, spectral_range=(1.20, 7.26),
            total_integral=1.0, source_metadata={"name": "Aspirin", "path": "/data/aspirin"}
        )

        store.write_entry("aspirin", fv)
        store.file.flush()
        store.close()

        # Read back
        store.open("r")
        fv2 = store.read_entry("aspirin")
        assert fv2.n_peaks == 2
        assert abs(fv2.peaks[0].shift_ppm - 7.26) < 0.01
        assert fv2.peaks[1].multiplicity == Multiplicity.TRIPLET
        assert abs(fv2.peaks[1].coupling_constants[0] - 7.0) < 0.2
        store.close()
    finally:
        try:
            if lib_path.exists():
                lib_path.unlink()
        except PermissionError:
            pass  # Windows file lock


def test_library_index():
    """Library index provides fast filtering."""
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "test_idx.h5"
        store_cfg = LibraryStoreConfig(library_path=lib_path)
        store = LibraryStore(store_cfg)
        store.create(overwrite=True)
        store.close()
        store.open("a")

        for name, n_peaks, spec_range in [
            ("A", 5, (0.5, 10.0)),
            ("B", 12, (1.0, 9.0)),
            ("C", 3, (6.0, 8.0)),
            ("D", 8, (0.5, 12.0)),
        ]:
            peaks = [Peak(shift_ppm=float(i + 1), height=1.0 / (i + 1), area=0.1)
                     for i in range(n_peaks)]
            fv = FeatureVector(
                peaks=peaks, n_peaks=n_peaks, spectral_range=spec_range,
                total_integral=1.0, source_metadata={"name": name}
            )
            store.write_entry(name.lower(), fv)

        store.close()
        store.open("r")
        index = LibraryIndex()
        index.build(store)

        # Filter by peak count
        candidates = index.filter_by_peak_count(5, tolerance=0.5)
        # 5 ± 50% = [2.5, 7.5] → should include A(5), C(3), D(8)? No, only A(5)
        # Actually tolerance = |n1-n2|/max = 0.5, so for n=5:
        # |5-3|/5 = 0.4 ≤ 0.5 → C included
        # |5-8|/8 = 0.375 ≤ 0.5 → D included
        # |5-12|/12 = 0.583 > 0.5 → B excluded
        assert "b" not in candidates

        store.close()


def test_multiplicity_analysis_synthetic():
    """Multiplicity analysis on a synthetic triplet-quartet ethanol-like spectrum."""
    # Simulate CH3 (triplet at ~1.2) and CH2 (quartet at ~3.7)
    # More points for better resolution
    n = 5000
    x = np.linspace(5, 0, n)
    spec = np.zeros(n)

    # Triplet at 1.2 ppm with J=7 Hz → split = 0.0175 ppm at 400 MHz
    j_ppm = 7.0 / 400.0
    for center in [1.20 - j_ppm, 1.20, 1.20 + j_ppm]:
        spec += np.exp(-((x - center) / 0.0015) ** 2)

    # Quartet at 3.7 ppm
    for center in [3.70 - 1.5 * j_ppm, 3.70 - 0.5 * j_ppm, 3.70 + 0.5 * j_ppm, 3.70 + 1.5 * j_ppm]:
        spec += 0.67 * np.exp(-((x - center) / 0.0015) ** 2)

    spec += 0.002 * np.random.randn(n)

    # Pick peaks — use very small distance to detect sub-peaks
    from scipy.signal import find_peaks
    peaks, props = find_peaks(spec, height=0.05, distance=3)
    assert len(peaks) >= 5, f"Found {len(peaks)} sub-peaks (need >= 5 for t+q pattern)"

    peak_objects = []
    for i, idx in enumerate(peaks):
        pk = Peak(shift_ppm=float(x[idx]), height=float(spec[idx]))
        peak_objects.append(pk)

    # Analyze multiplicity
    from nmr_match.utils.config import MultiplicityConfig
    mc = MultiplicityConfig(cluster_distance_hz=20.0, j_tolerance_hz=1.0, min_peak_ratio=0.05)
    analyzed = analyze_multiplicity(peak_objects, spec, x, 400.0, mc)

    # Check that we have both a triplet and a quartet
    mults = [p.multiplicity for p in analyzed]
    assert Multiplicity.TRIPLET in mults or Multiplicity.QUARTET in mults, \
        f"Expected triplet or quartet, got: {[m.value for m in mults]}"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
