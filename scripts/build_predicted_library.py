#!/usr/bin/env python
"""Build predicted 1H NMR spectral library from CAS numbers and names.

Pipeline:
  1. Read compounds from Excel/JSON
  2. For each compound, get SMILES from PubChem (by CAS, fallback to name)
  3. Predict 1H NMR peaks (empirical shift predictor)
  4. Synthesize full spectral curve (Lorentzian peak summation)
  5. Write JCAMP-DX file to standards/
  6. Build HDF5 library via LibraryBuilder
"""

import json
import os
import ssl
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional

import numpy as np

# Add project src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nmr_match.prediction.shift_predictor import ShiftPredictor, PredictedPeak
from nmr_match.prediction.spectrum_synth import SpectrumSynthesizer
from nmr_match.io.jcampdx_writer import write_jcampdx

# LLM predictor (optional — requires Anthropic SDK or OpenAI SDK + API key)
try:
    from nmr_match.prediction.llm_predictor import LLMPredictor
    HAS_LLM = True
except ImportError:
    HAS_LLM = False


# ---------------------------------------------------------------------------
# PubChem SMILES lookup
# ---------------------------------------------------------------------------

def _create_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx

_SSL_CTX = _create_ssl_context()


def fetch_smiles_from_cas(cas: str, timeout: int = 15) -> Optional[str]:
    """Query PubChem for SMILES using CAS number."""
    try:
        # Request IsomericSMILES to ensure SMILES field is returned
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/property/IsomericSMILES,CanonicalSMILES/JSON"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")
        resp = urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
        data = json.loads(resp.read())
        props = data["PropertyTable"]["Properties"][0]
        smiles = props.get("SMILES", "")
        if not smiles:
            smiles = props.get("CanonicalSMILES", "")
        if not smiles:
            smiles = props.get("IsomericSMILES", "")
        if smiles:
            return smiles
    except Exception:
        pass
    return None


def fetch_smiles_from_name(name: str, timeout: int = 15) -> Optional[str]:
    """Query PubChem for SMILES using English name."""
    import urllib.parse
    encoded = urllib.parse.quote(name)
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/property/IsomericSMILES,CanonicalSMILES/JSON"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")
        resp = urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
        data = json.loads(resp.read())
        props = data["PropertyTable"]["Properties"][0]
        smiles = props.get("SMILES", "")
        if not smiles:
            smiles = props.get("CanonicalSMILES", "")
        if not smiles:
            smiles = props.get("IsomericSMILES", "")
        if smiles:
            return smiles
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Spectrum generation
# ---------------------------------------------------------------------------

def generate_spectrum(
    peaks: list[PredictedPeak],
    obs_freq: float = 400.13,
    ppm_range: tuple = (14.0, -1.0),
    n_points: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic spectral curve from predicted peaks."""
    synth = SpectrumSynthesizer(obs_freq=obs_freq)
    peak_dicts = [p.to_dict() for p in peaks]
    return synth.synthesize(peak_dicts, ppm_range=ppm_range, n_points=n_points)


def write_standard(
    output_dir: Path,
    compound_name: str,
    peaks: list[PredictedPeak],
    ppm_scale: np.ndarray,
    spectrum: np.ndarray,
    obs_freq: float = 400.13,
    solvent: str = "CDCl3",
):
    """Write a JCAMP-DX file and metadata for a standard compound."""
    output_dir.mkdir(parents=True, exist_ok=True)

    jdx_path = output_dir / f"{compound_name}.jdx"
    title = compound_name

    write_jcampdx(
        str(jdx_path),
        spectrum,
        ppm_scale,
        title=title,
        obs_freq=obs_freq,
        solvent=solvent,
    )

    # Write peak summary for reference
    peaks_path = output_dir / f"{compound_name}_peaks.txt"
    with open(peaks_path, "w", encoding="utf-8") as f:
        f.write(f"Compound: {compound_name}\n")
        f.write(f"Solvent: {solvent}\n")
        f.write(f"Predicted peaks: {len(peaks)}\n")
        f.write(f"{'Shift':>8s}  {'Int':>5s}  {'Mult':6s}  {'J(Hz)':>12s}  Assignment\n")
        f.write("-" * 60 + "\n")
        for p in peaks:
            j_str = ", ".join(f"{j:.1f}" for j in p.j_coupling) if p.j_coupling else "-"
            f.write(f"{p.shift_ppm:8.3f}  {p.intensity:5.2f}  {p.multiplicity:6s}  {j_str:>12s}  {p.assignment}\n")

    return jdx_path


# ---------------------------------------------------------------------------
# Main batch pipeline
# ---------------------------------------------------------------------------

def build_predicted_library(
    compounds_json: Path,
    standards_dir: Path,
    library_path: Path,
    obs_freq: float = 400.13,
    solvent: str = "CDCl3",
    skip_existing: bool = True,
    dry_run: bool = False,
    predictor_type: str = "rdkit",
    api_key: str = "",
    claude_model: str = "",
    api_base_url: str = "",
) -> dict:
    """Main pipeline: predict spectra for all compounds and build library.

    Args:
        compounds_json: Path to compounds.json (from Excel parsing).
        standards_dir: Directory to write JDX files.
        library_path: Path to output HDF5 library file.
        obs_freq: NMR observation frequency in MHz.
        solvent: Default solvent for prediction.
        skip_existing: Skip compounds that already have JDX files.
        dry_run: If True, only predict and write JDX, don't build library.
        predictor_type: "rdkit" for empirical or "claude" for Claude API.
        api_key: Anthropic API key (required for predictor_type="claude").
        claude_model: Claude model ID to use.

    Returns:
        Dict with stats: total, ok, no_smiles, no_peaks, errors.
    """
    with open(compounds_json, "r", encoding="utf-8") as f:
        compounds = json.load(f)

    # Initialize predictor
    if predictor_type != "rdkit":
        if not HAS_LLM:
            print("ERROR: LLM predictor requires openai or anthropic SDK.")
            print("  For Claude:  pip install anthropic")
            print("  For others:  pip install openai")
            sys.exit(1)
        if not api_key:
            # Try to auto-detect from environment
            for env_var in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                          "ZHIPU_API_KEY", "MOONSHOT_API_KEY", "DASHSCOPE_API_KEY"]:
                api_key = os.environ.get(env_var, "")
                if api_key:
                    break
        if not api_key:
            print("ERROR: LLM predictor requires an API key.")
            print("  Set one of: ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPSEEK_API_KEY, etc.")
            print("  Or use --api-key to pass it directly.")
            sys.exit(1)
        predictor = LLMPredictor(
            provider=predictor_type,
            api_key=api_key,
            model=claude_model,
            base_url=api_base_url,
            obs_freq=obs_freq,
            solvent=solvent,
        )
        print(f"Using {predictor_type} API predictor (model: {predictor.model}, solvent: {solvent})")
    else:
        predictor = ShiftPredictor(obs_freq=obs_freq)
        print(f"Using RDKit empirical predictor (solvent: {solvent})")

    stats = {"total": len(compounds), "ok": 0, "no_smiles": 0,
             "no_peaks": 0, "errors": 0, "details": []}

    standards_dir.mkdir(parents=True, exist_ok=True)

    for i, comp in enumerate(compounds):
        en_name = comp["en"]
        cn_name = comp["cn"]
        cas_list = comp["cas"]
        cas = cas_list[0] if cas_list else ""

        # Build compound identifier
        safe_en = en_name.replace("/", "-").replace("\\", "-").replace(":", "-")
        safe_cn = cn_name.replace("/", "-").replace("\\", "-").replace(":", "-")
        dir_name = f"{cas}_{safe_en}" if cas else safe_en
        # Sanitize for filesystem
        dir_name = dir_name.replace(" ", "_").replace("*", "").strip("_")

        entry_dir = standards_dir / dir_name

        print(f"\n[{i+1}/{len(compounds)}] {cn_name} / {en_name}" + (f" (CAS {cas})" if cas else ""))

        # Check if already exists
        jdx_file = entry_dir / f"{dir_name}.jdx"
        if skip_existing and jdx_file.exists():
            print(f"  SKIP: already exists")
            stats["ok"] += 1
            stats["details"].append({
                "cn": cn_name, "en": en_name, "cas": cas,
                "status": "skipped", "peaks": 0,
            })
            continue

        # Get SMILES
        smiles = None
        if cas:
            smiles = fetch_smiles_from_cas(cas)
            if smiles:
                print(f"  SMILES (via CAS): {smiles[:80]}...")
        if not smiles:
            smiles = fetch_smiles_from_name(en_name)
            if smiles:
                print(f"  SMILES (via name): {smiles[:80]}...")
        if not smiles:
            print(f"  NO SMILES FOUND")
            stats["no_smiles"] += 1
            stats["details"].append({
                "cn": cn_name, "en": en_name, "cas": cas,
                "status": "no_smiles", "peaks": 0,
            })
            continue

        # Predict NMR
        try:
            peaks = predictor.predict(smiles)
        except Exception as e:
            print(f"  ERROR predicting: {e}")
            stats["errors"] += 1
            stats["details"].append({
                "cn": cn_name, "en": en_name, "cas": cas,
                "status": "error", "error": str(e), "peaks": 0,
            })
            continue

        if not peaks:
            print(f"  NO peaks predicted")
            stats["no_peaks"] += 1
            stats["details"].append({
                "cn": cn_name, "en": en_name, "cas": cas,
                "status": "no_peaks", "peaks": 0,
            })
            continue

        print(f"  Predicted {len(peaks)} peaks:")
        for p in peaks:
            j_s = ", ".join(f"{j:.1f}" for j in p.j_coupling) if p.j_coupling else "-"
            print(f"    {p.shift_ppm:7.2f} ppm  I={p.intensity:.2f}  {p.multiplicity:6s}  J={j_s}")

        # Generate spectrum
        ppm_scale, spectrum = generate_spectrum(peaks, obs_freq=obs_freq)

        # Full compound info for display
        full_name = f"{cn_name} | {en_name}" + (f" | CAS {cas}" if cas else "")

        if not dry_run:
            write_standard(entry_dir, dir_name, peaks, ppm_scale, spectrum,
                          obs_freq=obs_freq, solvent=solvent)

            # Write metadata for library builder
            meta_path = entry_dir / "metadata.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({
                    "cn_name": cn_name,
                    "en_name": en_name,
                    "cas": cas,
                    "display_name": full_name,
                    "smiles": smiles,
                    "n_peaks": len(peaks),
                    "solvent": solvent,
                }, f, ensure_ascii=False, indent=2)

        stats["ok"] += 1
        stats["details"].append({
            "cn": cn_name, "en": en_name, "cas": cas,
            "status": "ok", "peaks": len(peaks),
        })

        # Rate limit for PubChem API
        time.sleep(0.3)

    print(f"\n{'='*60}")
    print(f"Summary: {stats['ok']} OK, {stats['no_smiles']} no SMILES, "
          f"{stats['no_peaks']} no peaks, {stats['errors']} errors")

    if not dry_run and stats["ok"] > 0:
        print(f"\nJDX files written to: {standards_dir}")
        print(f"To build the HDF5 library, run:")
        print(f"  python -m nmr_match library build -s {standards_dir} -o {library_path}")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build predicted NMR spectral library")
    ap.add_argument("--compounds", default="compounds.json",
                    help="Path to compounds JSON (default: compounds.json)")
    ap.add_argument("--standards-dir", default="data/standards_predicted",
                    help="Output directory for JDX files (default: data/standards_predicted)")
    ap.add_argument("--library", default="data/library/predicted_standards.h5",
                    help="Output HDF5 library path (default: data/library/predicted_standards.h5)")
    ap.add_argument("--freq", type=float, default=400.13,
                    help="Observation frequency in MHz (default: 400.13)")
    ap.add_argument("--solvent", default="CDCl3",
                    help="Default solvent for prediction (default: CDCl3)")
    ap.add_argument("--no-skip", action="store_true",
                    help="Don't skip existing entries")
    ap.add_argument("--dry-run", action="store_true",
                    help="Only predict, don't write files or build library")
    ap.add_argument("--predictor", choices=["rdkit", "claude", "openai", "deepseek",
                                             "zhipu", "moonshot", "qwen", "custom"],
                    default="rdkit",
                    help="rdkit, claude, openai, deepseek, zhipu, moonshot, qwen, custom")
    ap.add_argument("--api-key", default="",
                    help="API key (or set provider-specific env var)")
    ap.add_argument("--claude-model", default="",
                    help="Model name override (uses provider default if empty)")
    ap.add_argument("--api-base-url", default="",
                    help="Custom base URL for OpenAI-compatible endpoints")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    compounds_json = project_root / args.compounds
    standards_dir = project_root / args.standards_dir
    library_path = project_root / args.library

    if not compounds_json.exists():
        print(f"ERROR: compounds file not found: {compounds_json}")
        sys.exit(1)

    library_path.parent.mkdir(parents=True, exist_ok=True)

    stats = build_predicted_library(
        compounds_json=compounds_json,
        standards_dir=standards_dir,
        library_path=library_path,
        obs_freq=args.freq,
        solvent=args.solvent,
        skip_existing=not args.no_skip,
        dry_run=args.dry_run,
        predictor_type=args.predictor,
        api_key=args.api_key,
        claude_model=args.claude_model,
        api_base_url=args.api_base_url,
    )

    # Save detailed results
    stats_path = project_root / "data" / "prediction_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed results saved to {stats_path}")
