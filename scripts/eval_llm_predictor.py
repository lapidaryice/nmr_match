#!/usr/bin/env python
"""Evaluate LLM NMR prediction accuracy against experimental data.

Compares LLM-predicted 1H shifts against real experimental peaks
extracted from the standards library. Reports MAE, RMSE, and
per-compound breakdown.

Usage:
  python scripts/eval_llm_predictor.py --provider deepseek
  python scripts/eval_llm_predictor.py --provider claude --n 10
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nmr_match.library.store import LibraryStore, LibraryStoreConfig
from nmr_match.prediction.llm_predictor import LLMPredictor
from nmr_match.prediction.shift_predictor import ShiftPredictor


def load_experimental_data(library_path: Path, n_compounds: int = 5) -> list[dict]:
    """Load experimental peak data from the existing standards library."""
    store = LibraryStore(LibraryStoreConfig(library_path=library_path))
    store.open("r")
    metadata = store.read_all_metadata()

    # Prefer compounds with metadata (SMILES, names)
    compounds = []
    for m in metadata:
        fv = store.read_entry(m["entry_id"])
        if fv and fv.n_peaks >= 5:
            compounds.append({
                "entry_id": m["entry_id"],
                "name": m.get("name", m["entry_id"]),
                "n_peaks": fv.n_peaks,
                "peaks": [(p.shift_ppm, p.multiplicity.value if hasattr(p.multiplicity, 'value') else str(p.multiplicity))
                         for p in fv.peaks],
            })

    store.close()

    # Shuffle and pick N
    rng = np.random.RandomState(42)
    rng.shuffle(compounds)
    compounds = compounds[:n_compounds]

    print(f"Loaded {len(compounds)} compounds from library "
          f"({sum(c['n_peaks'] for c in compounds)} total peaks)")
    return compounds


def match_peaks(pred_shifts: list[float], exp_shifts: list[float],
                tolerance: float = 0.5) -> tuple[list, list, list]:
    """Hungarian-assign predicted shifts to experimental shifts.

    Returns: (matched_deltas, unmatched_pred, unmatched_exp)
    """
    n_pred = len(pred_shifts)
    n_exp = len(exp_shifts)

    if n_pred == 0 or n_exp == 0:
        return [], list(pred_shifts), list(exp_shifts)

    # Build cost matrix
    cost = np.zeros((max(n_pred, n_exp), max(n_pred, n_exp)))
    for i in range(n_pred):
        for j in range(n_exp):
            delta = abs(pred_shifts[i] - exp_shifts[j])
            cost[i, j] = delta if delta < tolerance else 1e6

    if n_pred < n_exp:
        cost[n_pred:, :] = tolerance
    elif n_exp < n_pred:
        cost[:, n_exp:] = tolerance

    row_ind, col_ind = linear_sum_assignment(cost)

    matched = []
    unmatched_pred = []
    unmatched_exp = []

    for i, j in zip(row_ind, col_ind):
        if i < n_pred and j < n_exp:
            delta = abs(pred_shifts[i] - exp_shifts[j])
            if delta < tolerance:
                matched.append((pred_shifts[i], exp_shifts[j], delta))
            else:
                unmatched_pred.append(pred_shifts[i])
        elif i < n_pred:
            unmatched_pred.append(pred_shifts[i])

    for j in range(n_exp):
        if j not in col_ind[:len(row_ind)]:
            unmatched_exp.append(exp_shifts[j])

    return matched, unmatched_pred, unmatched_exp


def evaluate_predictor(
    predictor,
    compounds: list[dict],
    predictor_name: str,
    tolerance: float = 0.5,
) -> dict:
    """Run evaluation: predict each compound, compare to experiment."""
    all_deltas = []
    all_matched = 0
    all_predicted = 0
    all_experimental = 0
    per_compound = []

    for i, comp in enumerate(compounds):
        # Get SMILES from metadata in the library
        # For compounds without SMILES, skip
        name = comp["name"]
        exp_shifts = [p[0] for p in comp["peaks"]]

        # We need SMILES to predict. Try to extract from name or use PubChem
        smiles = _get_smiles_for_compound(comp)
        if not smiles:
            print(f"  [{i+1}/{len(compounds)}] {name[:60]}: SKIP (no SMILES)")
            continue

        try:
            peaks = predictor.predict(smiles)
        except Exception as e:
            print(f"  [{i+1}/{len(compounds)}] {name[:60]}: ERROR ({e})")
            continue

        pred_shifts = [p.shift_ppm for p in peaks]

        matched, unmatched_p, unmatched_e = match_peaks(
            pred_shifts, exp_shifts, tolerance
        )

        deltas = [d for _, _, d in matched]
        if deltas:
            mae = np.mean(deltas)
            rmse = np.sqrt(np.mean(np.array(deltas) ** 2))
        else:
            mae = rmse = float("nan")

        all_deltas.extend(deltas)
        all_matched += len(matched)
        all_predicted += len(pred_shifts)
        all_experimental += len(exp_shifts)

        coverage = len(matched) / max(len(exp_shifts), 1) * 100

        print(f"  [{i+1}/{len(compounds)}] {name[:55]:55s}  "
              f"matched={len(matched):2d}/{len(exp_shifts):2d}  "
              f"MAE={mae:.4f}  RMSE={rmse:.4f}  "
              f"coverage={coverage:.0f}%")

        per_compound.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "matched": len(matched),
            "total_exp": len(exp_shifts),
            "unmatched_pred": len(unmatched_p),
            "unmatched_exp": len(unmatched_e),
        })

        time.sleep(0.5)  # Rate limit

    overall_mae = np.mean(all_deltas) if all_deltas else float("nan")
    overall_rmse = np.sqrt(np.mean(np.array(all_deltas) ** 2)) if all_deltas else float("nan")
    coverage = all_matched / max(all_experimental, 1) * 100

    print(f"\n{'='*60}")
    print(f"{predictor_name} Results ({len(compounds)} compounds):")
    print(f"  Overall MAE:      {overall_mae:.4f} ppm")
    print(f"  Overall RMSE:     {overall_rmse:.4f} ppm")
    print(f"  Coverage:         {coverage:.1f}% ({all_matched}/{all_experimental} peaks)")
    print(f"  Tolerance window: ±{tolerance:.2f} ppm")

    return {
        "predictor": predictor_name,
        "mae": overall_mae,
        "rmse": overall_rmse,
        "matched": all_matched,
        "total": all_experimental,
        "coverage_pct": coverage,
        "per_compound": per_compound,
    }


def _get_smiles_for_compound(comp: dict) -> str | None:
    """Try to get SMILES for a compound from its library metadata."""
    # The library stores metadata including SMILES if it was predicted
    # For experimental compounds, we need to look up by name/CAS

    # Try to extract CAS from the name
    name = comp["name"]
    import re
    cas_match = re.search(r"CAS\s*(\d+[\-]\d+[\-]\d+)", name)
    if cas_match:
        cas = cas_match.group(1)
    else:
        # Try the entry_id
        cas_match = re.match(r"(\d+[\-]\d+[\-]\d+)", comp.get("entry_id", ""))
        cas = cas_match.group(1) if cas_match else None

    if cas:
        return _fetch_smiles(cas)
    return None


def _fetch_smiles(cas: str) -> str | None:
    """Fetch SMILES from PubChem by CAS."""
    import urllib.request, ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/property/IsomericSMILES,CanonicalSMILES/JSON"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")
        resp = urllib.request.urlopen(req, timeout=15, context=ctx)
        data = json.loads(resp.read())
        props = data["PropertyTable"]["Properties"][0]
        return props.get("SMILES") or props.get("CanonicalSMILES") or props.get("IsomericSMILES")
    except Exception:
        return None


def compare_predictors(compounds: list[dict], providers: list[dict]) -> dict:
    """Compare multiple predictors on the same set of compounds."""
    results = {}
    for cfg in providers:
        name = cfg["name"]
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print(f"{'='*60}")

        if cfg.get("predictor_type") == "llm":
            predictor = LLMPredictor(
                provider=cfg["provider"],
                api_key=cfg.get("api_key", ""),
                model=cfg.get("model", ""),
            )
        else:
            predictor = ShiftPredictor()

        results[name] = evaluate_predictor(predictor, compounds, name)

    # Print comparison table
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Predictor':<20s} {'MAE':>8s} {'RMSE':>8s} {'Coverage':>10s}")
    print("-" * 46)
    for name, r in results.items():
        print(f"{name:<20s} {r['mae']:8.4f} {r['rmse']:8.4f} {r['coverage_pct']:9.1f}%")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate LLM NMR prediction accuracy")
    ap.add_argument("--provider", choices=["claude", "openai", "deepseek", "zhipu",
                                            "moonshot", "qwen", "custom"],
                    default="deepseek", help="LLM provider to test")
    ap.add_argument("--api-key", default="", help="API key")
    ap.add_argument("--model", default="", help="Model name")
    ap.add_argument("--n", type=int, default=10, help="Number of test compounds")
    ap.add_argument("--library", default="data/library/standards.h5",
                    help="Path to experimental library")
    ap.add_argument("--compare-rdkit", action="store_true",
                    help="Also test RDKit predictor for comparison")
    ap.add_argument("--output", default="", help="Save results to JSON")
    args = ap.parse_args()

    lib_path = Path(args.library)
    if not lib_path.exists():
        print(f"ERROR: Library not found: {lib_path}")
        print("This script needs experimental data for comparison.")
        print(f"Available: {list(Path('data/library').glob('*.h5'))}")
        sys.exit(1)

    api_key = args.api_key or os.environ.get({
        "claude": "ANTHROPIC_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "zhipu": "ZHIPU_API_KEY",
        "moonshot": "MOONSHOT_API_KEY",
        "qwen": "DASHSCOPE_API_KEY",
    }.get(args.provider, "LLM_API_KEY"), "")

    if not api_key:
        print(f"ERROR: No API key found for provider '{args.provider}'.")
        print(f"  Set the environment variable or use --api-key.")
        print(f"  Supported providers: claude, openai, deepseek, zhipu, moonshot, qwen")
        sys.exit(1)

    compounds = load_experimental_data(lib_path, args.n)

    providers = [{
        "name": args.provider,
        "predictor_type": "llm",
        "provider": args.provider,
        "api_key": api_key,
        "model": args.model,
    }]

    if args.compare_rdkit:
        providers.append({
            "name": "RDKit (empirical)",
            "predictor_type": "rdkit",
        })

    results = compare_predictors(compounds, providers)

    if args.output:
        # Make results JSON-serializable
        out = {k: {kk: vv for kk, vv in v.items() if kk != "per_compound"}
               for k, v in results.items()}
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")
