"""Command-line interface for NMR Match."""

import json
import sys
from pathlib import Path

import click

from .utils.config import load_config, load_solvents, AppConfig
from .utils.logging import setup_logging, get_logger
from .utils.progress import create_progress
from .io.registry import registry
from .io.bruker import BrukerReader
from .processing.pipeline import ProcessingPipeline
from .features.fingerprint import FeatureExtractor
from .library.store import LibraryStore, LibraryStoreConfig
from .library.index import LibraryIndex
from .library.builder import LibraryBuilder, LibraryBuildConfig
from .matching.engine import MatchingEngine

logger = get_logger(__name__)

# Default config paths
DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "config" / "default.yaml"
DEFAULT_SOLVENTS = Path(__file__).parent.parent.parent / "config" / "solvents.yaml"


def _try_extract_features(extractor, spectrum, spec_path=None, no_vendor=False):
    """Extract features, preferring Bruker pre-picked peaks if available."""
    pre_picked = None
    if spec_path and spectrum.is_processed and not no_vendor:
        try:
            from .io.bruker import BrukerReader
            pre_picked = BrukerReader().read_peak_list(str(spec_path))
        except Exception:
            pass
    try:
        fv = extractor.extract(spectrum, pre_picked=pre_picked)
        fv.source_metadata["solvent"] = spectrum.params.get("solvent", "")
        return fv
    except Exception:
        # Fallback: retry with Bruker peaks if pure nmr_match failed
        if no_vendor and spec_path and spectrum.is_processed:
            try:
                from .io.bruker import BrukerReader
                pre_picked = BrukerReader().read_peak_list(str(spec_path))
                fv = extractor.extract(spectrum, pre_picked=pre_picked)
                fv.source_metadata["solvent"] = spectrum.params.get("solvent", "")
                return fv
            except Exception:
                pass
        raise


def _resolve_config_path(path_str: str) -> Path:
    """Resolve config path, checking current dir and package dir."""
    paths = [
        Path(path_str),
        Path.cwd() / path_str,
        DEFAULT_CONFIG,
    ]
    # If a config path was explicitly given, prefer it
    candidate = Path(path_str)
    if candidate.exists():
        return candidate
    # Fall back to defaults
    for p in paths:
        if p.exists():
            return p
    return DEFAULT_CONFIG


def _resolve_solvents_path(config_base: Path) -> Path:
    """Find solvents.yaml relative to config file."""
    solv = config_base.parent / "solvents.yaml"
    if solv.exists():
        return solv
    if DEFAULT_SOLVENTS.exists():
        return DEFAULT_SOLVENTS
    return solv


def _format_table(results) -> str:
    """Format match results as a human-readable table."""
    lines = []
    header = (f"{'Rank':<5} {'Score':<8} {'Name':<28} "
              f"{'Match':<7} {'Solv':<6} {'Shift':<7} {'Area':<7} {'Mult':<7} {'J':<7}")
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        sub = r.sub_scores
        missed = r.candidate_metadata.get("n_missed", 0)
        lines.append(
            f"{r.rank:<5} {r.composite_score:<8.4f} "
            f"{r.compound_name[:26]:<28} "
            f"{r.matched_peaks}/{r.total_candidate_peaks:<6} "
            f"{sub.get('solvent', 0):<6.2f} "
            f"{sub.get('shift', 0):<7.3f} "
            f"{sub.get('intensity', 0):<7.3f} "
            f"{sub.get('multiplicity', 0):<7.3f} "
            f"{sub.get('coupling', 0):<7.3f}"
        )
    return "\n".join(lines)


def _format_json(results) -> str:
    """Format match results as JSON."""
    output = []
    for r in results:
        output.append({
            "rank": r.rank,
            "compound_name": r.compound_name,
            "composite_score": r.composite_score,
            "sub_scores": r.sub_scores,
            "matched_peaks": r.matched_peaks,
            "total_query_peaks": r.total_query_peaks,
            "total_candidate_peaks": r.total_candidate_peaks,
            "assignments": [
                {
                    "query_shift": a.query_shift_ppm,
                    "candidate_shift": a.candidate_shift_ppm,
                    "delta_ppm": a.delta_ppm,
                    "multiplicity_match": a.multiplicity_match,
                }
                for a in r.assignments
            ],
        })
    return json.dumps(output, indent=2, ensure_ascii=False)


def _format_csv(results) -> str:
    """Format match results as CSV."""
    lines = ["rank,compound_name,composite_score,shift,intensity,multiplicity,coupling,matched_peaks"]
    for r in results:
        sub = r.sub_scores
        lines.append(
            f"{r.rank},{r.compound_name},{r.composite_score:.4f},"
            f"{sub.get('shift', 0):.4f},{sub.get('intensity', 0):.4f},"
            f"{sub.get('multiplicity', 0):.4f},{sub.get('coupling', 0):.4f},"
            f"{r.matched_peaks}"
        )
    return "\n".join(lines)


@click.group()
@click.option("--config", "-c", type=click.Path(exists=False),
              default="config/default.yaml", help="Path to YAML config file")
@click.option("--debug/--no-debug", default=False, help="Enable debug logging")
@click.pass_context
def cli(ctx, config, debug):
    """NMR Match -- Spectral library matching for unknown compound identification."""
    setup_logging(debug)
    config_path = _resolve_config_path(config)
    if not config_path.exists():
        click.echo(f"Warning: Config file not found at {config_path}, using defaults", err=True)
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config(config_path) if config_path.exists() else AppConfig()
    ctx.obj["config_path"] = config_path
    # Register reader
    if not any(isinstance(r, BrukerReader) for r in registry._readers):
        registry.register_reader(BrukerReader())


# ── Library management ──

@cli.group()
def library():
    """Build and manage the standard spectral library."""
    pass


@library.command("build")
@click.option("--standards-dir", "-s", type=click.Path(exists=True),
              help="Directory of standard spectra (overrides config)")
@click.option("--output", "-o", type=click.Path(),
              help="Output HDF5 path (overrides config)")
@click.option("--workers", "-j", type=int, default=1, help="Parallel workers")
@click.option("--no-progress", is_flag=True, help="Disable progress bar")
@click.option("--no-resume", is_flag=True, help="Don't skip existing entries")
@click.pass_context
def library_build(ctx, standards_dir, output, workers, no_progress, no_resume):
    """Process all standard spectra and build the feature library."""
    cfg = ctx.obj["config"]

    standards = Path(standards_dir) if standards_dir else Path(cfg.library.standards_dir)
    output_path = Path(output) if output else Path(cfg.library.output_path)

    if not standards.exists():
        click.echo(f"Error: Standards directory not found: {standards}", err=True)
        sys.exit(1)

    # Load solvents
    solv_path = _resolve_solvents_path(ctx.obj["config_path"])
    solvents = load_solvents(solv_path) if solv_path.exists() else {}

    pipeline = ProcessingPipeline(cfg.processing, solvents)
    extractor = FeatureExtractor(cfg.features)

    store_cfg = LibraryStoreConfig(library_path=output_path)
    store = LibraryStore(store_cfg)

    # Create or open library
    if output_path.exists():
        store.open("a")
        click.echo(f"Appending to existing library: {output_path}")
    else:
        store.create(overwrite=False)
        store.close()
        store.open("a")

    build_cfg = LibraryBuildConfig(
        standards_dir=standards,
        library_path=output_path,
        compound_name_from=cfg.library.compound_name_from,
        resume=not no_resume,
    )

    builder = LibraryBuilder(build_cfg, store, pipeline, extractor)
    click.echo(f"Building library from: {standards}")
    click.echo(f"Output: {output_path}")
    click.echo()

    result = builder.build(progress=not no_progress)
    store.close()

    click.echo()
    click.echo(f"Done. Succeeded: {result['succeeded']}, Failed: {result['failed']}")
    if result["errors"]:
        click.echo(f"\nErrors ({len(result['errors'])}):")
        for err in result["errors"][:10]:
            click.echo(f"  - {err['compound']}: {err['error']}")
        if len(result["errors"]) > 10:
            click.echo(f"  ... and {len(result['errors']) - 10} more")


@library.command("info")
@click.option("--library-path", "-l", type=click.Path(exists=True), required=True,
              help="Path to HDF5 library file")
@click.pass_context
def library_info(ctx, library_path):
    """Show library statistics."""
    store = LibraryStore(LibraryStoreConfig(library_path=Path(library_path)))
    store.open("r")

    metadata = store.read_all_metadata()
    store.close()

    if not metadata:
        click.echo("Library is empty.")
        return

    n_entries = len(metadata)
    peak_counts = [m["n_peaks"] for m in metadata]
    click.echo(f"Library: {library_path}")
    click.echo(f"Entries: {n_entries}")
    click.echo(f"Peak range: {min(peak_counts)} - {max(peak_counts)}")
    click.echo(f"Mean peaks: {sum(peak_counts) / n_entries:.1f}")
    click.echo()

    if n_entries <= 20:
        click.echo("Compounds:")
        for m in metadata:
            click.echo(f"  {m['entry_id']}: {m['name']} ({m['n_peaks']} peaks)")


@library.command("validate")
@click.option("--library-path", "-l", type=click.Path(exists=True), required=True)
@click.pass_context
def library_validate(ctx, library_path):
    """Check library integrity."""
    store = LibraryStore(LibraryStoreConfig(library_path=Path(library_path)))
    store.open("r")

    entry_ids = store.entry_ids()
    click.echo(f"Checking {len(entry_ids)} entries...")

    ok, fail = 0, 0
    for eid in create_progress(entry_ids, desc="Validating"):
        try:
            fv = store.read_entry(eid)
            if fv.n_peaks == 0:
                click.echo(f"  WARNING: {eid} has 0 peaks")
            ok += 1
        except Exception as e:
            click.echo(f"  ERROR: {eid}: {e}")
            fail += 1

    store.close()
    click.echo(f"Validation complete: {ok} OK, {fail} failed")


# ── Processing and feature inspection ──

@cli.group()
def process():
    """Process a single spectrum and inspect features."""
    pass


@process.command("peaks")
@click.argument("path", type=click.Path(exists=True))
@click.option("--format", "-f", "fmt", type=str, help="Force format: bruker")
@click.option("--solvent", type=str, help="Override solvent for referencing")
@click.pass_context
def process_peaks(ctx, path, fmt, solvent):
    """Pick peaks and display table: shift, area, multiplicity, J."""
    cfg = ctx.obj["config"]
    solv_path = _resolve_solvents_path(ctx.obj["config_path"])
    solvents = load_solvents(solv_path) if solv_path.exists() else {}

    proc_cfg = cfg.processing
    if solvent:
        proc_cfg.referencing.solvent = solvent

    pipeline = ProcessingPipeline(proc_cfg, solvents)
    extractor = FeatureExtractor(cfg.features)

    click.echo(f"Reading: {path}")
    spectrum = registry.read(str(path), fmt=fmt)
    click.echo(f"  Format: {spectrum.metadata.get('format', 'unknown')}")
    click.echo(f"  Points: {len(spectrum.fid)}")
    sw = spectrum.params.get("sw_hz", "?")
    obs = spectrum.params.get("obs_freq_mhz", "?")
    click.echo(f"  SW: {sw} Hz, Obs: {obs} MHz")

    click.echo("Processing...")
    spectrum = pipeline.process(spectrum)

    click.echo("Extracting features...")
    fv = _try_extract_features(extractor, spectrum, path, no_vendor=False)

    # Print peak table
    click.echo()
    header = f"{'#':<4} {'Shift(ppm)':<12} {'Area':<10} {'FWHM(Hz)':<10} {'Mult':<8} {'J(Hz)'}"
    click.echo(header)
    click.echo("-" * len(header))
    for i, p in enumerate(fv.peaks):
        j_str = ", ".join(f"{j:.1f}" for j in p.coupling_constants) if p.coupling_constants else "-"
        click.echo(
            f"{i+1:<4} {p.shift_ppm:<12.4f} {p.area:<10.4f} "
            f"{p.fwhm_hz:<10.2f} {p.multiplicity.value:<8} {j_str}"
        )
    click.echo(f"\nTotal: {fv.n_peaks} peaks, range: {fv.spectral_range[0]:.2f}-{fv.spectral_range[1]:.2f} ppm")


# ── Inspect (debug) ──

@cli.command("inspect")
@click.argument("path", type=click.Path(exists=True))
@click.option("--format", "-f", "fmt", type=str, help="Force format: bruker")
@click.option("--solvent", type=str, help="Override solvent for referencing")
@click.option("--no-vendor", is_flag=True,
              help="Use nmr_match peak picking instead of Bruker peak list")
@click.pass_context
def inspect_cmd(ctx, path, fmt, solvent, no_vendor):
    """Inspect a single spectrum — extraction debug tool.

    Reads raw data, extracts features, and outputs a detailed table
    with chemical shifts, relative peak areas (%), FWHM, multiplicity,
    and coupling constants.
    """
    cfg = ctx.obj["config"]
    solv_path = _resolve_solvents_path(ctx.obj["config_path"])
    solvents = load_solvents(solv_path) if solv_path.exists() else {}

    proc_cfg = cfg.processing
    if solvent:
        proc_cfg.referencing.solvent = solvent

    pipeline = ProcessingPipeline(proc_cfg, solvents)
    extractor = FeatureExtractor(cfg.features)

    # Read
    spectrum = registry.read(str(path), fmt=fmt)

    # Show metadata
    click.echo("=" * 75)
    click.echo("SPECTRUM METADATA")
    click.echo("=" * 75)
    click.echo(f"  Path:         {path}")
    click.echo(f"  Format:       {spectrum.metadata.get('format', 'unknown')}")
    click.echo(f"  Source:       {spectrum.params.get('source', 'unknown')}")
    click.echo(f"  Solvent:      {spectrum.params.get('solvent', 'unknown')}")
    click.echo(f"  Obs freq:     {spectrum.params.get('obs_freq_mhz', '?'):.2f} MHz")
    click.echo(f"  SW:           {spectrum.params.get('sw_hz', '?'):.1f} Hz")
    click.echo(f"  Pulse prog:   {spectrum.params.get('pulseprogram', '?')}")
    if spectrum.ppm_scale is not None:
        click.echo(f"  ppm range:    [{spectrum.ppm_scale[0]:.1f}, {spectrum.ppm_scale[-1]:.1f}]")
    click.echo()

    # Process
    spectrum = pipeline.process(spectrum)

    # Extract
    fv = _try_extract_features(extractor, spectrum, path, no_vendor=no_vendor)

    # Calculate relative areas
    total_area = sum(p.area for p in fv.peaks)
    if total_area <= 0:
        total_area = sum(p.height for p in fv.peaks)

    click.echo("=" * 75)
    click.echo("EXTRACTED FEATURES")
    click.echo("=" * 75)
    click.echo(f"  Total peaks:  {fv.n_peaks}")
    click.echo(f"  ppm range:    {fv.spectral_range[0]:.2f} - {fv.spectral_range[1]:.2f}")
    click.echo()

    # Peak table
    header = (f"{'#':<5} {'Shift(ppm)':<12} {'Rel.Area%':<10} "
              f"{'FWHM(Hz)':<10} {'Mult':<8} {'J(Hz)'}")
    click.echo(header)
    click.echo("-" * len(header))

    for i, p in enumerate(fv.peaks):
        rel_area = (p.area / total_area * 100) if total_area > 0 else 0
        if p.area <= 0:
            rel_area = (p.height / total_area * 100) if total_area > 0 else 0
        j_str = ", ".join(f"{j:.1f}" for j in p.coupling_constants) if p.coupling_constants else "-"
        click.echo(
            f"{i+1:<5} {p.shift_ppm:<12.4f} {rel_area:<10.1f} "
            f"{p.fwhm_hz:<10.1f} {p.multiplicity.value:<8} {j_str}"
        )

    click.echo()
    click.echo(f"Total: {fv.n_peaks} peaks")


# ── Matching ──

@cli.command("match")
@click.argument("path", type=click.Path(exists=True))
@click.option("--library", "-l", "library_path", type=click.Path(exists=True), required=True,
              help="Path to built library HDF5 file")
@click.option("--format", "-f", "fmt", type=str, help="Force input format")
@click.option("--top", "-n", type=int, default=None, help="Number of top matches to show")
@click.option("--min-score", type=float, default=None, help="Minimum composite score")
@click.option("--output", "-o", "output_path", type=click.Path(), help="Save results to file")
@click.option("--show-assignments", is_flag=True, help="Show peak-by-peak assignments")
@click.option("--solvent", type=str, help="Override solvent for referencing")
@click.option("--output-format", type=click.Choice(["table", "json", "csv"]),
              default=None, help="Output format")
@click.pass_context
def match_cmd(ctx, path, library_path, fmt, top, min_score, output_path,
              show_assignments, solvent, output_format):
    """Match an unknown spectrum against the standard library."""
    cfg = ctx.obj["config"]
    solv_path = _resolve_solvents_path(ctx.obj["config_path"])
    solvents = load_solvents(solv_path) if solv_path.exists() else {}

    # Override config with CLI options
    matching_cfg = cfg.matching
    if top is not None:
        matching_cfg.composite.max_results = top
    if min_score is not None:
        matching_cfg.composite.min_score = min_score

    proc_cfg = cfg.processing
    if solvent:
        proc_cfg.referencing.solvent = solvent

    # Open library
    click.echo(f"Opening library: {library_path}")
    store = LibraryStore(LibraryStoreConfig(library_path=Path(library_path)))
    store.open("r")
    index = LibraryIndex()
    index.build(store)
    click.echo(f"Library: {len(index.entry_ids)} entries")

    # Process unknown
    click.echo(f"Reading: {path}")
    spectrum = registry.read(str(path), fmt=fmt)
    pipeline = ProcessingPipeline(proc_cfg, solvents)
    extractor = FeatureExtractor(cfg.features)

    click.echo("Processing...")
    spectrum = pipeline.process(spectrum)
    fv = _try_extract_features(extractor, spectrum, path, no_vendor=False)
    click.echo(f"Extracted: {fv.n_peaks} peaks")

    # Match
    click.echo("Matching...")
    engine = MatchingEngine(store, index, matching_cfg)
    results = engine.match(fv, show_progress=True)
    store.close()

    # Output
    out_fmt = output_format or cfg.output.format
    if out_fmt == "json":
        text = _format_json(results)
    elif out_fmt == "csv":
        text = _format_csv(results)
    else:
        text = _format_table(results)

    click.echo()
    click.echo(text)

    if show_assignments and results:
        click.echo("\nPeak assignments for top match:")
        for a in results[0].assignments:
            flag = "*" if a.multiplicity_match else " "
            click.echo(
                f"  {a.query_shift_ppm:.4f} -> {a.candidate_shift_ppm:.4f} "
                f"(Δ={a.delta_ppm:.4f} ppm) [{flag}]"
            )

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(_format_json(results))
        click.echo(f"\nResults saved to: {output_path}")


# ── Batch screening ──

@cli.command("batch")
@click.argument("input_dir", type=click.Path(exists=True))
@click.option("--library", "-l", "library_path", type=click.Path(exists=True), required=True,
              help="Path to built library HDF5 file")
@click.option("--output", "-o", "output_path", type=click.Path(), default="batch_results.csv")
@click.option("--top", "-n", type=int, default=5, help="Top matches per sample")
@click.option("--min-score", type=float, default=None, help="Minimum composite score")
@click.option("--no-progress", is_flag=True, help="Disable progress bar")
@click.pass_context
def batch_cmd(ctx, input_dir, library_path, output_path, top, min_score, no_progress):
    """Screen a directory of unknowns against the library."""
    cfg = ctx.obj["config"]
    solv_path = _resolve_solvents_path(ctx.obj["config_path"])
    solvents = load_solvents(solv_path) if solv_path.exists() else {}

    matching_cfg = cfg.matching
    matching_cfg.composite.max_results = top
    if min_score is not None:
        matching_cfg.composite.min_score = min_score

    # Open library once
    click.echo(f"Opening library: {library_path}")
    store = LibraryStore(LibraryStoreConfig(library_path=Path(library_path)))
    store.open("r")
    index = LibraryIndex()
    index.build(store)
    click.echo(f"Library: {len(index.entry_ids)} entries")

    # Discover unknown spectra
    input_path = Path(input_dir)
    unknowns = [d for d in input_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if not unknowns:
        unknowns = [input_path] if input_path.is_dir() else []
    if unknowns == [input_path]:
        click.echo("Using input directory directly as single sample")

    click.echo(f"\nFound {len(unknowns)} unknown spectra to screen")

    pipeline = ProcessingPipeline(cfg.processing, solvents)
    extractor = FeatureExtractor(cfg.features)
    engine = MatchingEngine(store, index, matching_cfg)

    results = []
    for p in create_progress(unknowns, desc="Screening", disable=no_progress):
        try:
            spectrum = registry.read(str(p))
            spectrum = pipeline.process(spectrum)
            fv = _try_extract_features(extractor, spectrum, path, no_vendor=False)
            matches = engine.match(fv, show_progress=False)
            if matches:
                results.append({
                    "sample": p.name,
                    "top_match": matches[0].compound_name,
                    "top_score": matches[0].composite_score,
                    "n_matches": len(matches),
                    "n_peaks": fv.n_peaks,
                })
            else:
                results.append({
                    "sample": p.name,
                    "top_match": "NONE",
                    "top_score": 0.0,
                    "n_matches": 0,
                    "n_peaks": fv.n_peaks,
                })
        except Exception as e:
            results.append({
                "sample": p.name,
                "top_match": "ERROR",
                "top_score": 0.0,
                "n_matches": 0,
                "n_peaks": 0,
                "error": str(e),
            })

    store.close()

    # Output CSV
    click.echo(f"\nWriting results to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("sample,top_match,top_score,n_matches,n_peaks\n")
        for r in results:
            f.write(
                f"{r['sample']},{r['top_match']},{r['top_score']:.4f},"
                f"{r['n_matches']},{r['n_peaks']}\n"
            )

    # Summary
    matched = [r for r in results if r["top_match"] != "NONE" and r["top_match"] != "ERROR"]
    errors = [r for r in results if r["top_match"] == "ERROR"]
    click.echo(f"\nScreening complete: {len(matched)} matched, "
               f"{len(results) - len(matched) - len(errors)} no match, "
               f"{len(errors)} errors")
    if matched:
        click.echo(f"Top match rate: {len(matched) / len(results) * 100:.1f}%")


@cli.command("solvents")
def list_solvents_cmd():
    """List known solvent residual shifts."""
    solv_path = _resolve_solvents_path(Path("config"))
    if not solv_path.exists():
        click.echo("Solvent database not found.")
        return
    solvents = load_solvents(solv_path)
    click.echo(f"{'Solvent':<15} {'1H shift':<10} {'13C shift':<10} {'Multiplicity'}")
    click.echo("-" * 48)
    for name, data in solvents.items():
        h1 = data.get("h1_shift", "-")
        c13 = data.get("c13_shift", "-")
        mult = data.get("multiplicity", "-")
        click.echo(f"{name:<15} {str(h1):<10} {str(c13):<10} {mult}")


@cli.command("gui")
def gui_cmd():
    """Launch the desktop GUI application."""
    from .ui.main_window import main as gui_main
    gui_main()


def main():
    cli()
