"""Library builder: batch-process standards into feature cache."""

import json
from dataclasses import dataclass
from pathlib import Path
import logging
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from ..io.registry import ReaderRegistry, registry
from ..io.bruker import BrukerReader
from ..io.jcampdx import JCAMPDXReader
from ..processing.pipeline import ProcessingPipeline
from ..features.fingerprint import FeatureExtractor
from ..models.feature_vector import FeatureVector
from ..utils.config import AppConfig
from ..utils.progress import create_progress
from .store import LibraryStore, LibraryStoreConfig

logger = logging.getLogger(__name__)


@dataclass
class LibraryBuildConfig:
    standards_dir: Path
    library_path: Path
    compound_name_from: str = "dirname"
    resume: bool = True


class LibraryBuilder:
    """Batch-processes all standard spectra and builds the library HDF5 file."""

    def __init__(
        self,
        build_config: LibraryBuildConfig,
        store: LibraryStore,
        pipeline: ProcessingPipeline,
        extractor: FeatureExtractor,
    ):
        self.build_config = build_config
        self.store = store
        self.pipeline = pipeline
        self.extractor = extractor

    def build(self, progress: bool = True) -> dict:
        """Build the library from standard spectra.

        Returns:
            Dict with keys: succeeded, failed, errors.
        """
        standards_dir = self.build_config.standards_dir
        if not standards_dir.is_dir():
            raise FileNotFoundError(f"Standards directory not found: {standards_dir}")

        # Register readers if not already registered
        if not any(isinstance(r, BrukerReader) for r in registry._readers):
            registry.register_reader(BrukerReader())
        if not any(isinstance(r, JCAMPDXReader) for r in registry._readers):
            registry.register_reader(JCAMPDXReader())

        # Discover standard directories (each subdirectory = one compound)
        entries = [
            d for d in standards_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ]
        if not entries:
            raise ValueError(f"No standard spectra found in {standards_dir}")

        logger.info(f"Found {len(entries)} potential standard spectra")

        succeeded = 0
        failed = 0
        errors: list[dict] = []

        # Process sequentially for now (HDF5 writes must be serial)
        it = create_progress(entries, desc="Building library", disable=not progress)
        for entry_path in it:
            compound_name = self._get_compound_name(entry_path)
            entry_id = compound_name.lower().replace(" ", "_")

            # Skip existing if resuming
            if self.build_config.resume and entry_id in self.store.entry_ids():
                logger.debug(f"Skipping existing: {entry_id}")
                succeeded += 1
                continue

            try:
                result = self._process_one(entry_path, compound_name)
                if result[0] is None:
                    raise ValueError("Feature extraction returned None")
                fv, spectrum = result

                self.store.write_entry(entry_id, fv, spectrum=spectrum)
                succeeded += 1

            except Exception as e:
                failed += 1
                err_info = {
                    "compound": compound_name,
                    "path": str(entry_path),
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                }
                errors.append(err_info)
                logger.warning(f"Failed to process {compound_name}: {e}")

        self.store.file.flush()
        result = {"succeeded": succeeded, "failed": failed, "errors": errors}
        logger.info(f"Library build complete: {succeeded} OK, {failed} failed")
        return result

    def _get_compound_name(self, path: Path) -> str:
        """Extract compound name from directory path.

        If metadata.json exists, uses its display_name field.
        Otherwise falls back to the directory name.
        """
        meta_file = path / "metadata.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                display = meta.get("display_name", "")
                if display:
                    return display
            except (json.JSONDecodeError, OSError):
                pass
        if self.build_config.compound_name_from == "dirname":
            return path.name
        return path.name

    def _process_one(self, spec_path: Path, compound_name: str) -> tuple[FeatureVector, object] | tuple[None, None]:
        """Process a single standard spectrum end-to-end.
        Returns (feature_vector, spectrum) or (None, None) on failure.
        """
        spectrum = registry.read(str(spec_path))
        spectrum.metadata["name"] = compound_name

        # Merge metadata.json into spectrum metadata if present
        meta_file = spec_path / "metadata.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    extra = json.load(f)
                spectrum.metadata.update(extra)
            except (json.JSONDecodeError, OSError):
                pass

        spectrum = self.pipeline.process(spectrum)
        fv = self.extractor.extract(spectrum)
        fv.source_metadata["name"] = compound_name
        fv.source_metadata["solvent"] = spectrum.params.get("solvent", "")
        # Carry over all metadata to support display in GUI
        for key in ("cn_name", "en_name", "cas", "display_name", "smiles"):
            if key in spectrum.metadata:
                fv.source_metadata[key] = spectrum.metadata[key]
        return fv, spectrum
