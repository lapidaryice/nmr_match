"""Background worker thread for NMR matching."""

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from ..io.registry import registry
from ..io.bruker import BrukerReader
from ..io.jcampdx import JCAMPDXReader
from ..processing.pipeline import ProcessingPipeline
from ..features.fingerprint import FeatureExtractor
from ..library.store import LibraryStore, LibraryStoreConfig
from ..library.index import LibraryIndex
from ..matching.engine import MatchingEngine
from ..utils.config import AppConfig, load_solvents


class MatchWorker(QThread):
    """Runs batch NMR matching in a background thread.

    Signals:
        progress(current, total): emitted during matching.
        sample_progress(current_sample, total_samples): global progress.
        sample_done(name, results): emitted after each sample is processed.
        finished(results_list): emitted when all samples are done.
        error(message): emitted on unrecoverable error.
    """

    progress = pyqtSignal(int, int)  # current, total (candidate level)
    sample_progress = pyqtSignal(int, int)  # sample level
    sample_done = pyqtSignal(str, list, object, object)  # name, results, ppm_scale, spec_data
    finished = pyqtSignal(list)  # all results: list of dicts
    error = pyqtSignal(str)

    def __init__(self, unknown_dir: str, library_path: str, config: AppConfig):
        super().__init__()
        self.unknown_dir = Path(unknown_dir)
        self.library_path = Path(library_path)
        self.config = config

    def run(self):
        try:
            # 1. Open library
            store_cfg = LibraryStoreConfig(library_path=self.library_path)
            store = LibraryStore(store_cfg)
            store.open("r")
            index = LibraryIndex()
            index.build(store)

            # 2. Setup processing
            if not any(isinstance(r, BrukerReader) for r in registry._readers):
                registry.register_reader(BrukerReader())
            if not any(isinstance(r, JCAMPDXReader) for r in registry._readers):
                registry.register_reader(JCAMPDXReader())

            # Load solvent shifts for referencing (must match CLI behavior)
            from pathlib import Path as _Path
            solvents = {}
            for candidate in [
                _Path("config/solvents.yaml"),
                _Path(__file__).parent.parent.parent.parent / "config" / "solvents.yaml",
            ]:
                if candidate.exists():
                    solvents = load_solvents(str(candidate))
                    break

            pipeline = ProcessingPipeline(self.config.processing, solvents)
            extractor = FeatureExtractor(self.config.features)
            engine = MatchingEngine(store, index, self.config.matching)

            # 3. Discover unknown spectra (subdirectories + individual files)
            unknowns = []
            for entry in sorted(self.unknown_dir.iterdir()):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    unknowns.append(entry)
                elif entry.is_file():
                    try:
                        registry.detect(str(entry))
                        unknowns.append(entry)
                    except Exception:
                        pass

            if not unknowns:
                self.error.emit("No readable spectra found in the selected folder.")
                store.close()
                return

            total = len(unknowns)
            all_results = []

            # 4. Process each unknown
            for i, sample_path in enumerate(unknowns):
                self.sample_progress.emit(i, total)

                sample_name = sample_path.stem if sample_path.is_file() else sample_path.name

                try:
                    spectrum = registry.read(str(sample_path))
                    spectrum = pipeline.process(spectrum)

                    fv = extractor.extract(spectrum)
                    fv.source_metadata["name"] = sample_name
                    fv.source_metadata["solvent"] = spectrum.params.get("solvent", "")

                    # Match with progress
                    def cb(cur, tot):
                        self.progress.emit(cur, tot)

                    results = engine.match(fv, show_progress=False,
                                          progress_callback=cb)

                    all_results.append({
                        "sample": sample_name,
                        "results": results,
                        "n_peaks": fv.n_peaks,
                        "ppm_scale": spectrum.ppm_scale,
                        "spec_data": spectrum.processed_data,
                    })
                    self.sample_done.emit(sample_name, results,
                                          spectrum.ppm_scale,
                                          spectrum.processed_data)

                except Exception as e:
                    all_results.append({
                        "sample": sample_name,
                        "results": [],
                        "n_peaks": 0,
                        "error": str(e),
                    })
                    self.sample_done.emit(sample_name, [], None, None)

            self.sample_progress.emit(total, total)
            store.close()
            self.finished.emit(all_results)

        except Exception as e:
            self.error.emit(str(e))
