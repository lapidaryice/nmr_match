"""Background worker thread for NMR matching."""

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from ..io.registry import registry
from ..io.bruker import BrukerReader
from ..processing.pipeline import ProcessingPipeline
from ..features.fingerprint import FeatureExtractor
from ..library.store import LibraryStore, LibraryStoreConfig
from ..library.index import LibraryIndex
from ..matching.engine import MatchingEngine
from ..utils.config import AppConfig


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

            pipeline = ProcessingPipeline(self.config.processing)
            extractor = FeatureExtractor(self.config.features)
            engine = MatchingEngine(store, index, self.config.matching)

            # 3. Discover unknown spectra
            unknowns = [
                d for d in self.unknown_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ]
            if not unknowns:
                self.error.emit("No subdirectories found in the selected folder.")
                store.close()
                return

            total = len(unknowns)
            all_results = []

            # 4. Process each unknown
            for i, sample_path in enumerate(unknowns):
                self.sample_progress.emit(i, total)

                try:
                    spectrum = registry.read(str(sample_path))
                    spectrum = pipeline.process(spectrum)

                    # Use Bruker pre-picked peaks for hybrid extraction
                    pre_picked = None
                    if spectrum.is_processed:
                        try:
                            br_reader = BrukerReader()
                            pre_picked = br_reader.read_peak_list(str(sample_path))
                        except Exception:
                            pass

                    fv = extractor.extract(spectrum, pre_picked=pre_picked)
                    fv.source_metadata["name"] = sample_path.name
                    fv.source_metadata["solvent"] = spectrum.params.get("solvent", "")

                    # Match with progress
                    def cb(cur, tot):
                        self.progress.emit(cur, tot)

                    results = engine.match(fv, show_progress=False,
                                          progress_callback=cb)

                    all_results.append({
                        "sample": sample_path.name,
                        "results": results,
                        "n_peaks": fv.n_peaks,
                        "ppm_scale": spectrum.ppm_scale,
                        "spec_data": spectrum.processed_data,
                    })
                    self.sample_done.emit(sample_path.name, results,
                                          spectrum.ppm_scale,
                                          spectrum.processed_data)

                except Exception as e:
                    all_results.append({
                        "sample": sample_path.name,
                        "results": [],
                        "n_peaks": 0,
                        "error": str(e),
                    })
                    self.sample_done.emit(sample_path.name, [], None, None)

            self.sample_progress.emit(total, total)
            store.close()
            self.finished.emit(all_results)

        except Exception as e:
            self.error.emit(str(e))
