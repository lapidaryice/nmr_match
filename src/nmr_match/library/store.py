"""HDF5-based feature library storage."""

from dataclasses import dataclass
from pathlib import Path
import datetime
import logging

import h5py
import numpy as np

from ..models.feature_vector import FeatureVector
from ..models.peak import Peak, Multiplicity
from ..models.spectrum import Spectrum
from .. import LibraryError

logger = logging.getLogger(__name__)


@dataclass
class LibraryStoreConfig:
    library_path: Path
    compression: str = "gzip"
    compression_level: int = 4


class LibraryStore:
    """HDF5-backed store for NMR feature vectors.

    Schema:
      /library/
        metadata/@attrs: version, created, n_entries
        entries/<entry_id>/
          @attrs: name, solvent, obs_freq_mhz, n_peaks, spectral_range_ppm
          peaks/: shift_ppm, height, area, fwhm_hz, multiplicity, coupling_J1-J4
          (optional) spectrum/: real_data, ppm_scale
        index/: peak_counts, names (for fast lookup)
    """

    ENTRIES_PATH = "entries"
    INDEX_PATH = "index"

    def __init__(self, config: LibraryStoreConfig):
        self.config = config
        self._file: h5py.File | None = None

    def create(self, overwrite: bool = False) -> None:
        mode = "w" if overwrite else "x"
        self._file = h5py.File(self.config.library_path, mode)
        lib = self._file.create_group("library")
        lib.attrs["version"] = 1
        lib.attrs["created"] = datetime.datetime.now().isoformat()
        lib.attrs["n_entries"] = 0
        lib.create_group(self.ENTRIES_PATH)
        lib.create_group(self.INDEX_PATH)
        logger.info(f"Created library at {self.config.library_path}")

    def open(self, mode: str = "r") -> None:
        try:
            self._file = h5py.File(self.config.library_path, mode)
        except OSError as e:
            raise LibraryError(
                f"Cannot open library at {self.config.library_path}: {e}"
            ) from e

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def file(self) -> h5py.File:
        if self._file is None:
            raise LibraryError("Store not opened")
        return self._file

    @property
    def n_entries(self) -> int:
        return self.file["library"].attrs.get("n_entries", 0)

    # ── Write ──────────────────────────────────────────────

    def write_entry(
        self,
        entry_id: str,
        fv: FeatureVector,
        spectrum: Spectrum | None = None,
    ) -> None:
        """Write a single compound entry to the library."""
        entries = self.file["library"][self.ENTRIES_PATH]
        grp = entries.create_group(entry_id)
        grp.attrs["name"] = fv.source_metadata.get("name", entry_id)
        grp.attrs["n_peaks"] = fv.n_peaks
        grp.attrs["spectral_range_ppm"] = list(fv.spectral_range)
        grp.attrs["total_integral"] = fv.total_integral
        grp.attrs["checksum"] = fv.checksum

        # Extract metadata from feature vector
        meta = fv.source_metadata
        grp.attrs["solvent"] = fv.source_metadata.get("solvent", meta.get("solvent", ""))
        grp.attrs["source_path"] = meta.get("path", "")
        grp.attrs["format"] = meta.get("format", "")

        # Write peak table
        n = fv.n_peaks
        peaks_grp = grp.create_group("peaks")
        peaks_grp.create_dataset("shift_ppm", data=np.array(
            [p.shift_ppm for p in fv.peaks], dtype="f8"))
        peaks_grp.create_dataset("height", data=np.array(
            [p.height for p in fv.peaks], dtype="f8"))
        peaks_grp.create_dataset("area", data=np.array(
            [p.area for p in fv.peaks], dtype="f8"))
        peaks_grp.create_dataset("fwhm_hz", data=np.array(
            [p.fwhm_hz for p in fv.peaks], dtype="f8"))

        # Encode multiplicity as int + mapping
        mult_map = {m.value: i for i, m in enumerate(Multiplicity)}
        mult_codes = np.array(
            [mult_map.get(p.multiplicity.value, 0) for p in fv.peaks],
            dtype="i4",
        )
        peaks_grp.create_dataset("multiplicity_code", data=mult_codes)
        peaks_grp.attrs["multiplicity_map"] = str(mult_map)

        # Coupling constants (variable-length, pad to max 4 J values)
        max_j = max((len(p.coupling_constants) for p in fv.peaks), default=0)
        max_j = min(max_j, 4)
        j_array = np.zeros((n, max_j), dtype="f8")
        for i, p in enumerate(fv.peaks):
            for j, val in enumerate(p.coupling_constants[:max_j]):
                j_array[i, j] = val
        peaks_grp.create_dataset("coupling_J", data=j_array)

        # Optionally store processed spectrum
        if spectrum is not None and spectrum.processed_data is not None:
            spec_grp = grp.create_group("spectrum")
            spec_grp.create_dataset("real_data", data=spectrum.processed_data,
                                    compression=self.config.compression)
            if spectrum.ppm_scale is not None:
                spec_grp.create_dataset("ppm_scale", data=spectrum.ppm_scale)

        # Update entry count
        self.file["library"].attrs["n_entries"] = self.n_entries + 1
        logger.debug(f"Wrote entry: {entry_id} ({fv.n_peaks} peaks)")

    # ── Read ──────────────────────────────────────────────

    def read_entry(self, entry_id: str) -> FeatureVector:
        """Read a single compound entry from the library."""
        grp = self.file["library"][self.ENTRIES_PATH][entry_id]
        peaks_grp = grp["peaks"]

        shifts = peaks_grp["shift_ppm"][:]
        heights = peaks_grp["height"][:]
        areas = peaks_grp["area"][:]
        fwhms = peaks_grp["fwhm_hz"][:]
        mult_codes = peaks_grp["multiplicity_code"][:]

        # Decode multiplicity
        mult_map_str = peaks_grp.attrs.get("multiplicity_map", "{}")
        mult_map = eval(mult_map_str)
        rev_map = {v: k for k, v in mult_map.items()}

        # J values
        j_vals = peaks_grp.get("coupling_J")
        j_data = j_vals[:] if j_vals is not None else np.zeros((len(shifts), 0))

        peaks = []
        for i in range(len(shifts)):
            mult_str = rev_map.get(mult_codes[i], "?")
            mult = Multiplicity(mult_str) if mult_str in [m.value for m in Multiplicity] else Multiplicity.UNKNOWN
            j_list = [float(x) for x in j_data[i] if x > 0]
            peaks.append(Peak(
                shift_ppm=float(shifts[i]),
                height=float(heights[i]),
                area=float(areas[i]),
                fwhm_hz=float(fwhms[i]),
                multiplicity=mult,
                coupling_constants=j_list,
            ))

        n_peaks = grp.attrs["n_peaks"]
        spec_range = tuple(grp.attrs["spectral_range_ppm"])
        total_integral = grp.attrs.get("total_integral", 0.0)

        return FeatureVector(
            peaks=peaks,
            n_peaks=n_peaks,
            spectral_range=spec_range,
            total_integral=total_integral,
            source_metadata={
                "name": grp.attrs["name"],
                "solvent": grp.attrs.get("solvent", ""),
                "path": grp.attrs.get("source_path", ""),
                "format": grp.attrs.get("format", ""),
            },
        )

    def read_metadata(self, entry_id: str) -> dict:
        """Read only metadata for an entry (fast, no peak loading)."""
        grp = self.file["library"][self.ENTRIES_PATH][entry_id]
        return {
            "entry_id": entry_id,
            "name": grp.attrs["name"],
            "solvent": grp.attrs.get("solvent", ""),
            "n_peaks": grp.attrs["n_peaks"],
            "spectral_range_ppm": tuple(grp.attrs["spectral_range_ppm"]),
            "total_integral": grp.attrs.get("total_integral", 0.0),
            "source_path": grp.attrs.get("source_path", ""),
        }

    def read_spectrum(self, entry_id: str) -> dict | None:
        """Read stored spectrum data for plotting. Returns None if not stored."""
        grp = self.file["library"][self.ENTRIES_PATH][entry_id]
        spec_grp = grp.get("spectrum")
        if spec_grp is None:
            return None
        return {
            "real_data": spec_grp["real_data"][:],
            "ppm_scale": spec_grp["ppm_scale"][:],
        }

    def read_all_metadata(self) -> list[dict]:
        """Read metadata for all entries."""
        entries = self.file["library"][self.ENTRIES_PATH]
        result = []
        for entry_id in entries:
            result.append(self.read_metadata(entry_id))
        return result

    def read_all_peak_counts(self) -> dict[str, int]:
        """Map entry_id -> n_peaks for fast pre-filtering."""
        entries = self.file["library"][self.ENTRIES_PATH]
        return {eid: entries[eid].attrs["n_peaks"] for eid in entries}

    def entry_ids(self) -> list[str]:
        entries = self.file["library"].get(self.ENTRIES_PATH)
        return list(entries.keys()) if entries else []
