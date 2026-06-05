"""JCAMP-DX format reader (via nmrglue).

Reads JCAMP-DX files exported from MestReNova, TopSpin, or other NMR
software. JCAMP-DX files typically contain already-processed spectral
data (FT'd, phased, referenced) — the processing pipeline is skipped.
"""

import os
import re
import logging

import numpy as np
import nmrglue as ng
import nmrglue.fileio.jcampdx as jdx

from .base import SpectrumReader
from ..models.spectrum import Spectrum
from .. import FormatError

logger = logging.getLogger(__name__)

_KNOWN_EXTENSIONS = {".jdx", ".dx", ".jcamp", ".jcamp-dx"}

# Map common solvent substrings found in filenames/dirnames to canonical names
_SOLVENT_PATTERNS = [
    (re.compile(r"cdcl3", re.IGNORECASE), "CDCl3"),
    (re.compile(r"dmso", re.IGNORECASE), "DMSO-d6"),
    (re.compile(r"meod", re.IGNORECASE), "MeOD"),
    (re.compile(r"cd3od", re.IGNORECASE), "MeOD"),
    (re.compile(r"methanol", re.IGNORECASE), "MeOD"),
    (re.compile(r"acetone", re.IGNORECASE), "Acetone-d6"),
    (re.compile(r"acetonitrile", re.IGNORECASE), "Acetonitrile-d3"),
    (re.compile(r"benzene", re.IGNORECASE), "Benzene-d6"),
    (re.compile(r"d2o", re.IGNORECASE), "D2O"),
    (re.compile(r"cd2cl2", re.IGNORECASE), "CD2Cl2"),
    (re.compile(r"thf", re.IGNORECASE), "THF-d8"),
    (re.compile(r"toluene", re.IGNORECASE), "Toluene-d8"),
    (re.compile(r"pyridine", re.IGNORECASE), "Pyridine-d5"),
]


def _guess_solvent(path: str) -> str:
    """Infer solvent from the file or parent directory name."""
    # Check full path (filename + parent dir)
    for pattern, name in _SOLVENT_PATTERNS:
        if pattern.search(path):
            return name
    return "unknown"

_JCAMP_MAGIC = b"##TITLE="
_JCAMP_MAGIC_ALT = (b"##$TITLE=", b"##DATA TYPE=", b"##DATATYPE=")


def _is_jcampdx_file(path: str) -> bool:
    """Check extension and header magic for JCAMP-DX."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _KNOWN_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(256)
        if head.startswith(_JCAMP_MAGIC):
            return True
        for magic in _JCAMP_MAGIC_ALT:
            if magic in head:
                return True
    except (OSError, UnicodeDecodeError):
        pass
    return False


def _get_dic_str(dic: dict, key: str, default: str = "") -> str:
    """Extract first string value from JCAMP-DX dic entry."""
    values = dic.get(key, [])
    if values:
        return str(values[0]).strip()
    return default


def _get_dic_float(dic: dict, key: str, default: float = 0.0) -> float:
    """Extract first float value from JCAMP-DX dic entry."""
    values = dic.get(key, [])
    if values:
        try:
            return float(values[0])
        except (ValueError, TypeError):
            return default
    return default


class JCAMPDXReader(SpectrumReader):
    """Reads JCAMP-DX spectrum files.

    JCAMP-DX files are treated as pre-processed spectra: the data is used
    directly as processed_data, and the processing pipeline is skipped.
    """

    def probe_format(self, path: str) -> bool:
        if os.path.isfile(path) and _is_jcampdx_file(path):
            return True
        if os.path.isdir(path):
            for entry in os.listdir(path):
                if _is_jcampdx_file(os.path.join(path, entry)):
                    return True
        return False

    def read(self, path: str, **kwargs) -> Spectrum:
        # If a directory is given, find the first JCAMP-DX file inside
        if os.path.isdir(path):
            for entry in sorted(os.listdir(path)):
                candidate = os.path.join(path, entry)
                if os.path.isfile(candidate) and _is_jcampdx_file(candidate):
                    path = candidate
                    break
            else:
                raise FormatError(
                    f"No JCAMP-DX file found in directory: {path}"
                )

        if not os.path.isfile(path):
            raise FormatError(f"JCAMP-DX file not found: {path}")

        try:
            dic, data = jdx.read(path)
        except Exception as e:
            raise FormatError(
                f"Failed to read JCAMP-DX file {path}: {e}"
            ) from e

        return self._build_spectrum(dic, data, path)

    def _build_spectrum(self, dic: dict, data, file_path: str) -> Spectrum:
        # Handle complex data: [real, imag] → real part
        if isinstance(data, list):
            data = np.asarray(data[0] if len(data) > 0 else [], dtype="f8")
        elif isinstance(data, np.ndarray):
            data = data.astype("f8")
        else:
            data = np.array(data, dtype="f8")

        if data.ndim > 1:
            data = data.ravel()

        # Parse metadata
        obs_freq = _get_dic_float(dic, ".OBSERVEFREQUENCY", 400.13)
        nucleus = _get_dic_str(dic, ".OBSERVENUCLEUS", "1H").replace("^", "")
        title = _get_dic_str(dic, "TITLE", os.path.splitext(os.path.basename(file_path))[0])
        # Try explicit SOLVENTNAME first, then guess from path
        solvent = _get_dic_str(dic, "SOLVENTNAME", "")
        if (not solvent or solvent == "unknown"):
            solvent = _guess_solvent(str(file_path))
        if not solvent:
            solvent = "unknown"
        sw_hz = _get_dic_float(dic, "SWEEPWIDTH", 0.0)
        datatype = _get_dic_str(dic, "DATATYPE", "NMRSPECTRUM")

        # Use universal dic for reliable sw/size if available
        try:
            data_for_udic = data if data.size > 0 else None
            if data_for_udic is not None:
                udic = jdx.guess_udic(dic, data)
                ud0 = udic.get(0, {})
                if sw_hz <= 0:
                    sw_hz = ud0.get("sw", 0.0)
                if obs_freq <= 0:
                    obs_freq = ud0.get("obs", obs_freq)
        except Exception:
            pass

        # Build ppm scale from FIRSTX / LASTX
        ppm_scale = self._build_ppm_scale(dic, len(data), obs_freq)

        params = {
            "sw_hz": sw_hz,
            "obs_freq_mhz": obs_freq,
            "solvent": solvent,
            "label": nucleus,
            "pulseprogram": _get_dic_str(dic, "PULSEPROGRAM", ""),
            "source": "jcampdx",
            "datatype": datatype,
            "title": title,
        }

        return Spectrum(
            fid=np.array([]),
            params=params,
            metadata={"path": file_path, "format": "jcampdx"},
            ppm_scale=ppm_scale,
            processed_data=data,
            is_processed=True,
        )

    def _build_ppm_scale(self, dic: dict, n_points: int,
                         obs_freq: float) -> np.ndarray | None:
        """Build ppm scale from JCAMP-DX FIRSTX/LASTX/XUNITS."""
        if n_points <= 0:
            return None

        firstx = _get_dic_float(dic, "FIRSTX", None)
        lastx = _get_dic_float(dic, "LASTX", None)
        xunits = _get_dic_str(dic, "XUNITS", "PPM").upper()

        if firstx is None or lastx is None:
            return np.linspace(10, 0, n_points)

        is_ppm = (xunits == "PPM")
        if is_ppm:
            return np.linspace(firstx, lastx, n_points)

        # X units in Hz: convert to ppm
        if obs_freq > 0:
            return np.linspace(firstx / obs_freq, lastx / obs_freq, n_points)

        return np.linspace(10, 0, n_points)
