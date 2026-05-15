"""Bruker TopSpin format reader (via nmrglue).

Reads either vendor-processed spectra (pdata/1/1r) when available,
or raw FID data for manual processing. Also parses Bruker peak lists
(peaklist.xml) for TopSpin-level peak data.
"""

import os
import logging
import xml.etree.ElementTree as ET

import numpy as np
import nmrglue as ng

from .base import SpectrumReader
from ..models.spectrum import Spectrum
from ..models.peak import Peak
from .. import FormatError

logger = logging.getLogger(__name__)


def _is_experiment_dir(path: str) -> bool:
    return os.path.isdir(path) and (
        os.path.isfile(os.path.join(path, "acqu")) or
        os.path.isfile(os.path.join(path, "acqu2"))
    )


def _find_experiment(path: str) -> str | None:
    if not os.path.isdir(path):
        return None
    candidates = []
    for entry in os.listdir(path):
        sub = os.path.join(path, entry)
        if os.path.isdir(sub) and _is_experiment_dir(sub):
            candidates.append(entry)
    if not candidates:
        return None
    numeric = [(int(c), c) for c in candidates if c.lstrip("-").isdigit()]
    if numeric:
        numeric.sort()
        return os.path.join(path, numeric[0][1])
    return os.path.join(path, candidates[0])


def _find_processed_data(exp_path: str) -> str | None:
    """Find Bruker processed data directory (pdata/1). Returns path or None."""
    pdata_dir = os.path.join(exp_path, "pdata")
    if not os.path.isdir(pdata_dir):
        return None
    # Prefer lowest processing number
    proc_nums = []
    for entry in os.listdir(pdata_dir):
        sub = os.path.join(pdata_dir, entry)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "1r")):
            try:
                proc_nums.append((int(entry), sub))
            except ValueError:
                proc_nums.append((9999, sub))
    if proc_nums:
        proc_nums.sort()
        return proc_nums[0][1]
    return None


class BrukerReader(SpectrumReader):
    """Reads Bruker TopSpin directories.

    Supports two data paths:
      1. Processed data (pdata/1/1r): already FT'd, phased, referenced.
         Used directly — no processing pipeline needed.
      2. Raw FID (fid + acqu): processed through the nmr_match pipeline.
    """

    def probe_format(self, path: str) -> bool:
        if _is_experiment_dir(path):
            return True
        return _find_experiment(path) is not None

    def resolve_path(self, path: str) -> str:
        if _is_experiment_dir(path):
            return path
        exp = _find_experiment(path)
        if exp is None:
            raise FormatError(
                f"No Bruker experiment (acqu/fid) found in or under: {path}"
            )
        return exp

    def read(self, path: str, **kwargs) -> Spectrum:
        actual_path = self.resolve_path(path)

        # Try processed data first
        proc_path = _find_processed_data(actual_path)
        if proc_path:
            try:
                return self._read_processed(proc_path, actual_path)
            except Exception as e:
                logger.debug(f"Failed to read processed data, falling back to FID: {e}")

        # Fall back to raw FID
        return self._read_raw(actual_path)

    def read_peak_list(self, path: str) -> list[Peak] | None:
        """Read Bruker peaklist.xml from a compound path. Returns None if not found."""
        exp_path = self.resolve_path(path)
        proc_path = _find_processed_data(exp_path)
        if not proc_path:
            return None
        xml_path = os.path.join(proc_path, "peaklist.xml")
        if not os.path.isfile(xml_path):
            return None
        try:
            return self._parse_peaklist_xml(xml_path)
        except Exception as e:
            logger.debug(f"Failed to parse peaklist.xml: {e}")
            return None

    def _parse_peaklist_xml(self, xml_path: str) -> list[Peak]:
        """Parse Bruker peaklist.xml into Peak objects."""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        peaks = []
        for plist in root.findall("PeakList1D"):
            for elem in plist.findall("Peak1D"):
                f1_str = elem.get("F1", "")
                intensity_str = elem.get("intensity", "")
                if not f1_str:
                    continue
                try:
                    shift_ppm = float(f1_str)
                    height = float(intensity_str) if intensity_str else 0.0
                except ValueError:
                    continue
                peaks.append(Peak(shift_ppm=shift_ppm, height=height))
        # Remove duplicates (close peaks)
        if len(peaks) > 1:
            peaks.sort(key=lambda p: p.shift_ppm, reverse=True)
            deduped = [peaks[0]]
            for p in peaks[1:]:
                if abs(p.shift_ppm - deduped[-1].shift_ppm) > 0.0005:
                    deduped.append(p)
            peaks = deduped
        logger.debug(f"Parsed {len(peaks)} peaks from peaklist.xml")
        return peaks

    def _read_processed(self, proc_path: str, exp_path: str) -> Spectrum:
        """Read Bruker processed spectrum (pdata/1/1r)."""
        dic, data = ng.bruker.read_pdata(proc_path)
        procs = dic.get("procs", {})
        acqus = dic.get("acqus", {})

        obs_freq = float(procs.get("SF", acqus.get("SFO1", 400.13)))
        sw_hz = float(procs.get("SW_p", acqus.get("SW_h", 8012.82)))
        si = int(procs.get("SI", len(data)))
        offset_ppm = float(procs.get("OFFSET", sw_hz / obs_freq / 2))

        # Build ppm scale: ppm[i] = OFFSET - i * (SW_p / SF) / (SI - 1)
        sw_ppm = sw_hz / obs_freq
        ppm_scale = np.linspace(offset_ppm, offset_ppm - sw_ppm, si)

        params = {
            "sw_hz": sw_hz,
            "obs_freq_mhz": obs_freq,
            "solvent": acqus.get("SOLVENT", "unknown"),
            "pulseprogram": acqus.get("PULPROG", "unknown"),
            "label": acqus.get("NUC1", "1H"),
            "source": "processed",
        }

        logger.debug(f"Read processed spectrum: {si} pts, "
                     f"ppm range [{ppm_scale[0]:.1f}, {ppm_scale[-1]:.1f}]")

        return Spectrum(
            fid=np.array([]),
            params=params,
            metadata={"path": exp_path, "format": "bruker", "proc_path": proc_path},
            ppm_scale=ppm_scale,
            processed_data=data,
            is_processed=True,
        )

    def _read_raw(self, exp_path: str) -> Spectrum:
        """Read raw Bruker FID for manual processing."""
        try:
            dic, data = ng.bruker.read(exp_path, read_acqus=True, read_procs=True)
        except Exception as e:
            raise FormatError(f"Failed to read Bruker data from {exp_path}: {e}") from e

        udic = ng.bruker.guess_udic(dic, data)
        params = self._extract_params(udic, dic)
        params["source"] = "raw"

        return Spectrum(
            fid=data,
            params=params,
            metadata={"path": exp_path, "format": "bruker"},
            is_processed=False,
        )

    def _extract_params(self, udic: dict, dic: dict) -> dict:
        params = {}
        ud0 = None
        if isinstance(udic, list):
            ud0 = udic[0] if len(udic) > 0 else {}
        elif isinstance(udic, dict):
            ud0 = udic.get(0, {})
            if not ud0:
                for k in sorted(udic.keys()):
                    if isinstance(k, int):
                        ud0 = udic[k]
                        break
        if ud0 is None:
            ud0 = {}

        params["sw_hz"] = ud0.get("sw", 0)
        params["obs_freq_mhz"] = ud0.get("obs", 0)
        params["carrier_hz"] = ud0.get("car", 0)
        params["size"] = ud0.get("size", 0)
        params["label"] = ud0.get("label", "1H")

        acqu = dic.get("acqus", {})
        sfo1 = acqu.get("SFO1", 0)
        if sfo1 and sfo1 > 0:
            params["obs_freq_mhz"] = float(sfo1)
        elif params["obs_freq_mhz"] <= 0:
            bf1 = acqu.get("BF1", 0)
            if bf1 and bf1 > 0:
                params["obs_freq_mhz"] = float(bf1)

        params["solvent"] = acqu.get("SOLVENT", "unknown")
        params["pulseprogram"] = acqu.get("PULPROG", "unknown")
        params["n_scans"] = acqu.get("NS", 0)
        params["temperature"] = acqu.get("TE", 0)

        return params
