"""Bruker TopSpin format reader (via nmrglue)."""

import os

import numpy as np
import nmrglue as ng

from .base import SpectrumReader
from ..models.spectrum import Spectrum
from .. import FormatError


def _is_experiment_dir(path: str) -> bool:
    """Check if path directly contains Bruker experiment files."""
    return os.path.isdir(path) and (
        os.path.isfile(os.path.join(path, "acqu")) or
        os.path.isfile(os.path.join(path, "acqu2"))
    )


def _find_experiment(path: str) -> str | None:
    """Find a Bruker experiment subdirectory within path.

    Searches one level deep for directories containing acqu/acqu2.
    Returns the first match (preferring lower experiment numbers).
    """
    if not os.path.isdir(path):
        return None
    candidates = []
    for entry in os.listdir(path):
        sub = os.path.join(path, entry)
        if os.path.isdir(sub) and _is_experiment_dir(sub):
            candidates.append(entry)
    if not candidates:
        return None
    # Prefer numeric experiment names, sorted by number
    numeric = []
    for c in candidates:
        try:
            numeric.append((int(c), c))
        except ValueError:
            pass
    if numeric:
        numeric.sort()
        return os.path.join(path, numeric[0][1])
    return os.path.join(path, candidates[0])


class BrukerReader(SpectrumReader):
    """Reads Bruker TopSpin directories.

    Supports two layouts:
      - Direct: path contains acqu/fid (e.g. .../expno/)
      - Nested: path contains expno/ subdirectories (e.g. compound/10/)
    """

    def probe_format(self, path: str) -> bool:
        if _is_experiment_dir(path):
            return True
        return _find_experiment(path) is not None

    def resolve_path(self, path: str) -> str:
        """Resolve the actual experiment path from a potentially nested layout."""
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
        try:
            dic, data = ng.bruker.read(actual_path, read_acqus=True, read_procs=True)
        except Exception as e:
            raise FormatError(f"Failed to read Bruker data from {actual_path}: {e}") from e

        udic = ng.bruker.guess_udic(dic, data)
        params = self._extract_params(udic, dic)
        return Spectrum(
            fid=data,
            params=params,
            metadata={"path": actual_path, "format": "bruker"},
        )

    def _extract_params(self, udic: dict, dic: dict) -> dict:
        """Extract essential acquisition parameters from nmrglue dictionaries."""
        params = {}
        # nmrglue udic is a dict with integer keys for each dimension
        ud0 = None
        if isinstance(udic, list):
            ud0 = udic[0] if len(udic) > 0 else {}
        elif isinstance(udic, dict):
            ud0 = udic.get(0, {})
            if not ud0:
                # Try to find first integer key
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

        # Use SFO1 for more precise observer frequency if available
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
