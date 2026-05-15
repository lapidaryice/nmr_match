"""Abstract base classes for NMR format readers/writers."""

from abc import ABC, abstractmethod

import numpy as np

from ..models.spectrum import Spectrum


class SpectrumReader(ABC):
    """Abstract interface for reading NMR data from any vendor format."""

    @abstractmethod
    def read(self, path: str, **kwargs) -> Spectrum:
        """Read raw FID and parameters from path."""
        ...

    @abstractmethod
    def probe_format(self, path: str) -> bool:
        """Return True if path is readable by this reader (no full load)."""
        ...


class SpectrumWriter(ABC):
    """Abstract interface for writing processed data back to vendor format."""

    @abstractmethod
    def write(self, spectrum: Spectrum, path: str, **kwargs) -> None:
        ...
