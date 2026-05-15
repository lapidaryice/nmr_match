"""Reader registry: auto-detect format and dispatch to correct reader."""

from .base import SpectrumReader, SpectrumWriter
from ..models.spectrum import Spectrum
from .. import FormatError


class ReaderRegistry:
    """Auto-discovers registered readers, probes path, returns best match."""

    def __init__(self):
        self._readers: list[SpectrumReader] = []
        self._writers: dict[str, SpectrumWriter] = {}

    def register_reader(self, reader: SpectrumReader) -> None:
        self._readers.append(reader)

    def register_writer(self, fmt: str, writer: SpectrumWriter) -> None:
        self._writers[fmt] = writer

    def detect(self, path: str) -> SpectrumReader:
        """Probe all readers; return first matching. Raises FormatError if none."""
        for reader in self._readers:
            if reader.probe_format(path):
                return reader
        raise FormatError(
            f"Cannot detect NMR format for: {path}. "
            f"Supported readers: {[r.__class__.__name__ for r in self._readers]}"
        )

    def read(self, path: str, fmt: str | None = None, **kwargs) -> Spectrum:
        """Read with explicit format or auto-detect."""
        if fmt:
            matching = [r for r in self._readers
                        if r.__class__.__name__.lower().startswith(fmt.lower())]
            if not matching:
                raise FormatError(f"No reader registered for format: {fmt}")
            reader = matching[0]
        else:
            reader = self.detect(path)
        return reader.read(path, **kwargs)


# Singleton registry
registry = ReaderRegistry()
