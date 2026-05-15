"""NMR Match -- Spectral library matching for unknown compound identification."""

__version__ = "0.1.0"


class NmrMatchError(Exception):
    """Base exception for all nmr_match errors."""
    pass


class FormatError(NmrMatchError):
    """Raised when input format cannot be detected or read."""
    pass


class ProcessingError(NmrMatchError):
    """Raised when spectral processing fails."""
    pass


class ExtractionError(NmrMatchError):
    """Raised when feature extraction fails."""
    pass


class LibraryError(NmrMatchError):
    """Raised when library operations fail."""
    pass


class MatchError(NmrMatchError):
    """Raised when matching fails."""
    pass
