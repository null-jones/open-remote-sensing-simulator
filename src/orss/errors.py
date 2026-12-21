"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.

The spectral core (:mod:`orss.core`) raises subclasses of :class:`SpectralError`,
which also derives from :class:`ValueError` because every one of them reports an
argument with an invalid value.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = [
    "BandCoverageError",
    "GridMismatchError",
    "InstrumentError",
    "InstrumentOutputTooLargeError",
    "InstrumentShapeError",
    "InvalidGridError",
    "InvalidInstrumentParameterError",
    "InvalidPhysicalInputError",
    "InvalidResponseError",
    "InvalidSignalError",
    "InvalidSpectrumError",
    "MissingApertureError",
    "OrssError",
    "OutputTooLargeError",
    "QuantityMismatchError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "SchemaExportError",
    "SpecError",
    "SpecLoadError",
    "SpecValidationError",
    "SpectralError",
    "SpectrumShapeError",
]


class OrssError(Exception):
    """Base class for all errors raised by ORSS."""


class SpecError(OrssError):
    """A spec document is invalid. ``issues`` lists every problem found, in a stable order."""

    def __init__(self, issues: "Iterable[Issue]") -> None:
        self.issues: tuple[Issue, ...] = tuple(issues)
        count = len(self.issues)
        lines = [f"{count} problem{'s' if count != 1 else ''} found:"]
        lines += [f"  - {issue}" for issue in self.issues[:20]]
        if count > 20:
            lines.append(f"  ... and {count - 20} more")
        super().__init__("\n".join(lines))


class SpecLoadError(SpecError):
    """The text of a spec document could not be read (syntax, size, depth, duplicate keys)."""


class SpecValidationError(SpecError):
    """A spec document was read but does not satisfy its schema or its cross-document rules."""


class SchemaExportError(OrssError):
    """JSON Schema files could not be written or checked (for example an unusable directory)."""


class SpectralError(OrssError, ValueError):
    """Base class for invalid values given to the spectral core (:mod:`orss.core`)."""


class InvalidGridError(SpectralError):
    """A wavelength grid is empty, has one point, is not 1-D, or is not finite, positive and
    strictly increasing; or ``SpectralGrid.regular`` got an inconsistent start, stop and step."""


class GridMismatchError(SpectralError):
    """Two spectral objects that must share a wavelength grid do not.

    ORSS never resamples implicitly: call ``orss.core.interpolate`` or ``orss.core.rebin``.
    """


class SpectrumShapeError(SpectralError):
    """An array's trailing dimension does not equal the number of grid wavelengths."""


class InvalidSpectrumError(SpectralError):
    """Spectral values are not real numbers or contain infinities (NaN is allowed: it marks
    a missing value)."""


class QuantityMismatchError(SpectralError):
    """Arithmetic between two spectra whose quantities cannot be combined that way."""


class InvalidResponseError(SpectralError):
    """A spectral response function is ill-defined: non-positive or non-finite FWHM or
    truncation, non-finite centre, or a tabulated response that is negative, non-finite or
    zero everywhere."""


class ResponseOutsideGridError(SpectralError):
    """A spectral response function has no part inside the wavelength grid's span."""


class ResponseTruncatedError(SpectralError):
    """A spectral response is cut by an end of the grid so that less than the required
    fraction (``min_coverage``) of its integral lies on the grid."""


class ResponseUndersampledError(SpectralError):
    """The grid does not resolve a spectral response: no grid wavelength falls where it is
    positive, or the band's realised centre or width on the grid differs from the
    response's by more than the guard tolerances."""


class OutputTooLargeError(SpectralError):
    """An array operation would allocate more output than its ``max_output_bytes`` limit;
    process the input in tiles (for example by rows) and call the function once per tile."""


class InvalidPhysicalInputError(SpectralError):
    """A wavelength, wavenumber or temperature is non-finite or not strictly positive."""


class InstrumentError(OrssError):
    """Base class for errors raised by the instrument model (:mod:`orss.instrument`)."""


class BandCoverageError(InstrumentError, ValueError):
    """A band is cut by the edge of the wavelength grid, so the radiance beyond the grid, which
    the band integral needs, is unknown. Extend the grid to cover the whole band."""


class MissingApertureError(InstrumentError):
    """Radiance cannot be converted to electrons because ``optics.aperture_diameter_mm`` is
    not set in the sensor document; the entrance-pupil area is part of the radiometric
    equation."""


class InvalidInstrumentParameterError(InstrumentError, ValueError):
    """A detector, optics or noise parameter given to the instrument model has an invalid
    value (non-finite, out of its physical range, or of the wrong type)."""


class InstrumentShapeError(InstrumentError, ValueError):
    """An array given to the instrument model has the wrong shape: a radiance cube whose
    last axis is not the grid's, or a fixed-pattern map that does not broadcast to the
    signal."""


class InvalidSignalError(InstrumentError, ValueError):
    """A signal given to the noise stage is not finite and non-negative (NaN marks a missing
    value and cannot be given a Poisson distribution), or is too large to sample."""


class InstrumentOutputTooLargeError(InstrumentError, OutputTooLargeError):
    """An instrument-model call would allocate more output than its ``max_output_bytes`` limit
    (a digital-number cube, its validity mask or a fixed-pattern map). The message names the
    size and the limit; process the scene in row blocks with
    :func:`orss.instrument.simulate_dn_block` or raise ``max_output_bytes``."""
