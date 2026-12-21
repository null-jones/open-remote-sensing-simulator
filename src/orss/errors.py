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
    "AtmosphereError",
    "BackendResultMismatchError",
    "CacheDirectoryError",
    "CacheEntryPathError",
    "CacheError",
    "CacheKeyError",
    "CacheReentryError",
    "CacheStoreError",
    "CacheStoreWarning",
    "GridMismatchError",
    "InputShapeError",
    "InvalidAnalyticArgumentError",
    "InvalidAtmosphereStateError",
    "InvalidDeltaTError",
    "InvalidGeometryError",
    "InvalidGridError",
    "InvalidHeightError",
    "InvalidLatitudeError",
    "InvalidLongitudeError",
    "InvalidPhysicalInputError",
    "InvalidResponseError",
    "InvalidSkyBasisSpecError",
    "InvalidSolarSpectrumError",
    "InvalidSpectrumError",
    "InvalidTimeError",
    "InvalidVectorError",
    "NaiveDatetimeError",
    "NonFiniteInputError",
    "NonUtcTimezoneError",
    "OrssError",
    "OutputTooLargeError",
    "OutsideAnalyticValidityError",
    "PickleRefusedError",
    "QuantityMismatchError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "SchemaExportError",
    "SkyBasisRegistryError",
    "SolarPositionError",
    "SolarSpectrumFileError",
    "SolarSpectrumFileNotFoundError",
    "SpecError",
    "SpecLoadError",
    "SpecValidationError",
    "SpectralError",
    "SpectrumShapeError",
    "TableConsistencyError",
    "TableShapeError",
    "TableValueError",
    "UnsupportedArrayTypeError",
    "UnsupportedSkyBasisError",
    "YearOutOfRangeError",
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


class AtmosphereError(OrssError, ValueError):
    """Base class for invalid values given to the atmosphere data model
    (:mod:`orss.atmosphere`)."""


class SolarPositionError(AtmosphereError):
    """Base class for invalid values given to the solar position functions
    (:mod:`orss.atmosphere.sun`); part of the atmosphere family."""


class InvalidTimeError(SolarPositionError):
    """A time argument is not a ``datetime`` (or a sequence or array of them)."""


class NaiveDatetimeError(SolarPositionError):
    """A datetime has no timezone; attach UTC explicitly."""


class NonUtcTimezoneError(SolarPositionError):
    """A datetime has a UTC offset other than zero; ORSS rejects it rather than converting."""


class YearOutOfRangeError(SolarPositionError):
    """A year lies outside the validity of the solar position algorithm."""


class InvalidLatitudeError(SolarPositionError):
    """A latitude is outside [-90, 90] degrees."""


class InvalidLongitudeError(SolarPositionError):
    """A longitude is outside [-180, 360] degrees."""


class NonFiniteInputError(SolarPositionError):
    """A numeric input is NaN, infinite or not a real number."""


class InvalidHeightError(SolarPositionError):
    """An observer height is outside the range the solar position algorithm accepts."""


class InvalidDeltaTError(SolarPositionError):
    """A delta T (TT - UT1) is outside the range the solar position algorithm accepts."""


class InputShapeError(SolarPositionError):
    """Array arguments of a solar position function cannot be broadcast together."""


class InvalidVectorError(SolarPositionError):
    """A direction vector does not have shape (..., 3) or has zero length."""


class InvalidAtmosphereStateError(AtmosphereError):
    """An ``AtmosphereState`` field is non-finite, not a real number, or outside its range."""


class InvalidGeometryError(AtmosphereError):
    """A ``SunViewGeometry`` field is non-finite, not a real number, or outside its range."""


class TableShapeError(AtmosphereError):
    """An ``AtmosphereTables`` array does not have the required shape, or the number of
    coefficient rows differs from the number of sky bases."""


class TableValueError(AtmosphereError):
    """An ``AtmosphereTables`` array holds non-finite, negative or out-of-range values."""


class UnsupportedArrayTypeError(TableValueError):
    """A table array is a masked array (its hidden values would be used silently) or a complex
    array (its imaginary part would be dropped); only plain real arrays are accepted."""


class TableConsistencyError(AtmosphereError):
    """Two ``AtmosphereTables`` fields contradict each other: direct irradiance above the
    top-of-atmosphere value, or a two-way product above its un-attenuated counterpart."""


class PickleRefusedError(AtmosphereError):
    """Pickling or unpickling an atmosphere object was refused: a pickle that restores state
    directly (instead of going through the constructor, which validates), or an instance of a
    subclass (which the constructor-based reduction would silently turn into the base class)."""


class CacheError(AtmosphereError):
    """Base class for errors of the atmosphere table cache (:mod:`orss.atmosphere.cache`)."""


class CacheDirectoryError(CacheError):
    """The cache directory path exists and is not a directory, or cannot be created."""


class CacheReentryError(CacheError):
    """``TableCache.get_or_compute`` was called for a key whose computation is already running
    in the same thread (a backend that asks the cache for its own entry): waiting would never
    end."""


class CacheKeyError(CacheError):
    """A cache key input (backend name, version or class) is text that cannot be encoded as
    UTF-8, such as a lone surrogate."""


class CacheStoreError(CacheError):
    """The cache could not write an entry (disk full, permission denied, ...). The original
    ``OSError`` is ``__cause__``; no temporary file is left behind."""


class CacheStoreWarning(UserWarning):
    """``TableCache.get_or_compute`` computed the tables but could not store them; the tables
    were returned. The message names the entry and the cause."""


class CacheEntryPathError(CacheError):
    """A cache entry path is a symbolic link; the cache never follows or replaces one."""


class UnsupportedSkyBasisError(AtmosphereError):
    """A sky basis cannot be rebuilt exactly from its name and spec through the registry of
    :func:`orss.atmosphere.register_sky_basis`: its name is not registered, or the registered
    factory returns something different. Register the basis before building tables with it."""


class SkyBasisRegistryError(AtmosphereError):
    """A sky basis registration is invalid: an empty name, a factory that is not callable, or a
    name that is already registered with a different factory."""


class InvalidSkyBasisSpecError(AtmosphereError):
    """A sky basis spec is not a JSON-serialisable dict, or its factory rejected it."""


class BackendResultMismatchError(CacheError):
    """A backend returned tables whose backend name, version, state, geometry or grid differ
    from the request; nothing is cached."""


class InvalidSolarSpectrumError(AtmosphereError):
    """A solar irradiance spectrum, or the arguments that build one, is invalid."""


class InvalidAnalyticArgumentError(AtmosphereError):
    """An argument of a public function of the analytic backend (``orss.atmosphere.analytic``)
    is outside the range documented for it. The message names the argument and the valid range."""


class OutsideAnalyticValidityError(AtmosphereError):
    """The analytic single-scattering backend was asked for a case outside its stated validity:
    a zenith angle, slant optical depth or wavelength beyond the documented limits."""


class SolarSpectrumFileError(InvalidSolarSpectrumError):
    """A solar irradiance text file is too large, has a malformed line, or has too few rows."""


class SolarSpectrumFileNotFoundError(SolarSpectrumFileError):
    """A solar irradiance text file does not exist or is not a regular file."""
