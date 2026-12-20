"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.

The spectral core (:mod:`orss.core`) raises subclasses of :class:`SpectralError`,
which also derives from :class:`ValueError` because every one of them reports an
argument with an invalid value.
"""

__all__ = [
    "AtmosphereError",
    "GridMismatchError",
    "InvalidAtmosphereStateError",
    "InvalidGeometryError",
    "InvalidGridError",
    "InvalidPhysicalInputError",
    "InvalidResponseError",
    "InvalidSolarSpectrumError",
    "InvalidSpectrumError",
    "OrssError",
    "QuantityMismatchError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "SolarSpectrumFileError",
    "SolarSpectrumFileNotFoundError",
    "SpectralError",
    "SpectrumShapeError",
    "TableConsistencyError",
    "TableShapeError",
    "TableValueError",
]


class OrssError(Exception):
    """Base class for all errors raised by ORSS."""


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


class InvalidPhysicalInputError(SpectralError):
    """A wavelength, wavenumber or temperature is non-finite or not strictly positive."""


class AtmosphereError(OrssError, ValueError):
    """Base class for invalid values given to the atmosphere data model
    (:mod:`orss.atmosphere`)."""


class InvalidAtmosphereStateError(AtmosphereError):
    """An ``AtmosphereState`` field is non-finite, not a real number, or outside its range."""


class InvalidGeometryError(AtmosphereError):
    """A ``SunViewGeometry`` field is non-finite, not a real number, or outside its range."""


class TableShapeError(AtmosphereError):
    """An ``AtmosphereTables`` array does not have the required shape, or the number of
    coefficient rows differs from the number of sky bases."""


class TableValueError(AtmosphereError):
    """An ``AtmosphereTables`` array holds non-finite, negative or out-of-range values."""


class TableConsistencyError(AtmosphereError):
    """Two ``AtmosphereTables`` fields contradict each other: direct irradiance above the
    top-of-atmosphere value, or a two-way product above its un-attenuated counterpart."""


class InvalidSolarSpectrumError(AtmosphereError):
    """A solar irradiance spectrum, or the arguments that build one, is invalid."""


class SolarSpectrumFileError(InvalidSolarSpectrumError):
    """A solar irradiance text file is too large, has a malformed line, or has too few rows."""


class SolarSpectrumFileNotFoundError(SolarSpectrumFileError):
    """A solar irradiance text file does not exist or is not a regular file."""
