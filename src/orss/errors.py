"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.

The spectral core (:mod:`orss.core`) raises subclasses of :class:`SpectralError`,
which also derives from :class:`ValueError` because every one of them reports an
argument with an invalid value.

Material packs (:mod:`orss.materials`) raise subclasses of :class:`MaterialError`.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = [
    "CollectionFormatError",
    "DuplicateCollectionError",
    "GridMismatchError",
    "InvalidGridError",
    "InvalidPhysicalInputError",
    "InvalidResponseError",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "InvalidSpectrumError",
    "MaterialError",
    "MaterialPackFormatError",
    "MixedScaleError",
    "OrssError",
    "OutputTooLargeError",
    "PackExistsError",
    "PackLicenceError",
    "PackLimitError",
    "PackVersionError",
    "PackWriteError",
    "QuantityMismatchError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "SamplingError",
    "SchemaExportError",
    "SpecError",
    "SpecLoadError",
    "SpecValidationError",
    "SpectralError",
    "SpectrumShapeError",
    "UnknownMaterialClassError",
    "UnknownSpectrumError",
    "UnsupportedFormatVersionError",
    "UnusableAxisError",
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


class MaterialError(OrssError):
    """Base class for errors raised by the material-pack builder (:mod:`orss.materials`)."""


class CollectionFormatError(MaterialError, ValueError):
    """An OpenSpecLib collection file does not conform to OpenSpecLib Format v1.

    Attributes:
        rule: the conformance rule of the specification that failed (``"F1"`` to ``"F12"``),
            or ``"limit"`` for a file ORSS refuses to read for size.
        path: the file, as given by the caller.
    """

    def __init__(self, message: str, *, rule: str, path: str) -> None:
        super().__init__(f"{path}: rule {rule}: {message}")
        self.rule = rule
        self.path = path


class UnsupportedFormatVersionError(CollectionFormatError):
    """A collection file declares a ``format_version`` whose major version is not 1."""


class DuplicateCollectionError(MaterialError, ValueError):
    """Two input files hold the same OpenSpecLib collection id (one collection is one file)."""


class UnusableAxisError(MaterialError, ValueError):
    """A spectrum's wavelength axis is not strictly monotonic, is too short, or does not match
    its values (:func:`orss.materials.processing.axis_to_nm`)."""


class InvalidSelectionError(MaterialError, ValueError):
    """A selection, licence policy, class rule or processing option is invalid."""


class MaterialPackFormatError(MaterialError, ValueError):
    """A material pack file is malformed, inconsistent or fails its content checksum."""


class PackExistsError(MaterialError, FileExistsError):
    """Saving a material pack would overwrite an existing file and ``overwrite`` is False."""


class PackWriteError(MaterialError, OSError):
    """Saving a material pack failed in the file system (missing directory, a directory where
    the file should go, permissions, a full disk). The operating-system error is ``__cause__``;
    nothing is left behind."""


class PackVersionError(MaterialPackFormatError):
    """A pack file declares a format version this reader does not read.

    Attributes:
        file_version: the version the file declares.
        reader_version: the version this ORSS reads and writes.
    """

    def __init__(self, message: str, *, file_version: str, reader_version: str) -> None:
        super().__init__(message)
        self.file_version = file_version
        self.reader_version = reader_version


class PackLimitError(MaterialPackFormatError):
    """A pack file is larger than a :class:`~orss.materials.pack.PackLimits` bound; it was
    refused before its data was decoded.

    Attributes:
        limit: the name of the :class:`~orss.materials.pack.PackLimits` field that was exceeded.
        value: the size the file declares or contains.
        bound: the limit in force.
    """

    def __init__(self, message: str, *, limit: str, value: int, bound: int) -> None:
        super().__init__(message)
        self.limit = limit
        self.value = value
        self.bound = bound


class PackLicenceError(MaterialPackFormatError):
    """A spectrum in a pack file is not admitted by the pack's recorded licence policy, its
    recorded licence basis is not what that policy returns, or the caller's policy refuses it.

    Attributes:
        spectrum_id: the first offending spectrum.
    """

    def __init__(self, message: str, *, spectrum_id: str) -> None:
        super().__init__(message)
        self.spectrum_id = spectrum_id


class UnknownMaterialClassError(MaterialError, KeyError):
    """A material pack has no class of the requested name."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class UnknownSpectrumError(MaterialError, KeyError):
    """A material pack holds no spectrum with the requested id."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class InvalidRunRequestError(MaterialError, ValueError):
    """The arguments of :meth:`~orss.materials.MaterialPack.for_run` (the run grid, the needed
    wavelengths, the ranges to leave out or the fill option) are invalid or cannot be met: for
    example a needed range outside the pack's grid or the run grid, or nothing left to need."""


class SamplingError(MaterialError, ValueError):
    """Class sampling cannot be done as asked: invalid options or weights, or a class with no
    usable spectrum."""


class MixedScaleError(SamplingError):
    """A class holds spectra of more than one measurement scale (``sample`` and ``canopy``)
    and the caller chose neither a scale nor mixing.

    Attributes:
        class_name: the class.
        scales: its scales with the number of spectra of each.
    """

    def __init__(self, message: str, *, class_name: str, scales: dict[str, int]) -> None:
        super().__init__(message)
        self.class_name = class_name
        self.scales = scales
