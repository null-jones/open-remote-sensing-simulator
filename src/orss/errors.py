"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.

The spectral core (:mod:`orss.core`) raises subclasses of :class:`SpectralError`,
which also derives from :class:`ValueError` because every one of them reports an
argument with an invalid value.

Product I/O (:mod:`orss.io`) raises subclasses of :class:`ProductError`: invalid
containers and options (:class:`InvalidProductError`, also a ``ValueError``), unsafe
or occupied write targets, failed writes, and files that a reader refuses
(:class:`ProductReadError` and its subclasses). Readers never let a bare library
exception escape.
Material packs (:mod:`orss.materials`) raise subclasses of :class:`MaterialError`.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = [
    "AssemblyError",
    "AssemblyMismatchError",
    "AtmosphereError",
    "BackendResultMismatchError",
    "BandCoverageError",
    "CacheDirectoryError",
    "CacheEntryPathError",
    "CacheError",
    "CacheKeyError",
    "CacheReentryError",
    "CacheStoreError",
    "CacheStoreWarning",
    "CollectionFormatError",
    "CompressedChunkError",
    "CorruptProductError",
    "DuplicateCollectionError",
    "GridMismatchError",
    "InputShapeError",
    "InstrumentError",
    "InstrumentOutputTooLargeError",
    "InstrumentShapeError",
    "InvalidAnalyticArgumentError",
    "InvalidAtmosphereStateError",
    "InvalidBuildRequestError",
    "InvalidDeltaTError",
    "InvalidGeometryError",
    "InvalidGridError",
    "InvalidHeightError",
    "InvalidInstrumentParameterError",
    "InvalidLatitudeError",
    "InvalidLongitudeError",
    "InvalidPhysicalInputError",
    "InvalidProductError",
    "InvalidResponseError",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "InvalidSignalError",
    "InvalidSkyBasisSpecError",
    "InvalidSolarSpectrumError",
    "InvalidSpectrumError",
    "InvalidTimeError",
    "InvalidTransferError",
    "InvalidVectorError",
    "LimitExceededError",
    "MaterialError",
    "MaterialPackFormatError",
    "MissingApertureError",
    "MissingChunkError",
    "MissingDataError",
    "MissingProvenanceError",
    "MixedScaleError",
    "NaiveDatetimeError",
    "NonFiniteInputError",
    "NonUtcTimezoneError",
    "OrssError",
    "OutputTooLargeError",
    "OutsideAnalyticValidityError",
    "PackExistsError",
    "PackIntegrityError",
    "PackLicenceError",
    "PackLimitError",
    "PackNotFoundError",
    "PackVersionError",
    "PackWriteError",
    "PickleRefusedError",
    "ProductAccessError",
    "ProductClosedError",
    "ProductError",
    "ProductNotFoundError",
    "ProductReadError",
    "ProductWriteError",
    "QuantityMismatchError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "SamplingError",
    "SchemaExportError",
    "SkyBasisRegistryError",
    "SolarPositionError",
    "SolarSpectrumFileError",
    "SolarSpectrumFileNotFoundError",
    "SourceOverwriteError",
    "SpecError",
    "SpecLoadError",
    "SpecValidationError",
    "SpectralError",
    "SpectrumShapeError",
    "StoreChangedError",
    "TableConsistencyError",
    "TableShapeError",
    "TableValueError",
    "TargetExistsError",
    "TruncatedDataError",
    "UnknownMaterialClassError",
    "UnknownMetadataKeyError",
    "UnknownSpectrumError",
    "UnphysicalEnvironmentError",
    "UnreplaceableTargetError",
    "UnsafePathError",
    "UnsupportedArrayTypeError",
    "UnsupportedCodecError",
    "UnsupportedFormatVersionError",
    "UnsupportedProductError",
    "UnsupportedSkyBasisError",
    "UnusableAxisError",
    "WorkingDirectoryTargetError",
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


# ---------------------------------------------------------------------- product I/O


class ProductError(OrssError):
    """Base class for errors raised by product I/O (:mod:`orss.io`)."""


class InvalidProductError(ProductError, ValueError):
    """A product, layer, band table, provenance block or writer/quick-look option has an
    invalid value (the message names the field and what would be valid)."""


class MissingProvenanceError(InvalidProductError):
    """A writer was given a product without provenance; every written product needs one."""


class UnsafePathError(ProductError):
    """A path is refused for safety: a symlink, a name that is not a single plain file name,
    a location outside the given directory, or a non-regular file where a file is needed."""


class TargetExistsError(ProductError):
    """The write target already exists and ``overwrite`` was not requested, or it exists as
    a different kind of object (a file where a directory is needed, or the reverse)."""


class UnreplaceableTargetError(TargetExistsError):
    """``overwrite=True`` was given but the existing target is not recognisably an ORSS product
    of the format being written (another kind of directory, a product of the other format, a
    directory with extra entries). The writer refuses so that it never deletes user data;
    nothing was changed."""


class WorkingDirectoryTargetError(UnsafePathError):
    """The write target is, or contains, the current working directory; replacing it would pull
    the directory out from under the process. Nothing was written."""


class ProductWriteError(ProductError):
    """Writing failed for an operating-system reason (permissions, disk full, ...). The
    partial output has been removed and any existing target left untouched."""


class ProductReadError(ProductError):
    """Base class for files and stores that a reader refuses."""


class ProductAccessError(ProductReadError):
    """The operating system refused or failed a read (no permission to search a directory,
    an I/O error); the original ``OSError`` is the ``__cause__``."""


class ProductNotFoundError(ProductReadError):
    """The file or store to read does not exist."""


class CorruptProductError(ProductReadError):
    """A file or store is malformed or inconsistent: a header that does not parse, a size
    that does not match the header, missing or damaged chunks, invalid metadata."""


class LimitExceededError(ProductReadError):
    """A file declares dimensions or sizes beyond the reader's limits (``orss.io.ReadLimits``);
    nothing was allocated."""


class UnsupportedProductError(ProductReadError):
    """A well-formed file uses a feature this reader does not support (a data type, a
    wavelength unit, a newer format version)."""


class UnknownMetadataKeyError(UnsupportedProductError):
    """A Zarr metadata document has a key outside the allow-list (for example
    ``consolidated_metadata``, which would replace the documents the reader validated). The
    message names the key and the document."""


class UnsupportedCodecError(UnsupportedProductError):
    """A Zarr array declares a codec chain other than the one ORSS writes (``bytes``, ``zstd``,
    ``crc32c``), for example ``sharding_indexed``."""


class MissingDataError(CorruptProductError):
    """A product's metadata is there but the data it describes is not: an ENVI bundle or header
    whose data file is absent, or (as :class:`MissingChunkError`) a Zarr chunk. Raised alike by
    both readers; catch this class for "incomplete product"."""


class MissingChunkError(MissingDataError):
    """A chunk file of a Zarr layer is absent. ORSS writes every chunk, so an absent chunk is
    never read as the fill value."""


class CompressedChunkError(CorruptProductError):
    """A Zarr chunk's compressed frame is not exactly one zstd frame that declares the chunk's
    decoded size (a decompression bomb, an unsized or concatenated frame, a skippable frame)."""


class StoreChangedError(ProductReadError):
    """The Zarr store that a lazy layer was opened from has been replaced, deleted or edited
    since it was opened, so reading would return data that does not belong to the opened
    product."""


class ProductClosedError(ProductReadError):
    """A layer of a lazy product was read after the product was closed (``close()`` or leaving
    its ``with`` block). Reopen the store with ``read_zarr``."""


class TruncatedDataError(CorruptProductError):
    """Data ends before the metadata says it should: an ENVI data file shorter than its header
    declares, or a Zarr chunk cut short. Raised alike by both readers."""


class SourceOverwriteError(TargetExistsError):
    """A writer was asked to write a lazy product over the very store it reads from. The source
    would be replaced while it is being read; nothing was written. Write to another name and
    rename it afterwards."""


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
    :func:`orss.instrument.simulate_dn_block` or raise ``max_output_bytes``.

    Through :class:`OutputTooLargeError` this is also a :class:`SpectralError` (and a
    ``ValueError``), because the spectral core's own tests require ``OutputTooLargeError`` to be
    a ``SpectralError``, so the base was not moved. Catch :class:`InstrumentError` or
    :class:`OrssError` to handle instrument-model errors only."""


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


class PackNotFoundError(MaterialError, FileNotFoundError):
    """There is no pack file at the path given to :meth:`~orss.materials.MaterialPack.load`.
    Distinct from :class:`MaterialPackFormatError`: nothing was read, so nothing is corrupt."""


class PackIntegrityError(MaterialPackFormatError):
    """A pack file's content hash is not the ``expected_sha256`` the caller passed to
    :meth:`~orss.materials.MaterialPack.load`: it is not the pack the caller meant to read.

    Attributes:
        expected: the hash the caller expected.
        found: the hash the file records.
    """

    def __init__(self, message: str, *, expected: str, found: str) -> None:
        super().__init__(message)
        self.expected = expected
        self.found = found


class InvalidBuildRequestError(MaterialError, ValueError):
    """A material-pack build request (selection, processing options, class rules, licence
    policy) is invalid or does not parse. ``issues`` lists every problem with its field path
    and what would be valid."""

    def __init__(self, message: str, *, issues: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.issues = issues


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


class AssemblyError(OrssError, ValueError):
    """Base class for errors of radiance assembly (:mod:`orss.render`)."""


class InvalidTransferError(AssemblyError):
    """A :class:`~orss.render.transfer.TransferBlock` has a wrong shape, offset, wavelength grid
    or value (infinite or negative; NaN is allowed and means missing)."""


class AssemblyMismatchError(AssemblyError):
    """Blocks, tables or environment do not belong together (sky bases, wavelength grids,
    image coverage, tables hash), or the tables' grid lies outside the transfer grid."""


class UnphysicalEnvironmentError(AssemblyError):
    """The product of spherical albedo and environment reflectance is 1 or more, so the
    surface-atmosphere coupling series does not converge."""
