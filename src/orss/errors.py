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

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = [
    "AssemblyError",
    "AssemblyMismatchError",
    "AssetLibraryError",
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
    "CorruptJobStateError",
    "CorruptProductError",
    "CorruptRevisionError",
    "DataBusyError",
    "DataCancelledError",
    "DataDownloadError",
    "DataError",
    "DataSpaceError",
    "DataVerificationError",
    "DatasetExistsError",
    "DiskSpaceError",
    "DocumentEditedError",
    "DocumentNotFoundError",
    "DraftNotFoundError",
    "DuplicateCollectionError",
    "DuplicateModelError",
    "ElevationFileError",
    "ElevationHashError",
    "ElevationLimitError",
    "FrameOutsideTerrainError",
    "GasBuildError",
    "GasError",
    "GasFitError",
    "GeoError",
    "GridMismatchError",
    "HandEditNotDiscardableError",
    "IdempotencyConflictError",
    "InputShapeError",
    "InstrumentError",
    "InstrumentOutputTooLargeError",
    "InstrumentShapeError",
    "InvalidAnalyticArgumentError",
    "InvalidArgumentError",
    "InvalidAtmosphereStateError",
    "InvalidBuildRequestError",
    "InvalidCursorError",
    "InvalidDeltaTError",
    "InvalidDocumentNameError",
    "InvalidGasArgumentError",
    "InvalidGasProfileError",
    "InvalidGasTableError",
    "InvalidGeoValueError",
    "InvalidGeometryError",
    "InvalidGridError",
    "InvalidHeightError",
    "InvalidInstrumentParameterError",
    "InvalidJobParametersError",
    "InvalidJobRequestError",
    "InvalidLatitudeError",
    "InvalidLongitudeError",
    "InvalidPatchError",
    "InvalidPhysicalInputError",
    "InvalidProductError",
    "InvalidProgressError",
    "InvalidProjectError",
    "InvalidRecipeParameterError",
    "InvalidResponseError",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "InvalidSignalError",
    "InvalidSkyBasisSpecError",
    "InvalidSolarSpectrumError",
    "InvalidSpectrumError",
    "InvalidSurfaceParameterError",
    "InvalidTimeError",
    "InvalidTransferError",
    "InvalidVectorError",
    "JobCancelledError",
    "JobError",
    "JobNotFinishedError",
    "JobStorageError",
    "LimitExceededError",
    "MaterialError",
    "MaterialPackFormatError",
    "MeshFormatError",
    "MissingApertureError",
    "MissingChunkError",
    "MissingDataError",
    "MissingProvenanceError",
    "MixedScaleError",
    "ModelArchiveError",
    "ModelsMissingError",
    "NaiveDatetimeError",
    "NonFiniteInputError",
    "NonUtcTimezoneError",
    "NothingMadeError",
    "OperationRegistrationError",
    "OrssError",
    "OsmError",
    "OsmFileError",
    "OsmFormatError",
    "OsmIncompleteError",
    "OsmLimitError",
    "OutputTooLargeError",
    "OutsideAnalyticValidityError",
    "OutsideGasTableError",
    "OutsideProjectionError",
    "OutsideTerrainError",
    "PackExistsError",
    "PackIntegrityError",
    "PackLicenceError",
    "PackLimitError",
    "PackNotFoundError",
    "PackVersionError",
    "PackWriteError",
    "PatchError",
    "PatchPathError",
    "PatchTestFailedError",
    "PickleRefusedError",
    "PlaceMapError",
    "PreviewNotAvailableError",
    "ProductAccessError",
    "ProductClosedError",
    "ProductError",
    "ProductNotFoundError",
    "ProductReadError",
    "ProductWriteError",
    "ProjectBusyError",
    "ProjectError",
    "ProjectExistsError",
    "ProjectIOError",
    "ProjectNotEmptyError",
    "ProjectNotFoundError",
    "QuantityMismatchError",
    "RenderError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "RevisionConflictError",
    "RevisionNotFoundError",
    "RunOutputError",
    "RunRequestError",
    "RunResourceError",
    "SamplingError",
    "SceneBuildError",
    "SceneEmptyError",
    "SceneTooLargeError",
    "SchemaExportError",
    "SiteChangedError",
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
    "StarterPackDataError",
    "StoreChangedError",
    "StudioError",
    "SurfaceError",
    "TableConsistencyError",
    "TableShapeError",
    "TableValueError",
    "TargetExistsError",
    "TerrainBankError",
    "TerrainError",
    "TerrainUnsupportedError",
    "TruncatedDataError",
    "UnknownDataError",
    "UnknownDatasetKindError",
    "UnknownExampleError",
    "UnknownJobError",
    "UnknownMaterialClassError",
    "UnknownMetadataKeyError",
    "UnknownModelError",
    "UnknownOperationError",
    "UnknownPresetError",
    "UnknownSchemaError",
    "UnknownSpectrumError",
    "UnphysicalEnvironmentError",
    "UnreplaceableTargetError",
    "UnsafeJobOutputError",
    "UnsafePathError",
    "UnsupportedArrayTypeError",
    "UnsupportedCodecError",
    "UnsupportedFileSystemError",
    "UnsupportedFormatVersionError",
    "UnsupportedProductError",
    "UnsupportedProjectVersionError",
    "UnsupportedSkyBasisError",
    "UnusableAxisError",
    "UploadNotFoundError",
    "UploadRefusedError",
    "UploadStateError",
    "ViewTooLargeError",
    "WorkingDirectoryTargetError",
    "YearOutOfRangeError",
]


class OrssError(Exception):
    """Base class for all errors raised by ORSS.

    Every subclass has a stable machine-readable ``code`` (snake_case; the table is in
    ``docs/guides/error-codes.md``) and may carry structured data in :attr:`details`;
    :func:`orss.services.errors_info.error_info` turns any of them into a serialisable model.
    """

    code: str = "orss_error"

    @property
    def details(self) -> dict[str, object]:
        """Structured data about the failure for programs (JSON-compatible); empty by default."""
        return {}


class SpecError(OrssError):
    """A spec document is invalid. ``issues`` lists every problem found, in a stable order."""

    code = "spec_error"

    def __init__(self, issues: "Iterable[Issue]") -> None:
        self.issues: tuple[Issue, ...] = tuple(issues)
        count = len(self.issues)
        lines = [f"{count} problem{'s' if count != 1 else ''} found:"]
        # errors first: a list cut short must not hide them behind warnings
        listed = sorted(self.issues, key=lambda i: getattr(i, "severity", "error") != "error")
        lines += [f"  - {issue}" for issue in listed[:20]]
        if count > 20:
            lines.append(f"  ... and {count - 20} more")
        super().__init__("\n".join(lines))


class SpecLoadError(SpecError):
    """The text of a spec document could not be read (syntax, size, depth, duplicate keys)."""

    code = "spec_load"


class SpecValidationError(SpecError):
    """A spec document was read but does not satisfy its schema or its cross-document rules."""

    code = "spec_validation"


class SchemaExportError(OrssError):
    """JSON Schema files could not be written or checked (for example an unusable directory)."""

    code = "schema_export_error"


class MeshFormatError(OrssError, ValueError):
    """A mesh file cannot be read for its material names or its extent."""

    code = "mesh_format"


class ViewTooLargeError(OrssError, ValueError):
    """A scene is too large to draw in the 3D view; the message says what to change. The
    simulation is not affected.
    """

    code = "view_too_large"


class SceneTooLargeError(OrssError, ValueError):
    """A scene built from a map is beyond the limits of a scene; use a smaller area."""

    code = "osm_scene_too_large"


class SceneEmptyError(OrssError, ValueError):
    """Nothing is mapped where a scene was asked for. Check the bbox, or allow an empty scene."""

    code = "osm_scene_empty"


class SceneBuildError(OrssError, ValueError):
    """A scene built from a map fails a check that is not about its size: a map element gives
    something a scene cannot hold, or the builder is wrong."""

    code = "osm_scene_invalid"


class PlaceMapError(OrssError, ValueError):
    """A map file that a scene of a place was to be made from cannot be used: not there, not a
    regular file, too large or changed since it was kept."""

    code = "place_map"


class UploadRefusedError(OrssError, ValueError):
    """A file sent in pieces is not taken: too large, not as large as said, or a piece that is
    not the size of a piece. What had arrived is removed."""

    code = "upload_refused"


class UploadStateError(OrssError, ValueError):
    """A piece or a finish that does not fit what has arrived, or too many uploads at once."""

    code = "upload_state"


class UploadNotFoundError(OrssError, LookupError):
    """There is no such upload: it was finished, cancelled, refused or left too long."""

    code = "upload_not_found"


class SpectralError(OrssError, ValueError):
    """Base class for invalid values given to the spectral core (:mod:`orss.core`)."""

    code = "spectral_error"


class InvalidGridError(SpectralError):
    """A wavelength grid is empty, has one point, is not 1-D, or is not finite, positive and
    strictly increasing; or ``SpectralGrid.regular`` got an inconsistent start, stop and step."""

    code = "invalid_grid"


class GridMismatchError(SpectralError):
    """Two spectral objects that must share a wavelength grid do not.

    ORSS never resamples implicitly: call ``orss.core.interpolate`` or ``orss.core.rebin``.
    """

    code = "grid_mismatch"


class SpectrumShapeError(SpectralError):
    """An array's trailing dimension does not equal the number of grid wavelengths."""

    code = "spectrum_shape"


class InvalidSpectrumError(SpectralError):
    """Spectral values are not real numbers or contain infinities (NaN is allowed: it marks
    a missing value)."""

    code = "invalid_spectrum"


class QuantityMismatchError(SpectralError):
    """Arithmetic between two spectra whose quantities cannot be combined that way."""

    code = "quantity_mismatch"


class InvalidResponseError(SpectralError):
    """A spectral response function is ill-defined: non-positive or non-finite FWHM or
    truncation, non-finite centre, or a tabulated response that is negative, non-finite or
    zero everywhere."""

    code = "invalid_response"


class ResponseOutsideGridError(SpectralError):
    """A spectral response function has no part inside the wavelength grid's span."""

    code = "response_outside_grid"


class ResponseTruncatedError(SpectralError):
    """A spectral response is cut by an end of the grid so that less than the required
    fraction (``min_coverage``) of its integral lies on the grid."""

    code = "response_truncated"


class ResponseUndersampledError(SpectralError):
    """The grid does not resolve a spectral response: no grid wavelength falls where it is
    positive, or the band's realised centre or width on the grid differs from the
    response's by more than the guard tolerances."""

    code = "response_undersampled"


class OutputTooLargeError(SpectralError):
    """An array operation would allocate more output than its ``max_output_bytes`` limit;
    process the input in tiles (for example by rows) and call the function once per tile."""

    code = "output_too_large"


class InvalidPhysicalInputError(SpectralError):
    """A wavelength, wavenumber or temperature is non-finite or not strictly positive."""

    code = "invalid_physical_input"


# ---------------------------------------------------------------------- product I/O


class ProductError(OrssError):
    """Base class for errors raised by product I/O (:mod:`orss.io`)."""

    code = "product_error"


class InvalidProductError(ProductError, ValueError):
    """A product, layer, band table, provenance block or writer/quick-look option has an
    invalid value (the message names the field and what would be valid)."""

    code = "invalid_product"


class MissingProvenanceError(InvalidProductError):
    """A writer was given a product without provenance; every written product needs one."""

    code = "missing_provenance"


class UnsafePathError(ProductError):
    """A path is refused for safety: a symlink, a name that is not a single plain file name,
    a location outside the given directory, or a non-regular file where a file is needed."""

    code = "unsafe_path"


class TargetExistsError(ProductError):
    """The write target already exists and ``overwrite`` was not requested, or it exists as
    a different kind of object (a file where a directory is needed, or the reverse)."""

    code = "target_exists"


class UnreplaceableTargetError(TargetExistsError):
    """``overwrite=True`` was given but the existing target is not recognisably an ORSS product
    of the format being written (another kind of directory, a product of the other format, a
    directory with extra entries). The writer refuses so that it never deletes user data;
    nothing was changed."""

    code = "unreplaceable_target"


class WorkingDirectoryTargetError(UnsafePathError):
    """The write target is, or contains, the current working directory; replacing it would pull
    the directory out from under the process. Nothing was written."""

    code = "working_directory_target"


class ProductWriteError(ProductError):
    """Writing failed for an operating-system reason (permissions, disk full, ...). The
    partial output has been removed and any existing target left untouched."""

    code = "product_write"


class ProductReadError(ProductError):
    """Base class for files and stores that a reader refuses."""

    code = "product_read"


class ProductAccessError(ProductReadError):
    """The operating system refused or failed a read (no permission to search a directory,
    an I/O error); the original ``OSError`` is the ``__cause__``."""

    code = "product_access"


class ProductNotFoundError(ProductReadError):
    """The file or store to read does not exist."""

    code = "product_not_found"


class CorruptProductError(ProductReadError):
    """A file or store is malformed or inconsistent: a header that does not parse, a size
    that does not match the header, missing or damaged chunks, invalid metadata."""

    code = "corrupt_product"


class LimitExceededError(ProductReadError):
    """A file declares dimensions or sizes beyond the reader's limits (``orss.io.ReadLimits``);
    nothing was allocated."""

    code = "limit_exceeded"


class UnsupportedProductError(ProductReadError):
    """A well-formed file uses a feature this reader does not support (a data type, a
    wavelength unit, a newer format version)."""

    code = "unsupported_product"


class UnknownMetadataKeyError(UnsupportedProductError):
    """A Zarr metadata document has a key outside the allow-list (for example
    ``consolidated_metadata``, which would replace the documents the reader validated). The
    message names the key and the document."""

    code = "unknown_metadata_key"


class UnsupportedCodecError(UnsupportedProductError):
    """A Zarr array declares a codec chain other than the one ORSS writes (``bytes``, ``zstd``,
    ``crc32c``), for example ``sharding_indexed``."""

    code = "unsupported_codec"


class MissingDataError(CorruptProductError):
    """A product's metadata is there but the data it describes is not: an ENVI bundle or header
    whose data file is absent, or (as :class:`MissingChunkError`) a Zarr chunk. Raised alike by
    both readers; catch this class for "incomplete product"."""

    code = "missing_data"


class MissingChunkError(MissingDataError):
    """A chunk file of a Zarr layer is absent. ORSS writes every chunk, so an absent chunk is
    never read as the fill value."""

    code = "missing_chunk"


class CompressedChunkError(CorruptProductError):
    """A Zarr chunk's compressed frame is not exactly one zstd frame that declares the chunk's
    decoded size (a decompression bomb, an unsized or concatenated frame, a skippable frame)."""

    code = "compressed_chunk"


class StoreChangedError(ProductReadError):
    """The Zarr store that a lazy layer was opened from has been replaced, deleted or edited
    since it was opened, so reading would return data that does not belong to the opened
    product."""

    code = "store_changed"


class ProductClosedError(ProductReadError):
    """A layer of a lazy product was read after the product was closed (``close()`` or leaving
    its ``with`` block). Reopen the store with ``read_zarr``."""

    code = "product_closed"


class TruncatedDataError(CorruptProductError):
    """Data ends before the metadata says it should: an ENVI data file shorter than its header
    declares, or a Zarr chunk cut short. Raised alike by both readers."""

    code = "truncated_data"


class SourceOverwriteError(TargetExistsError):
    """A writer was asked to write a lazy product over the very store it reads from. The source
    would be replaced while it is being read; nothing was written. Write to another name and
    rename it afterwards."""

    code = "source_overwrite"


class InstrumentError(OrssError):
    """Base class for errors raised by the instrument model (:mod:`orss.instrument`)."""

    code = "instrument_error"


class BandCoverageError(InstrumentError, ValueError):
    """A band is cut by the edge of the wavelength grid, so the radiance beyond the grid, which
    the band integral needs, is unknown. Extend the grid to cover the whole band."""

    code = "band_coverage"


class MissingApertureError(InstrumentError):
    """Radiance cannot be converted to electrons because ``optics.aperture_diameter_mm`` is
    not set in the sensor document; the entrance-pupil area is part of the radiometric
    equation."""

    code = "missing_aperture"


class InvalidInstrumentParameterError(InstrumentError, ValueError):
    """A detector, optics or noise parameter given to the instrument model has an invalid
    value (non-finite, out of its physical range, or of the wrong type)."""

    code = "invalid_instrument_parameter"


class InstrumentShapeError(InstrumentError, ValueError):
    """An array given to the instrument model has the wrong shape: a radiance cube whose
    last axis is not the grid's, or a fixed-pattern map that does not broadcast to the
    signal."""

    code = "instrument_shape"


class InvalidSignalError(InstrumentError, ValueError):
    """A signal given to the noise stage is not finite and non-negative (NaN marks a missing
    value and cannot be given a Poisson distribution), or is too large to sample."""

    code = "invalid_signal"


class InstrumentOutputTooLargeError(InstrumentError, OutputTooLargeError):
    """An instrument-model call would allocate more output than its ``max_output_bytes`` limit
    (a digital-number cube, its validity mask or a fixed-pattern map). The message names the
    size and the limit; process the scene in row blocks with
    :func:`orss.instrument.simulate_dn_block` or raise ``max_output_bytes``.

    Through :class:`OutputTooLargeError` this is also a :class:`SpectralError` (and a
    ``ValueError``), because the spectral core's own tests require ``OutputTooLargeError`` to be
    a ``SpectralError``, so the base was not moved. Catch :class:`InstrumentError` or
    :class:`OrssError` to handle instrument-model errors only."""

    code = "instrument_output_too_large"


class MaterialError(OrssError):
    """Base class for errors raised by the material-pack builder (:mod:`orss.materials`)."""

    code = "material_error"


class CollectionFormatError(MaterialError, ValueError):
    """An OpenSpecLib collection file does not conform to OpenSpecLib Format v1.

    Attributes:
        rule: the conformance rule of the specification that failed (``"F1"`` to ``"F12"``),
            or ``"limit"`` for a file ORSS refuses to read for size.
        path: the file, as given by the caller.
    """

    code = "collection_format"

    def __init__(self, message: str, *, rule: str, path: str) -> None:
        super().__init__(f"{path}: rule {rule}: {message}")
        self.rule = rule
        self.path = path

    @property
    def details(self) -> dict[str, object]:
        return {"rule": self.rule, "path": self.path}


class UnsupportedFormatVersionError(CollectionFormatError):
    """A collection file declares a ``format_version`` whose major version is not 1."""

    code = "unsupported_format_version"


class DuplicateCollectionError(MaterialError, ValueError):
    """Two input files hold the same OpenSpecLib collection id (one collection is one file)."""

    code = "duplicate_collection"


class UnusableAxisError(MaterialError, ValueError):
    """A spectrum's wavelength axis is not strictly monotonic, is too short, or does not match
    its values (:func:`orss.materials.processing.axis_to_nm`)."""

    code = "unusable_axis"


class InvalidSelectionError(MaterialError, ValueError):
    """A selection, licence policy, class rule or processing option is invalid."""

    code = "invalid_selection"


class MaterialPackFormatError(MaterialError, ValueError):
    """A material pack file is malformed, inconsistent or fails its content checksum."""

    code = "material_pack_format"


class PackExistsError(MaterialError, FileExistsError):
    """Saving a material pack would overwrite an existing file and ``overwrite`` is False."""

    code = "pack_exists"


class StarterPackDataError(MaterialError, FileNotFoundError):
    """The OpenSpecLib files the starter pack is built from are missing or not the release it
    was defined against; the message says where to get them."""

    code = "starter_pack_data"


class PackNotFoundError(MaterialError, FileNotFoundError):
    """There is no pack file at the path given to :meth:`~orss.materials.MaterialPack.load`.
    Distinct from :class:`MaterialPackFormatError`: nothing was read, so nothing is corrupt."""

    code = "pack_not_found"


class PackIntegrityError(MaterialPackFormatError):
    """A pack file's content hash is not the ``expected_sha256`` the caller passed to
    :meth:`~orss.materials.MaterialPack.load`: it is not the pack the caller meant to read.

    Attributes:
        expected: the hash the caller expected.
        found: the hash the file records.
    """

    code = "pack_integrity"

    def __init__(self, message: str, *, expected: str, found: str) -> None:
        super().__init__(message)
        self.expected = expected
        self.found = found

    @property
    def details(self) -> dict[str, object]:
        return {"expected": self.expected, "found": self.found}


class InvalidBuildRequestError(MaterialError, ValueError):
    """A material-pack build request (selection, processing options, class rules, licence
    policy) is invalid or does not parse. ``issues`` lists every problem with its field path
    and what would be valid."""

    code = "invalid_build_request"

    def __init__(self, message: str, *, issues: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.issues = issues

    @property
    def details(self) -> dict[str, object]:
        return {"problems": list(self.issues)}


class PackWriteError(MaterialError, OSError):
    """Saving a material pack failed in the file system (missing directory, a directory where
    the file should go, permissions, a full disk). The operating-system error is ``__cause__``;
    nothing is left behind."""

    code = "pack_write"


class PackVersionError(MaterialPackFormatError):
    """A pack file declares a format version this reader does not read.

    Attributes:
        file_version: the version the file declares.
        reader_version: the version this ORSS reads and writes.
    """

    code = "pack_version"

    def __init__(self, message: str, *, file_version: str, reader_version: str) -> None:
        super().__init__(message)
        self.file_version = file_version
        self.reader_version = reader_version

    @property
    def details(self) -> dict[str, object]:
        return {"file_version": self.file_version, "reader_version": self.reader_version}


class PackLimitError(MaterialPackFormatError):
    """A pack file is larger than a :class:`~orss.materials.pack.PackLimits` bound; it was
    refused before its data was decoded.

    Attributes:
        limit: the name of the :class:`~orss.materials.pack.PackLimits` field that was exceeded.
        value: the size the file declares or contains.
        bound: the limit in force.
    """

    code = "pack_limit"

    def __init__(self, message: str, *, limit: str, value: int, bound: int) -> None:
        super().__init__(message)
        self.limit = limit
        self.value = value
        self.bound = bound

    @property
    def details(self) -> dict[str, object]:
        return {"limit": self.limit, "value": self.value, "bound": self.bound}


class PackLicenceError(MaterialPackFormatError):
    """A spectrum in a pack file is not admitted by the pack's recorded licence policy, its
    recorded licence basis is not what that policy returns, or the caller's policy refuses it.

    Attributes:
        spectrum_id: the first offending spectrum.
    """

    code = "pack_licence"

    def __init__(self, message: str, *, spectrum_id: str) -> None:
        super().__init__(message)
        self.spectrum_id = spectrum_id

    @property
    def details(self) -> dict[str, object]:
        return {"spectrum_id": self.spectrum_id}


class UnknownMaterialClassError(MaterialError, KeyError):
    """A material pack has no class of the requested name."""

    code = "unknown_material_class"

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class UnknownSpectrumError(MaterialError, KeyError):
    """A material pack holds no spectrum with the requested id."""

    code = "unknown_spectrum"

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class InvalidRunRequestError(MaterialError, ValueError):
    """The arguments of :meth:`~orss.materials.MaterialPack.for_run` (the run grid, the needed
    wavelengths, the ranges to leave out or the fill option) are invalid or cannot be met: for
    example a needed range outside the pack's grid or the run grid, or nothing left to need."""

    code = "invalid_run_request"


class SamplingError(MaterialError, ValueError):
    """Class sampling cannot be done as asked: invalid options or weights, or a class with no
    usable spectrum."""

    code = "sampling"


class MixedScaleError(SamplingError):
    """A class holds spectra of more than one measurement scale (``sample`` and ``canopy``)
    and the caller chose neither a scale nor mixing.

    Attributes:
        class_name: the class.
        scales: its scales with the number of spectra of each.
    """

    code = "mixed_scale"

    def __init__(self, message: str, *, class_name: str, scales: dict[str, int]) -> None:
        super().__init__(message)
        self.class_name = class_name
        self.scales = scales

    @property
    def details(self) -> dict[str, object]:
        return {"class_name": self.class_name, "scales": dict(self.scales)}


class AtmosphereError(OrssError, ValueError):
    """Base class for invalid values given to the atmosphere data model
    (:mod:`orss.atmosphere`)."""

    code = "atmosphere_error"


class GasError(AtmosphereError):
    """Base class for errors of the gas-absorption modules (:mod:`orss.atmosphere.gas`)."""

    code = "gas_error"


class InvalidGasArgumentError(GasError):
    """An argument of a gas-absorption function has the wrong type, shape or value."""

    code = "invalid_gas_argument"


class InvalidGasProfileError(GasError):
    """An atmospheric profile is inconsistent (order, shape, range) or cannot be scaled as
    requested."""

    code = "invalid_gas_profile"


class InvalidGasTableError(GasError):
    """A gas absorption table, or a file holding one, is malformed, of an unsupported version,
    or fails its checksum."""

    code = "invalid_gas_table"


class OutsideGasTableError(GasError):
    """A layer's pressure or temperature lies outside the grid of the absorption table."""

    code = "outside_gas_table"


class GasFitError(GasError):
    """No set of representative points meets the requested accuracy for a spectral cell."""

    code = "gas_fit_failed"


class GasBuildError(AtmosphereError):
    """The gas absorption table could not be built: missing key, failed or unusable download,
    missing build dependency, or damaged build files."""

    code = "gas_build_failed"


class SolarPositionError(AtmosphereError):
    """Base class for invalid values given to the solar position functions
    (:mod:`orss.atmosphere.sun`); part of the atmosphere family."""

    code = "solar_position_error"


class InvalidTimeError(SolarPositionError):
    """A time argument is not a ``datetime`` (or a sequence or array of them)."""

    code = "invalid_time"


class NaiveDatetimeError(SolarPositionError):
    """A datetime has no timezone; attach UTC explicitly."""

    code = "naive_datetime"


class NonUtcTimezoneError(SolarPositionError):
    """A datetime has a UTC offset other than zero; ORSS rejects it rather than converting."""

    code = "non_utc_timezone"


class YearOutOfRangeError(SolarPositionError):
    """A year lies outside the validity of the solar position algorithm."""

    code = "year_out_of_range"


class InvalidLatitudeError(SolarPositionError):
    """A latitude is outside [-90, 90] degrees."""

    code = "invalid_latitude"


class InvalidLongitudeError(SolarPositionError):
    """A longitude is outside [-180, 360] degrees."""

    code = "invalid_longitude"


class NonFiniteInputError(SolarPositionError):
    """A numeric input is NaN, infinite or not a real number."""

    code = "non_finite_input"


class InvalidHeightError(SolarPositionError):
    """An observer height is outside the range the solar position algorithm accepts."""

    code = "invalid_height"


class InvalidDeltaTError(SolarPositionError):
    """A delta T (TT - UT1) is outside the range the solar position algorithm accepts."""

    code = "invalid_delta_t"


class InputShapeError(SolarPositionError):
    """Array arguments of a solar position function cannot be broadcast together."""

    code = "input_shape"


class InvalidVectorError(SolarPositionError):
    """A direction vector does not have shape (..., 3) or has zero length."""

    code = "invalid_vector"


class InvalidAtmosphereStateError(AtmosphereError):
    """An ``AtmosphereState`` field is non-finite, not a real number, or outside its range."""

    code = "invalid_atmosphere_state"


class InvalidGeometryError(AtmosphereError):
    """A ``SunViewGeometry`` field is non-finite, not a real number, or outside its range."""

    code = "invalid_geometry"


class TableShapeError(AtmosphereError):
    """An ``AtmosphereTables`` array does not have the required shape, or the number of
    coefficient rows differs from the number of sky bases."""

    code = "table_shape"


class TableValueError(AtmosphereError):
    """An ``AtmosphereTables`` array holds non-finite, negative or out-of-range values."""

    code = "table_value"


class UnsupportedArrayTypeError(TableValueError):
    """A table array is a masked array (its hidden values would be used silently) or a complex
    array (its imaginary part would be dropped); only plain real arrays are accepted."""

    code = "unsupported_array_type"


class TableConsistencyError(AtmosphereError):
    """Two ``AtmosphereTables`` fields contradict each other: direct irradiance above the
    top-of-atmosphere value, or a two-way product above its un-attenuated counterpart."""

    code = "table_consistency"


class PickleRefusedError(AtmosphereError):
    """Pickling or unpickling an atmosphere object was refused: a pickle that restores state
    directly (instead of going through the constructor, which validates), or an instance of a
    subclass (which the constructor-based reduction would silently turn into the base class)."""

    code = "pickle_refused"


class CacheError(AtmosphereError):
    """Base class for errors of the atmosphere table cache (:mod:`orss.atmosphere.cache`)."""

    code = "cache_error"


class CacheDirectoryError(CacheError):
    """The cache directory path exists and is not a directory, or cannot be created."""

    code = "cache_directory"


class CacheReentryError(CacheError):
    """``TableCache.get_or_compute`` was called for a key whose computation is already running
    in the same thread (a backend that asks the cache for its own entry): waiting would never
    end."""

    code = "cache_reentry"


class CacheKeyError(CacheError):
    """A cache key input (backend name, version or class) is text that cannot be encoded as
    UTF-8, such as a lone surrogate."""

    code = "cache_key"


class CacheStoreError(CacheError):
    """The cache could not write an entry (disk full, permission denied, ...). The original
    ``OSError`` is ``__cause__``; no temporary file is left behind."""

    code = "cache_store"


class CacheStoreWarning(UserWarning):
    """``TableCache.get_or_compute`` computed the tables but could not store them; the tables
    were returned. The message names the entry and the cause."""


class CacheEntryPathError(CacheError):
    """A cache entry path is a symbolic link; the cache never follows or replaces one."""

    code = "cache_entry_path"


class UnsupportedSkyBasisError(AtmosphereError):
    """A sky basis cannot be rebuilt exactly from its name and spec through the registry of
    :func:`orss.atmosphere.register_sky_basis`: its name is not registered, or the registered
    factory returns something different. Register the basis before building tables with it."""

    code = "unsupported_sky_basis"


class SkyBasisRegistryError(AtmosphereError):
    """A sky basis registration is invalid: an empty name, a factory that is not callable, or a
    name that is already registered with a different factory."""

    code = "sky_basis_registry"


class InvalidSkyBasisSpecError(AtmosphereError):
    """A sky basis spec is not a JSON-serialisable dict, or its factory rejected it."""

    code = "invalid_sky_basis_spec"


class BackendResultMismatchError(CacheError):
    """A backend returned tables whose backend name, version, state, geometry or grid differ
    from the request; nothing is cached."""

    code = "backend_result_mismatch"


class InvalidSolarSpectrumError(AtmosphereError):
    """A solar irradiance spectrum, or the arguments that build one, is invalid."""

    code = "invalid_solar_spectrum"


class InvalidAnalyticArgumentError(AtmosphereError):
    """An argument of a public function of the analytic backend (``orss.atmosphere.analytic``)
    is outside the range documented for it. The message names the argument and the valid range."""

    code = "invalid_analytic_argument"


class OutsideAnalyticValidityError(AtmosphereError):
    """The analytic single-scattering backend was asked for a case outside its stated validity:
    a zenith angle, slant optical depth or wavelength beyond the documented limits."""

    code = "outside_analytic_validity"


class SolarSpectrumFileError(InvalidSolarSpectrumError):
    """A solar irradiance text file is too large, has a malformed line, or has too few rows."""

    code = "solar_spectrum_file"


class SolarSpectrumFileNotFoundError(SolarSpectrumFileError):
    """A solar irradiance text file does not exist or is not a regular file."""

    code = "solar_spectrum_file_not_found"


# ---------------------------------------------------------------------- projects


class ProjectError(OrssError):
    """Base class for errors raised by the project store (:mod:`orss.services.projects`)."""

    code = "project_error"


class InvalidProjectError(ProjectError, ValueError):
    """A project argument or a project's manifest or layout is invalid (the message names the
    field or path and what would be valid)."""

    code = "invalid_project"


class InvalidArgumentError(InvalidProjectError):
    """An argument of a project call is not usable (a flag, a page size, a message or name that
    is too long); the project itself is fine."""

    code = "invalid_argument"


class DocumentEditedError(ProjectError):
    """A file under ``documents/`` was edited by hand, so saving would overwrite the edit.
    Nothing was saved. Take the edit in (``take_in_edits``) or discard it
    (``discard_document_edit``)."""

    code = "document_edited"

    def __init__(self, message: str, *, kind: str = "", name: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.name = name

    @property
    def details(self) -> dict[str, object]:
        return {"kind": self.kind, "name": self.name}


class DraftNotFoundError(ProjectError):
    """A ``draft_id`` is unknown, expired or belongs to another document."""

    code = "draft_not_found"


class ProjectNotFoundError(ProjectError):
    """There is no project at the given directory (no ``project.yaml``)."""

    code = "project_not_found"


class ProjectExistsError(ProjectError):
    """A project cannot be created because the directory is already a project or is not empty."""

    code = "project_exists"


class ProjectBusyError(ProjectError):
    """A project was not deleted because work is running in it (a job that reads or writes its
    documents or products). Nothing was removed; wait for the work to finish, or cancel it."""

    code = "project_busy"


class UnknownDatasetKindError(ProjectError):
    """There is no dataset kind of that name (the message lists the kinds)."""

    code = "unknown_dataset_kind"


class DatasetExistsError(ProjectError):
    """A new dataset was given a name that a dataset of the project has already."""

    code = "dataset_exists"


class ProjectNotEmptyError(ProjectError):
    """A project was not deleted because it holds documents, products or files made by hand, and
    the caller did not ask for a forced delete. Nothing was removed."""

    code = "project_not_empty"


class ProjectIOError(ProjectError):
    """The operating system refused or failed a file operation inside a project (permission
    denied, disk full, read-only file system, a directory where a file should be). The
    ``OSError`` is the ``__cause__``. Nothing was changed unless the message says so."""

    code = "project_io"


class UnsupportedProjectVersionError(ProjectError):
    """A project manifest or revision record was written by a newer ORSS than this one reads.
    It is not damaged: upgrade ORSS. ``found`` is the version in the file and ``supported`` the
    newest this ORSS reads."""

    code = "unsupported_project_version"

    def __init__(self, message: str, *, found: int, supported: int) -> None:
        super().__init__(message)
        self.found = found
        self.supported = supported

    @property
    def details(self) -> dict[str, object]:
        return {"found": self.found, "supported": self.supported}


class UnsupportedFileSystemError(OrssError):
    """A directory is on a file system that lacks a feature ORSS needs (hard links, which give
    race-free exclusive creation of revision records). Move the project to a local file system
    such as ext4, APFS or NTFS."""

    code = "unsupported_file_system"


class InvalidDocumentNameError(ProjectError, ValueError):
    """A document name is not a safe, portable name (lowercase ASCII letters, digits, ``_``
    and ``-``; see :func:`orss.services.projects.check_document_name`)."""

    code = "invalid_document_name"


class HandEditNotDiscardableError(ProjectError):
    """A hand edit is not discarded, because that would destroy work no copy can be kept of
    (or there is no saved revision to put back). The file is left as it is.
    Move the file away yourself.
    """

    code = "hand_edit_not_discardable"


class DocumentNotFoundError(ProjectError):
    """The project has no document of that kind and name; the message lists the ones it has."""

    code = "document_not_found"


class RevisionNotFoundError(ProjectError):
    """The document has no revision matching the given number, id or id prefix."""

    code = "revision_not_found"


class RevisionConflictError(ProjectError):
    """A save was based on a revision that is no longer the document's current one (or named
    no base for an existing document). Nothing was saved. ``current_revision_id`` and
    ``current_number`` name the revision to re-read; retry with it as ``base_revision``."""

    code = "revision_conflict"

    def __init__(
        self, message: str, *, current_revision_id: str | None = None, current_number: int = 0
    ) -> None:
        super().__init__(message)
        self.current_revision_id = current_revision_id
        self.current_number = current_number

    @property
    def details(self) -> dict[str, object]:
        return {
            "current_revision_id": self.current_revision_id,
            "current_number": self.current_number,
        }


class CorruptRevisionError(ProjectError):
    """A revision record or content file does not match its hash, or a revision is missing
    from the sequence. Nothing is repaired silently; the message names the file."""

    code = "corrupt_revision"


class PatchError(ProjectError, ValueError):
    """A JSON Patch or merge patch could not be applied to the document.

    Attributes (``None`` or empty when not known): ``op_index`` is the position of the
    failing operation in the patch, ``op`` its name, ``path`` the JSON Pointer it addressed and
    ``existing`` the keys (or valid indexes, as text) found at the path's parent.
    """

    code = "patch"

    def __init__(
        self,
        message: str,
        *,
        op_index: int | None = None,
        op: str | None = None,
        path: str | None = None,
        existing: Iterable[str] = (),
    ) -> None:
        super().__init__(message)
        self.op_index = op_index
        self.op = op
        self.path = path
        self.existing: tuple[str, ...] = tuple(existing)

    @property
    def details(self) -> dict[str, object]:
        found: dict[str, object] = {}
        if self.op_index is not None:
            found["op_index"] = self.op_index
        if self.op is not None:
            found["op"] = self.op
        if self.path is not None:
            found["path"] = self.path
        if self.existing:
            found["existing"] = list(self.existing)
        return found


class InvalidPatchError(PatchError):
    """The patch itself is malformed (not a list of operations, an unknown ``op``, a missing
    ``path`` or ``value``)."""

    code = "invalid_patch"


class PatchPathError(PatchError):
    """A patch operation addresses a path that does not exist; the message lists what exists
    at the path's parent."""

    code = "patch_path"


class PatchTestFailedError(PatchError):
    """A JSON Patch ``test`` operation found a different value than expected."""

    code = "patch_test_failed"


class StudioError(OrssError):
    """``orss studio`` can neither open a running ORSS nor start one; the message says why."""

    code = "studio_unavailable"


# ---------------------------------------------------------------------- jobs


class JobError(OrssError):
    """Base class for errors raised by the job runner (:mod:`orss.services.jobs`).

    ``code`` is a stable machine-readable name, ``field_errors`` lists ``(field path, problem)``
    pairs when a field is at fault, and ``valid`` lists the accepted values or names when there
    is a closed set (for example the registered operations). The runner's models carry the same
    three things in :class:`orss.services.jobs.JobErrorInfo`. ``details`` carries structured data
    for programs (see each subclass); :func:`orss.services.errors_info.error_info` returns it.
    """

    code: str = "job_error"

    def __init__(
        self,
        message: str,
        *,
        field_errors: Iterable[tuple[str, str]] = (),
        valid: Iterable[str] = (),
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.field_errors: tuple[tuple[str, str], ...] = tuple(field_errors)
        self.valid: tuple[str, ...] = tuple(valid)
        self._details: dict[str, object] = dict(details or {})

    @property
    def details(self) -> dict[str, object]:
        """Structured data about the failure (a copy); empty unless the subclass documents keys."""
        return dict(self._details)


class UnknownOperationError(JobError):
    """No operation is registered under the given name; ``valid`` lists the registered names."""

    code = "unknown_operation"


class InvalidJobParametersError(JobError):
    """The parameters do not satisfy the operation's parameter model; ``field_errors`` names
    each offending field path."""

    code = "invalid_parameters"


class InvalidJobRequestError(JobError, ValueError):
    """A submit, list or wait argument other than the parameters is invalid (an output
    directory, a label, a timeout, a job-state name, a job id that already exists)."""

    code = "invalid_request"


class InvalidCursorError(InvalidArgumentError, JobError):
    """A ``cursor`` was not the ``next_cursor`` of a previous page of the same listing."""

    code = "invalid_cursor"


class UnknownJobError(JobError):
    """No job with this id exists in the jobs directory."""

    code = "unknown_job"


class PreviewNotAvailableError(JobError):
    """The job has no picture to show: it has not published one yet, it ended without
    succeeding, or it makes none."""

    code = "preview_not_available"


class JobNotFinishedError(JobError):
    """A result was asked for a job that has not reached a final state; poll its status or
    wait for it first."""

    code = "job_not_finished"


class NothingMadeError(JobError):
    """A dataset build was asked to finish with the images made so far, and there are none."""

    code = "nothing_made"


class CorruptJobStateError(JobError):
    """A job's state file is missing, truncated or does not match its schema. The message names
    the file; the job directory is left untouched for inspection."""

    code = "corrupt_job_state"


class OperationRegistrationError(JobError):
    """An operation cannot be registered: an import path does not resolve, a model is not a
    pydantic model with ``extra="forbid"`` (parameters) or ``frozen=True`` (result), or the
    function has the wrong shape."""

    code = "invalid_operation_registration"


class InvalidProgressError(JobError, ValueError):
    """An operation reported a progress fraction outside 0 to 1 (or not a number)."""

    code = "invalid_progress"


class JobCancelledError(JobError):
    """Raised by ``CancellationToken.raise_if_cancelled`` inside an operation once cancellation
    was requested. Let it propagate: the worker then records the job as cancelled. Do not
    catch it with a broad ``except Exception``."""

    code = "cancelled"


class JobStorageError(JobError):
    """The jobs directory cannot be read or written (deleted, read-only, disk full, no
    permission). The message names the path and the operating-system error.

    ``details``: ``path`` (the jobs directory) and ``os_error`` (the error's text)."""

    code = "job_storage_error"


class IdempotencyConflictError(JobError):
    """An idempotency key was already used for a job with different operation, parameters,
    inputs or output location. Use a new key for a different request, or repeat the original
    request unchanged to get the existing job.

    ``details``: ``existing_job_id`` (the job that holds the key) and ``idempotency_key``."""

    code = "idempotency_conflict"


class UnsafeJobOutputError(JobError):
    """A job's output location is not safe to write: it left its project, passes through a
    symbolic link, or (without a project) is a protected or non-empty directory.

    ``details``: ``path`` (the location refused) when known."""

    code = "unsafe_job_output"


class UnknownSchemaError(OrssError):
    """There is no JSON Schema of that name; the message lists the ones there are."""

    code = "unknown_schema"


class UnknownPresetError(OrssError):
    """There is no preset of that kind and id; the message lists the ones there are."""

    code = "unknown_preset"


class UnknownExampleError(OrssError):
    """There is no example document of that kind and name; the message lists the ones there are."""

    code = "unknown_example"


class AssemblyError(OrssError, ValueError):
    """Base class for errors of radiance assembly (:mod:`orss.render`)."""

    code = "assembly"


class InvalidTransferError(AssemblyError):
    """A :class:`~orss.render.transfer.TransferBlock` has a wrong shape, offset, wavelength grid
    or value (infinite or negative; NaN is allowed and means missing)."""

    code = "invalid_transfer"


class AssemblyMismatchError(AssemblyError):
    """Blocks, tables or environment do not belong together (sky bases, wavelength grids,
    image coverage, tables hash), or the tables' grid lies outside the transfer grid."""

    code = "assembly_mismatch"


class UnphysicalEnvironmentError(AssemblyError):
    """The product of spherical albedo and environment reflectance is 1 or more, so the
    surface-atmosphere coupling series does not converge."""

    code = "unphysical_environment"


class RenderError(OrssError, ValueError):
    """The renderer was asked for something it does not do (an unsupported material, camera or
    geometry, an unknown backend) or could not do it; the message names what would be valid."""

    code = "render_error"

    def __init__(self, message: str, *, pointer: str | None = None) -> None:
        #: the JSON pointer into the scene document of what is wrong, if one thing is
        self.pointer = pointer
        super().__init__(message if pointer is None else f"{pointer}: {message}")

    @property
    def details(self) -> dict[str, object]:
        return {} if self.pointer is None else {"pointer": self.pointer}


class RunOutputError(OrssError):
    """A run's output cannot be written where asked: it exists, or there is not enough room."""

    code = "run_output"


class RunResourceError(RunOutputError):
    """This machine has too little memory or disk for the run. The message only says what is
    needed and what there is; an interface adds what its user can do about it."""

    code = "run_resources"


class RunRequestError(OrssError):
    """A simulation was asked for in a way that cannot work (for example neither a run name
    nor a run file)."""

    code = "run_request"


class SurfaceError(OrssError, ValueError):
    """Base class for errors of the surface fields (:mod:`orss.scene.surface`)."""

    code = "surface"


class InvalidSurfaceParameterError(SurfaceError):
    """A parameter of a surface field, mask or weighting function is invalid. The message names
    the parameter and says what is valid.

    ``details``: ``parameter`` (its name)."""

    code = "invalid_surface_parameter"

    def __init__(self, parameter: str, requirement: str) -> None:
        self.parameter = parameter
        super().__init__(f"{parameter}: {requirement}")

    @property
    def details(self) -> dict[str, object]:
        return {"parameter": self.parameter}


class InvalidRecipeParameterError(SurfaceError):
    """A parameter of a scene recipe (``car_park``, ``lawn``) is unknown or out of range. The
    message names the parameter and says what is valid.

    ``details``: ``parameter`` (its name)."""

    code = "invalid_recipe_parameter"

    def __init__(self, parameter: str, requirement: str) -> None:
        self.parameter = parameter
        super().__init__(f"{parameter}: {requirement}")

    @property
    def details(self) -> dict[str, object]:
        return {"parameter": self.parameter}


class AssetLibraryError(SurfaceError):
    """The asset library of the scene recipes, or the copying of its files beside a document,
    failed: no such directory, a manifest that cannot be read, a file that does not match its
    manifest, a symbolic link, or a different file already in place. The message names it."""

    code = "asset_library_error"


class DuplicateModelError(AssetLibraryError):
    """Two folders of the asset library give one id to different models. The message names
    both; rename one of the models or take one folder out of the list."""

    code = "duplicate_model"

    def __init__(self, model_id: str, first: object, second: object) -> None:
        super().__init__(
            f"two different models are named {model_id!r}: {first} and {second}; rename one of "
            "them or take one folder out of the asset library"
        )


class ModelsMissingError(AssetLibraryError):
    """Published models that are needed have not been fetched. Fetch them, then try again."""

    code = "models_missing"

    def __init__(self, models: Sequence[str], purpose: str = "", *, fine: bool = False) -> None:
        self.models = tuple(sorted(set(models)))
        self.fine = fine
        """Whether their finer level is among what is needed."""
        named = ", ".join(self.models[:20]) + (" and more" if len(self.models) > 20 else "")
        super().__init__(
            f"these published models have to be fetched {purpose or 'first'}: {named}; fetch "
            "them and try again"
        )

    @property
    def details(self) -> dict[str, object]:
        return {"models": list(self.models), "fine": self.fine}


class GeoError(OrssError):
    """A georeferencing request cannot be carried out (:mod:`orss.geo`)."""

    code = "geo_error"

    def __init__(
        self, field: str, problem: str, *, reason: str | None = None, value: object = None
    ) -> None:
        self.field = field
        #: which refusal this is, and the value it turns on, for a caller that words its own
        self.reason = reason
        self.value = value
        super().__init__(f"{field} {problem}")

    @property
    def details(self) -> dict[str, object]:
        return {"field": self.field}


class InvalidGeoValueError(GeoError):
    """A coordinate, zone or projection parameter is not a finite number in its valid range."""

    code = "invalid_geo_value"


class OutsideProjectionError(GeoError):
    """A point is too far from a projection's central meridian for its series to hold."""

    code = "outside_projection"


class ElevationFileError(GeoError):
    """An elevation file is broken, or holds something the reader does not take."""

    code = "elevation_file"


class ElevationLimitError(GeoError):
    """Reading an elevation file, or the part of it asked for, would exceed a size limit."""

    code = "elevation_limit"


class ElevationHashError(GeoError):
    """An elevation file is not the one whose SHA-256 was given."""

    code = "elevation_hash"


class TerrainError(GeoError):
    """A terrain surface cannot be built from an elevation grid as asked."""

    code = "terrain"


class TerrainBankError(TerrainError):
    """The bank of a graded area reaches the edge of the ground that was read."""

    code = "terrain_bank"


class OutsideTerrainError(GeoError):
    """A point is not on the terrain mesh; heights are never extrapolated."""

    code = "outside_terrain"


class FrameOutsideTerrainError(GeoError):
    """The camera's frame sees past the ground the elevation file holds."""

    code = "frame_past_terrain"


class TerrainUnsupportedError(GeoError):
    """A terrain scene was given to something that only handles flat ground so far."""

    code = "terrain_unsupported"


class OsmError(OrssError, ValueError):
    """An OpenStreetMap extract cannot be read (:mod:`orss.osm`). The message names the file,
    the place in it and what is wrong."""

    code = "osm_error"


class OsmFormatError(OsmError):
    """The file is not a well-formed OSM XML or Overpass JSON extract: broken, truncated, in
    another encoding, with a DTD, duplicate ids or coordinates out of range."""

    code = "osm_format"


class OsmLimitError(OsmError):
    """The extract is beyond a limit of :mod:`orss.osm.limits`. Cut the area into smaller files."""

    code = "osm_limit"


class OsmIncompleteError(OsmError):
    """An Overpass reply reports a runtime error or remark, so data may be missing. Run the
    query again.
    """

    code = "osm_incomplete"


class OsmFileError(OsmError):
    """The file cannot be opened or read, or is not a regular file."""

    code = "osm_file"


DataFailReason = Literal[
    "unreachable", "interrupted", "disk_full", "wrong_content", "busy", "cancelled", "other"
]


class DataError(OrssError):
    """A data set could not be fetched, imported or removed (``orss data``).

    :attr:`reason` says in a fixed word why, for a client to act on: ``unreachable``,
    ``interrupted``, ``disk_full``, ``wrong_content``, ``busy``, ``cancelled`` or ``other``.
    A failed job of ``models.fetch`` has it in ``error.details``.
    """

    code = "data_error"
    reason: DataFailReason = "other"

    def __init__(self, message: str, *, reason: DataFailReason | None = None) -> None:
        super().__init__(message)
        if reason is not None:
            self.reason = reason

    @property
    def details(self) -> dict[str, object]:
        return {"reason": self.reason}


class UnknownDataError(DataError):
    """There is no data set of that name that ORSS can fetch."""

    code = "unknown_data"


class DataDownloadError(DataError):
    """The server could not be reached or did not send the file."""

    code = "data_download"
    reason = "unreachable"


class DataVerificationError(DataError):
    """A file does not have the size or SHA-256 the catalogue states."""

    code = "data_verification"
    reason = "wrong_content"


class DataSpaceError(DataError):
    """There is not enough free space."""

    code = "data_space"
    reason = "disk_full"


class DiskSpaceError(OrssError):
    """There is not enough free disk space for what was asked."""

    code = "disk_full"


class DataBusyError(DataError):
    """Another process is working on the same data set."""

    code = "data_busy"
    reason = "busy"


class DataCancelledError(DataError):
    """The caller stopped the work; what was downloaded is kept."""

    code = "data_cancelled"
    reason = "cancelled"


class UnknownModelError(DataError):
    """There is no published model of that id."""

    code = "unknown_model"


class ModelArchiveError(DataVerificationError):
    """A model archive holds other files than the index states: another name, a link, a path
    out of the folder, a different size or content, or more files. Nothing of it is used."""

    code = "model_archive_refused"


class SiteChangedError(OrssError):
    """A file of a site's scene changed while chips were being made from it."""

    code = "site_changed"
