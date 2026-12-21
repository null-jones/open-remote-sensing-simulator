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

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = [
    "BandCoverageError",
    "CollectionFormatError",
    "CompressedChunkError",
    "CorruptJobStateError",
    "CorruptProductError",
    "CorruptRevisionError",
    "DocumentNotFoundError",
    "DuplicateCollectionError",
    "GridMismatchError",
    "IdempotencyConflictError",
    "InstrumentError",
    "InstrumentOutputTooLargeError",
    "InstrumentShapeError",
    "InvalidBuildRequestError",
    "InvalidDocumentNameError",
    "InvalidGridError",
    "InvalidInstrumentParameterError",
    "InvalidJobParametersError",
    "InvalidJobRequestError",
    "InvalidPatchError",
    "InvalidPhysicalInputError",
    "InvalidProductError",
    "InvalidProgressError",
    "InvalidProjectError",
    "InvalidResponseError",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "InvalidSignalError",
    "InvalidSpectrumError",
    "JobCancelledError",
    "JobError",
    "JobNotFinishedError",
    "JobStorageError",
    "LimitExceededError",
    "MaterialError",
    "MaterialPackFormatError",
    "MissingApertureError",
    "MissingChunkError",
    "MissingDataError",
    "MissingProvenanceError",
    "MixedScaleError",
    "OperationRegistrationError",
    "OrssError",
    "OutputTooLargeError",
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
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "RevisionConflictError",
    "RevisionNotFoundError",
    "SamplingError",
    "SchemaExportError",
    "SourceOverwriteError",
    "SpecError",
    "SpecLoadError",
    "SpecValidationError",
    "SpectralError",
    "SpectrumShapeError",
    "StoreChangedError",
    "TargetExistsError",
    "TruncatedDataError",
    "UnknownJobError",
    "UnknownMaterialClassError",
    "UnknownMetadataKeyError",
    "UnknownOperationError",
    "UnknownSpectrumError",
    "UnreplaceableTargetError",
    "UnsafeJobOutputError",
    "UnsafePathError",
    "UnsupportedCodecError",
    "UnsupportedFileSystemError",
    "UnsupportedFormatVersionError",
    "UnsupportedProductError",
    "UnsupportedProjectVersionError",
    "UnusableAxisError",
    "WorkingDirectoryTargetError",
]


class OrssError(Exception):
    """Base class for all errors raised by ORSS.

    Every subclass has a stable machine-readable ``code`` (snake_case; the table is in
    ``docs/projects.md``) and may carry structured data in :attr:`details`;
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
        lines += [f"  - {issue}" for issue in self.issues[:20]]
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


# ---------------------------------------------------------------------- projects


class ProjectError(OrssError):
    """Base class for errors raised by the project store (:mod:`orss.services.projects`)."""

    code = "project_error"


class InvalidProjectError(ProjectError, ValueError):
    """A project argument or a project's manifest or layout is invalid (the message names the
    field or path and what would be valid)."""

    code = "invalid_project"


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


class ProjectNotEmptyError(ProjectError):
    """A project was not deleted because it holds documents or products and the caller did not
    ask for a forced delete. Nothing was removed."""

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


class UnknownJobError(JobError):
    """No job with this id exists in the jobs directory."""

    code = "unknown_job"


class JobNotFinishedError(JobError):
    """A result was asked for a job that has not reached a final state; poll its status or
    wait for it first."""

    code = "job_not_finished"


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
