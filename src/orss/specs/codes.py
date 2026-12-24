"""Stable, machine-readable codes and severities for spec issues.

Each :class:`~orss.specs.issues.Issue` carries one :class:`IssueCode` and one
:class:`Severity`. Codes are part of the public interface: the MCP server, the
HTTP API and the Studio switch on them, so a code is never renamed or reused for
a different meaning. New codes may be added. The same code can appear as an
error or as a warning (for example ``grid_too_coarse``); the severity says which.
"""

from enum import StrEnum

__all__ = ["IssueCode", "Severity"]


class Severity(StrEnum):
    """How serious an issue is. A document with only warnings is valid."""

    ERROR = "error"
    """The document cannot be used until this is fixed."""
    WARNING = "warning"
    """The document is usable, but the result may not be what was intended."""


class IssueCode(StrEnum):
    """Every code an :class:`~orss.specs.issues.Issue` can have."""

    # ------------------------------------------------------------ reading text
    TOO_LARGE = "too_large"
    """The document is larger than the size limit or has too many values."""
    TOO_DEEP = "too_deep"
    """The document nests mappings and lists deeper than the limit."""
    SYNTAX_ERROR = "syntax_error"
    """The text is not valid YAML or JSON."""
    DUPLICATE_KEY = "duplicate_key"
    """A mapping or object has the same key twice."""
    ALIAS_NOT_ALLOWED = "alias_not_allowed"
    """A YAML anchor or alias was used."""
    TAG_NOT_ALLOWED = "tag_not_allowed"
    """A YAML tag other than ``!!str`` on a scalar was used."""
    INVALID_KEY = "invalid_key"
    """A mapping key is not a plain scalar or not a string."""
    NUMBER_TOO_LONG = "number_too_long"
    """An integer has too many digits."""
    INVALID_UNICODE = "invalid_unicode"
    """Text contains an unpaired UTF-16 surrogate, which cannot be encoded."""
    NOT_A_DOCUMENT = "not_a_document"
    """The top level is not a mapping, or the text holds more than one document."""

    # ------------------------------------------------------------ document identity
    UNKNOWN_KIND = "unknown_kind"
    """``kind`` is missing or names no known document."""
    WRONG_KIND = "wrong_kind"
    """``kind`` is valid but not the kind the caller expected."""
    UNSUPPORTED_VERSION = "unsupported_version"
    """``schema_version`` is an integer this version of ORSS cannot read."""

    # ------------------------------------------------------------ single values
    REQUIRED = "required"
    """A required field is missing."""
    UNKNOWN_FIELD = "unknown_field"
    """A field that the model does not define."""
    WRONG_TYPE = "wrong_type"
    """A value of the wrong type, for example a string where a number belongs."""
    NOT_FINITE = "not_finite"
    """NaN or infinity."""
    OUT_OF_RANGE = "out_of_range"
    """A number outside its bounds."""
    INVALID_CHOICE = "invalid_choice"
    """A value that is not one of the allowed options (including a union ``type``)."""
    WRONG_LENGTH = "wrong_length"
    """A list with too few or too many items, or a string that is too long."""
    INVALID_ID = "invalid_id"
    """A string that breaks the id rule."""
    INVALID_TEXT = "invalid_text"
    """Free text that is blank or has control, format or bidirectional characters."""
    INVALID_SPECTRUM_ID = "invalid_spectrum_id"
    """A spectral-library id that is not ``collection:local_id``."""
    INVALID_TIMESTAMP = "invalid_timestamp"
    """A timestamp that is not ISO 8601 in UTC."""
    ABSOLUTE_PATH = "absolute_path"
    """A file reference that is absolute (``/x``, ``C:``, ``~``)."""
    PATH_TRAVERSAL = "path_traversal"
    """A file reference with a ``..`` component."""
    URL_NOT_ALLOWED = "url_not_allowed"
    """A file reference that is a URL."""
    INVALID_PATH = "invalid_path"
    """Any other unsafe or non-portable file reference, or one that is not a regular file."""
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    """A file reference with an extension that is not accepted there."""
    INVALID_VALUE = "invalid_value"
    """A value rejected for a reason without a more specific code."""

    # ------------------------------------------------------------ within one document
    DUPLICATE_ID = "duplicate_id"
    """Two list entries share an id."""
    DUPLICATE_VALUE = "duplicate_value"
    """A value that must be unique appears twice."""
    UNKNOWN_REFERENCE = "unknown_reference"
    """A reference to an id that is not defined, for example a missing material."""
    NOT_INCREASING = "not_increasing"
    """A list that must be strictly increasing is not."""
    LENGTH_MISMATCH = "length_mismatch"
    """Paired lists of different lengths."""
    INVALID_RANGE = "invalid_range"
    """A start that is not below its stop, or a range not divisible by its step."""
    TOO_MANY = "too_many"
    """A generated list (bands, grid points, pixels) larger than the limit."""
    CONFLICTING_FIELDS = "conflicting_fields"
    """Fields that may not be given together."""
    MISSING_DEPENDENCY = "missing_dependency"
    """A field that is required because of another field's value."""
    MISSING_SPECTRA = "missing_spectra"
    """The run takes measured material spectra and there are none here."""
    MISSING_MODELS = "missing_models"
    """The scene names published 3D models that have not been fetched."""
    PHYSICALLY_IMPOSSIBLE = "physically_impossible"
    """A combination of values no real instrument can have."""
    HIGH_ZENITH = "high_zenith"
    """A zenith angle above 80 degrees, where plane-parallel geometry degrades (warning)."""
    DETECTOR_SATURATION = "detector_saturation"
    """Dark current alone fills the full well within the integration time (warning)."""
    DN_RANGE_EXCEEDED = "dn_range_exceeded"
    """The full well divided by the gain exceeds the largest DN (warning)."""

    # ------------------------------------------------------------ across documents
    BAND_OUTSIDE_GRID = "band_outside_grid"
    """A sensor band's support is not covered by the run's spectral grid."""
    GRID_TOO_COARSE = "grid_too_coarse"
    """The run's grid step is too coarse to sample a band."""
    SPECTRUM_OUTSIDE_GRID = "spectrum_outside_grid"
    """An inline tabulated spectrum does not cover the wavelengths the run needs."""
    ELEVATION_MISMATCH = "elevation_mismatch"
    """Scene and atmosphere disagree on the ground's height (warning)."""
    AEROSOL_PROFILE_SENSITIVE = "aerosol_profile_sensitive"
    """A low sensor in a thick aerosol: the result depends on its vertical profile (warning)."""
    THERMAL_NOT_SIMULATED = "thermal_not_simulated"
    """A band or grid reaches beyond 2600 nm, where the scene's own heat radiation matters."""
    REFERENCE_NOT_FOUND = "reference_not_found"
    """A referenced document, file or preset could not be found or read."""
    PATH_CASE_MISMATCH = "path_case_mismatch"
    """A reference differs in letter case from the file's real name (it fails on Linux)."""

    MESH_NOT_FOUND = "mesh_not_found"
    """A scene names a mesh file the project does not hold (warning)."""
    UNVERIFIED_REFERENCE = "unverified_reference"
    """A library spectrum id cannot be checked because no material pack was given (warning)."""
    OVERLAP_POSSIBLE = "overlap_possible"
    """A scatter's spacing is smaller than its objects, so copies may overlap (warning)."""

    MISSING_CREDIT = "missing_credit"
    """A terrain scene does not say who made its elevation data (warning)."""
    SURFACE_MODEL = "surface_model"
    """Objects stand on a surface model, which already contains buildings and trees (warning)."""

    # ------------------------------------------------------------ resolving for a backend
    NOT_HONOURED = "not_honoured"
    """The chosen atmosphere backend ignores this value (warning)."""
    APPROXIMATED = "approximated"
    """The value was replaced or derived by a nominal or approximate rule (warning)."""
    LOW_DISK_SPACE = "low_disk_space"
    """The run needs more disk than is free where its output goes (warning)."""
    UNSUPPORTED_BY_BACKEND = "unsupported_by_backend"
    """The chosen backend cannot produce a meaningful result for this value."""
    NOT_YET_SUPPORTED = "not_yet_supported"
    """A feature that ORSS does not have yet; it is refused rather than ignored."""

    # ------------------------------------------------------------ reporting
    TOO_MANY_ISSUES = "too_many_issues"
    """The issue list was cut; this last issue says how many more there were."""
