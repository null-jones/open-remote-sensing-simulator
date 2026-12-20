"""Stable, machine-readable codes for spec issues.

Each :class:`~orss.services.specs.issues.Issue` carries one of these codes. They
are part of the public interface: the MCP server, the HTTP API and the Studio
switch on them, so a code is never renamed or reused for a different meaning.
New codes may be added.
"""

from enum import StrEnum

__all__ = ["IssueCode"]


class IssueCode(StrEnum):
    """Every code an :class:`~orss.services.specs.issues.Issue` can have."""

    # ------------------------------------------------------------ reading text
    TOO_LARGE = "too_large"
    """The document is larger than the size limit."""
    TOO_DEEP = "too_deep"
    """The document nests mappings and lists deeper than the limit."""
    SYNTAX_ERROR = "syntax_error"
    """The text is not valid YAML or JSON."""
    DUPLICATE_KEY = "duplicate_key"
    """A mapping or object has the same key twice."""
    ALIAS_NOT_ALLOWED = "alias_not_allowed"
    """A YAML anchor or alias was used."""
    TAG_NOT_ALLOWED = "tag_not_allowed"
    """A YAML tag other than the plain core types was used."""
    INVALID_KEY = "invalid_key"
    """A mapping key is not a plain scalar."""
    NUMBER_TOO_LONG = "number_too_long"
    """An integer literal has too many digits."""
    NOT_A_DOCUMENT = "not_a_document"
    """The top level is not a mapping, or the text holds more than one document."""

    # ------------------------------------------------------------ document identity
    UNKNOWN_KIND = "unknown_kind"
    """``kind`` is missing or names no known document."""
    WRONG_KIND = "wrong_kind"
    """``kind`` is valid but not the kind the caller expected."""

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
    """Free text with control or bidirectional-override characters."""
    INVALID_SPECTRUM_ID = "invalid_spectrum_id"
    """A spectral-library id that is not a printable ASCII token."""
    INVALID_TIMESTAMP = "invalid_timestamp"
    """A timestamp that is not ISO 8601 in UTC."""
    ABSOLUTE_PATH = "absolute_path"
    """A file reference that is absolute (``/x``, ``C:``, ``~``)."""
    PATH_TRAVERSAL = "path_traversal"
    """A file reference with a ``..`` component."""
    URL_NOT_ALLOWED = "url_not_allowed"
    """A file reference that is a URL."""
    INVALID_PATH = "invalid_path"
    """Any other unsafe or non-portable file reference."""
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    """A file reference with an extension that is not accepted there."""
    INVALID_VALUE = "invalid_value"
    """A value rejected for a reason without a more specific code."""

    # ------------------------------------------------------------ within one document
    DUPLICATE_ID = "duplicate_id"
    """Two entries share an id."""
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
    PHYSICALLY_IMPOSSIBLE = "physically_impossible"
    """A combination of values no real instrument can have."""

    # ------------------------------------------------------------ across documents
    BAND_OUTSIDE_GRID = "band_outside_grid"
    """A sensor band's support is not covered by the run's spectral grid."""
    GRID_TOO_COARSE = "grid_too_coarse"
    """The run's grid step is too coarse to sample a band."""
    SPECTRUM_OUTSIDE_GRID = "spectrum_outside_grid"
    """An inline tabulated spectrum does not cover the run's spectral grid."""
    REFERENCE_NOT_FOUND = "reference_not_found"
    """A run's referenced document or preset could not be found or read."""
