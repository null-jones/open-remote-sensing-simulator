"""Shared model base, constrained types and the id and path rules for every spec document.

Every spec model derives from :class:`SpecModel`: frozen, unknown fields rejected,
NaN and infinity rejected. Scalars are validated strictly: a number is never
accepted as a string, ``true`` is never accepted as a number, and a float is
never silently truncated to an integer.

Rules defined here and applied everywhere:

- **Id rule** (:data:`Id`): 1 to 64 characters, lowercase ASCII letters,
  digits, ``_`` and ``-``, starting with a letter. Used for material, object,
  band, class and preset ids. ASCII only, so look-alike Unicode characters
  cannot create two ids that print the same.
- **Path rule** (:data:`RelativePath`): a relative POSIX path of portable
  file-name characters. No leading ``/``, drive letter, ``~``, URL scheme,
  backslash, ``.`` or ``..`` component, empty component or control character.
  Files are never opened here.
- **Text rule** (:data:`Name`, :data:`Description`): bounded length, no control
  characters (``Description`` allows newline and tab) and no bidirectional
  override characters, which can make text display differently from what it is.

Errors raised here use the stable codes in :mod:`orss.services.specs.codes`.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AllowInfNan,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    Strict,
    WithJsonSchema,
)
from pydantic_core import PydanticCustomError

from orss.services.specs.codes import IssueCode

__all__ = [
    "CROSS_FIELD_ERROR_TYPE",
    "ID_MAX_LENGTH",
    "ID_PATTERN",
    "MAX_LIST_ITEMS",
    "PATH_MAX_LENGTH",
    "PATH_PATTERN",
    "SPECTRUM_ID_MAX_LENGTH",
    "Description",
    "FiniteFloat",
    "Id",
    "Metadata",
    "Name",
    "NonNegativeFloat",
    "PositiveFloat",
    "Problem",
    "RelativePath",
    "SchemaVersion0",
    "SpecModel",
    "SpectrumId",
    "StrictInt",
    "UtcTimestamp",
    "Vec2",
    "Vec3",
    "check_unique",
    "custom_error",
    "duplicate_problems",
    "field_title",
    "fixed_length",
    "raise_problems",
    "suffix_extension",
    "unit_of",
]

# --------------------------------------------------------------------------- limits

ID_MAX_LENGTH = 64
"""Longest id, in characters."""

ID_PATTERN = r"^[a-z][a-z0-9_-]{0,63}$"
"""The id rule as a regular expression (also published in the JSON Schemas)."""

_ID_RE = re.compile(ID_PATTERN)

PATH_MAX_LENGTH = 1024
"""Longest file reference, in characters."""

_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,254}$")
PATH_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,254}(/[A-Za-z0-9_][A-Za-z0-9._-]{0,254})*$"
"""The path rule as a regular expression (also published in the JSON Schemas)."""

SPECTRUM_ID_MAX_LENGTH = 256
"""Longest spectral-library id, in characters."""

_SPECTRUM_ID_RE = re.compile(r"^[A-Za-z0-9][\x21-\x7e]{0,255}$")

MAX_LIST_ITEMS = 10_000
"""Default upper bound on the length of any list in a document."""

NAME_MAX_LENGTH = 200
DESCRIPTION_MAX_LENGTH = 4000

# Unicode bidirectional controls: they make text render in a different order from its content.
_BIDI_CONTROLS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


# --------------------------------------------------------------------------- errors


def custom_error(code: IssueCode, message: str, **context: Any) -> PydanticCustomError:
    """Build a pydantic error whose ``type`` is ``code`` and whose message is ``message``.

    ``message`` is passed through a context variable, so braces in user values are
    never interpreted as a template.
    """
    return PydanticCustomError(code.value, "{message}", {"message": message, **context})


@dataclass(frozen=True, slots=True)
class Problem:
    """One cross-field problem found by a model validator.

    ``path`` is relative to the model that found the problem: field names and list
    indices, exactly as they appear in the document. ``related`` is another
    location, relative to the same model, that the message mentions through the
    placeholder ``{related}`` (for example the first of two duplicates); the
    placeholder is replaced by that location's full JSON Pointer.
    """

    path: tuple[str | int, ...]
    code: IssueCode
    message: str
    value: object = None
    related: tuple[str | int, ...] | None = None

    def render(self, prefix: Sequence[str | int] = ()) -> str:
        """The message with ``{related}`` replaced by its pointer below ``prefix``."""
        if self.related is None:
            return self.message
        pointer = "".join(
            "/" + str(p).replace("~", "~0").replace("/", "~1") for p in (*prefix, *self.related)
        )
        return self.message.replace(RELATED_PLACEHOLDER, pointer)


RELATED_PLACEHOLDER = "{related}"


CROSS_FIELD_ERROR_TYPE = "cross_field"
"""Pydantic error type that carries a tuple of :class:`Problem` in its context."""


def raise_problems(problems: Sequence[Problem]) -> None:
    """Raise every problem at once as one pydantic error, or return if there are none.

    :func:`orss.services.specs.issues.issues_from_validation_error` expands the
    error back into one issue per problem.
    """
    if not problems:
        return
    summary = "; ".join(
        f"{'/'.join(str(p) for p in problem.path) or '(document)'}: {problem.render()}"
        for problem in problems
    )
    raise PydanticCustomError(
        CROSS_FIELD_ERROR_TYPE, "{message}", {"message": summary, "problems": tuple(problems)}
    )


def duplicate_problems(
    values: Iterable[object],
    *,
    path: Callable[[int], tuple[str | int, ...]],
    what: str,
    code: IssueCode = IssueCode.DUPLICATE_ID,
) -> list[Problem]:
    """Report every repeat of a value, naming the first occurrence.

    ``path(i)`` gives the document path of item ``i``; ``what`` names the value in
    the message (for example ``"object id"``).
    """
    first_seen: dict[object, int] = {}
    problems: list[Problem] = []
    for index, value in enumerate(values):
        if value in first_seen:
            problems.append(
                Problem(
                    path(index),
                    code,
                    f"{what} {value!r} is already used at {RELATED_PLACEHOLDER}; "
                    f"each {what} must be unique",
                    value,
                    related=path(first_seen[value]),
                )
            )
        else:
            first_seen[value] = index
    return problems


def check_unique(values: Iterable[object]) -> bool:
    """Return whether ``values`` has no repeats (for hashable values)."""
    seen: set[object] = set()
    for value in values:
        if value in seen:
            return False
        seen.add(value)
    return True


# --------------------------------------------------------------------------- units and titles

_UNITS = (
    ("_electrons_per_s", "electrons/s"),
    ("_electrons_per_dn", "electrons/DN"),
    ("_electrons", "electrons"),
    ("_deg", "degrees"),
    ("_hpa", "hPa"),
    ("_du", "DU"),
    ("_nm", "nm"),
    ("_um", "µm"),
    ("_mm", "mm"),
    ("_cm", "cm"),
    ("_m", "m"),
    ("_s", "s"),
)
_DIMENSIONLESS = frozenset({"aod_550nm"})


def unit_of(field_name: str | None) -> str:
    """The unit a field's name declares (``solar_zenith_deg`` gives ``degrees``), or ``""``."""
    if field_name is None or field_name in _DIMENSIONLESS:
        return ""
    for suffix, unit in _UNITS:
        if field_name.endswith(suffix):
            return unit
    return ""


def field_title(field_name: str, _info: object = None) -> str:
    """Form label for a field: words from its name with the unit in brackets.

    ``solar_zenith_deg`` becomes ``Solar zenith (degrees)``; ``aod_550nm`` becomes
    ``Aod 550nm``.
    """
    base, unit = field_name, ""
    if field_name not in _DIMENSIONLESS:
        for suffix, label in _UNITS:
            if field_name.endswith(suffix):
                base, unit = field_name[: -len(suffix)], label
                break
    words = base.replace("_", " ").strip()
    words = words[:1].upper() + words[1:]
    return f"{words} ({unit})" if unit else words


# --------------------------------------------------------------------------- the base model


class SpecModel(BaseModel):
    """Base of every spec model: frozen, unknown fields rejected, no NaN or infinity."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=False,
        str_strip_whitespace=False,
        use_enum_values=False,
        regex_engine="python-re",
        field_title_generator=field_title,
    )


# --------------------------------------------------------------------------- scalar types


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise custom_error(IssueCode.WRONG_TYPE, f"must be a number, not a boolean; got {value!r}")
    return value


FiniteFloat = Annotated[float, Strict(), AllowInfNan(False)]
"""A finite float. Integers are accepted and converted; strings and booleans are not."""

PositiveFloat = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0)]
"""A finite float greater than zero."""

NonNegativeFloat = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0)]
"""A finite float of zero or more."""

StrictInt = Annotated[int, Strict()]
"""An integer. Floats (even ``3.0``), strings and booleans are rejected."""

SchemaVersion0 = Annotated[Literal[0], BeforeValidator(_reject_bool)]
"""Schema version 0. ``false`` is rejected even though it equals 0 in Python."""


def _check_id(value: str) -> str:
    if _ID_RE.fullmatch(value) is None:
        if not value:
            reason = "is empty"
        elif len(value) > ID_MAX_LENGTH:
            reason = f"is {len(value)} characters long (at most {ID_MAX_LENGTH})"
        elif not ("a" <= value[0] <= "z"):
            reason = "does not start with a lowercase letter"
        else:
            bad = next(
                c
                for c in value[1:]
                if not (c.isascii() and (c.islower() or c.isdigit() or c in "_-"))
            )
            reason = f"contains {bad!r}"
        raise custom_error(
            IssueCode.INVALID_ID,
            f"must be an id: 1 to {ID_MAX_LENGTH} characters of lowercase letters a-z, digits, "
            f"'_' or '-', starting with a letter; {value[:80]!r} {reason}",
        )
    return value


Id = Annotated[
    str,
    Strict(),
    AfterValidator(_check_id),
    WithJsonSchema(
        {"type": "string", "pattern": ID_PATTERN, "minLength": 1, "maxLength": ID_MAX_LENGTH}
    ),
]
"""A short identifier following the id rule (see the module docstring)."""


def _check_spectrum_id(value: str) -> str:
    if _SPECTRUM_ID_RE.fullmatch(value) is None:
        raise custom_error(
            IssueCode.INVALID_SPECTRUM_ID,
            f"must be a spectral-library id: 1 to {SPECTRUM_ID_MAX_LENGTH} printable ASCII "
            "characters "
            f"without spaces, starting with a letter or digit, for example "
            f"'usgs_splib07:grass_golden_dry'; got {value[:80]!r}",
        )
    return value


SpectrumId = Annotated[
    str,
    Strict(),
    AfterValidator(_check_spectrum_id),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": _SPECTRUM_ID_RE.pattern,
            "minLength": 1,
            "maxLength": SPECTRUM_ID_MAX_LENGTH,
        }
    ),
]
"""An opaque spectral-library id. Its existence is checked later, not here."""


def _text_checker(max_length: int, *, multiline: bool) -> Callable[[str], str]:
    allowed_controls = "\n\t" if multiline else ""

    def check(value: str) -> str:
        if len(value) > max_length:
            raise custom_error(
                IssueCode.WRONG_LENGTH,
                f"must be at most {max_length} characters; got {len(value)} characters",
            )
        for char in value:
            if char in _BIDI_CONTROLS or (
                unicodedata.category(char) in ("Cc", "Cs") and char not in allowed_controls
            ):
                where = "" if multiline else " (newlines and tabs are not allowed here)"
                raise custom_error(
                    IssueCode.INVALID_TEXT,
                    f"must not contain control or bidirectional-override characters{where}; "
                    f"found U+{ord(char):04X}",
                )
        return value

    return check


Name = Annotated[
    str,
    Strict(),
    AfterValidator(_text_checker(NAME_MAX_LENGTH, multiline=False)),
    WithJsonSchema({"type": "string", "maxLength": NAME_MAX_LENGTH}),
]
"""One line of free text, at most 200 characters."""

Description = Annotated[
    str,
    Strict(),
    AfterValidator(_text_checker(DESCRIPTION_MAX_LENGTH, multiline=True)),
    WithJsonSchema({"type": "string", "maxLength": DESCRIPTION_MAX_LENGTH}),
]
"""Free text that may span lines, at most 4000 characters."""


_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:")


def _check_relative_path(value: str) -> str:
    def fail(code: IssueCode, reason: str) -> PydanticCustomError:
        return custom_error(
            code,
            "must be a relative POSIX path such as 'meshes/car.obj', resolved against the "
            f"directory of this document; {value[:120]!r} {reason}",
        )

    if not value:
        raise fail(IssueCode.INVALID_PATH, "is empty")
    if len(value) > PATH_MAX_LENGTH:
        raise fail(IssueCode.INVALID_PATH, f"is longer than {PATH_MAX_LENGTH} characters")
    if any(unicodedata.category(c) in ("Cc", "Cs") or c in _BIDI_CONTROLS for c in value):
        raise fail(IssueCode.INVALID_PATH, "contains a control character")
    if "\\" in value:
        raise fail(IssueCode.INVALID_PATH, "contains a backslash; use '/' between directories")
    if value.startswith(("/", "~")) or _DRIVE_RE.match(value):
        raise fail(IssueCode.ABSOLUTE_PATH, "is absolute")
    if _SCHEME_RE.match(value):
        raise fail(
            IssueCode.URL_NOT_ALLOWED, "is a URL; only files next to the document are allowed"
        )
    components = value.split("/")
    if ".." in components:
        raise fail(
            IssueCode.PATH_TRAVERSAL, "contains '..'; it may not leave the document's directory"
        )
    if "." in components:
        raise fail(IssueCode.INVALID_PATH, "contains a '.' component; remove './'")
    if "" in components:
        raise fail(IssueCode.INVALID_PATH, "has an empty component ('//' or a trailing '/')")
    for component in components:
        if _COMPONENT_RE.fullmatch(component) is None:
            raise fail(
                IssueCode.INVALID_PATH,
                f"has component {component[:80]!r}; each component must use only A-Z a-z 0-9 . _ - "
                "and start with a letter, digit or '_'",
            )
    return value


RelativePath = Annotated[
    str,
    Strict(),
    AfterValidator(_check_relative_path),
    WithJsonSchema({"type": "string", "pattern": PATH_PATTERN, "maxLength": PATH_MAX_LENGTH}),
]
"""A safe relative file reference (see the module docstring). The file is not opened."""


def suffix_extension(path: str) -> str:
    """Return the lowercase extension of ``path`` including the dot, or ``""``."""
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


# --------------------------------------------------------------------------- vectors


def fixed_length(n: int, labels: str) -> Callable[[object], object]:
    """A before-validator that requires a list of exactly ``n`` items.

    ``labels`` describes the items in the message, for example ``"[x, y, z]"``.
    """

    def check(value: object) -> object:
        if isinstance(value, list | tuple) and len(value) != n:
            raise custom_error(
                IssueCode.WRONG_LENGTH,
                f"must be a list of exactly {n} numbers {labels}; got {len(value)} items",
            )
        return value

    return check


Vec3 = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat], BeforeValidator(fixed_length(3, "[x, y, z]"))
]
"""Three finite floats, written as a list ``[x, y, z]``."""

Vec2 = Annotated[tuple[FiniteFloat, FiniteFloat], BeforeValidator(fixed_length(2, "[x, y]"))]
"""Two finite floats, written as a list ``[x, y]``."""


# --------------------------------------------------------------------------- timestamps

_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(\.\d{1,6})?(Z|\+00:00)$"
)
_TIMESTAMP_HELP = (
    "must be an ISO 8601 UTC timestamp such as '2024-06-21T10:30:00Z' "
    "(seconds required, optional fraction of up to 6 digits, ending in 'Z' or '+00:00')"
)


def _parse_utc(value: object) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise custom_error(
                IssueCode.INVALID_TIMESTAMP, f"{_TIMESTAMP_HELP}; got a non-UTC datetime"
            )
        return value.astimezone(UTC)
    if not isinstance(value, str):
        raise custom_error(
            IssueCode.INVALID_TIMESTAMP, f"{_TIMESTAMP_HELP}; got {type(value).__name__} {value!r}"
        )
    if _TIMESTAMP_RE.fullmatch(value) is None:
        raise custom_error(IssueCode.INVALID_TIMESTAMP, f"{_TIMESTAMP_HELP}; got {value[:80]!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise custom_error(
            IssueCode.INVALID_TIMESTAMP, f"{_TIMESTAMP_HELP}; got {value!r} ({exc})"
        ) from None
    return parsed.astimezone(UTC)


def _format_utc(value: datetime) -> str:
    text = value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    if value.microsecond:
        text += f".{value.microsecond:06d}".rstrip("0")
    return text + "Z"


UtcTimestamp = Annotated[
    datetime,
    BeforeValidator(_parse_utc),
    PlainSerializer(_format_utc, return_type=str),
    WithJsonSchema({"type": "string", "format": "date-time", "pattern": _TIMESTAMP_RE.pattern}),
]
"""A UTC instant, written as ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``."""


# --------------------------------------------------------------------------- metadata


class Metadata(SpecModel):
    """Human-facing description of a document. Has no effect on the simulation."""

    name: Name | None = Field(default=None, description="Short human-readable name.")
    description: Description | None = Field(
        default=None, description="Longer free-text description; may span lines."
    )
    references: tuple[Description, ...] = Field(
        default=(),
        max_length=50,
        description=(
            "Sources for the values in this document, one per entry, each with a title and "
            "a URL or DOI. Required in practice for presets."
        ),
    )
