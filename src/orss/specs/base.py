"""Shared model base, constrained types and the id, path and text rules for every spec document.

This module imports nothing heavier than pydantic, so domain packages
(``orss.scene.spec``, ``orss.instrument.spec``, ``orss.atmosphere.spec``) can
build on it without pulling in the service layer.

Every spec model derives from :class:`SpecModel`: frozen, unknown fields
rejected, NaN and infinity rejected, and an optional block given as ``null``
treated as absent (so its default applies). Scalars are validated strictly: a
number is never accepted as a string, ``true`` is never a number, and a float is
never silently truncated to an integer.

Rules defined here and applied everywhere:

- **Id rule** (:data:`Id`): 1 to 64 characters, lowercase ASCII letters,
  digits, ``_`` and ``-``, starting with a letter. ASCII only, so look-alike
  Unicode characters cannot create two ids that print the same.
- **Path rule** (:data:`RelativePath`): a relative POSIX path of portable
  file-name characters (``A-Z a-z 0-9 . _ -``). No leading ``/``, drive letter,
  ``~``, URL scheme, backslash, ``.`` or ``..`` component, empty component,
  component ending in ``.``, Windows device name (``CON``, ``NUL``, ``COM0`` to
  ``COM9``, ``LPT0`` to ``LPT9``...) or control character. Files are never opened here.
- **Spectrum id rule** (:data:`SpectrumId`): ``collection:local_id``.
- **Text rule** (:data:`Name`, :data:`Description`): bounded length, at least one
  *visible* character (after removing whitespace, combining marks and the
  invisible fillers U+115F, U+1160, U+3164, U+FFA0 and U+2800 nothing may be left
  empty), no control, format (zero-width, bidirectional, BOM), line-separator,
  surrogate, private-use or unassigned characters (``Description`` allows newline
  and tab).
- **Bounded output** (:func:`pointer_of`, :func:`name_listing`): a JSON-Pointer
  segment longer than :data:`MAX_SEGMENT_CHARS` characters is abbreviated, and a
  listing of names in a message shows at most :data:`MAX_LISTED_NAMES` names of at
  most :data:`MAX_NAME_CHARS` characters each, so no message grows with a hostile key.

Errors raised here use the stable codes in :mod:`orss.specs.codes`.
"""

import functools
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, ClassVar, Literal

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
    model_validator,
)
from pydantic_core import PydanticCustomError

from orss.specs.codes import IssueCode, Severity

__all__ = [
    "CROSS_FIELD_ERROR_TYPE",
    "DERIVED_GRID_SAMPLES",
    "ID_MAX_LENGTH",
    "ID_PATTERN",
    "MAX_INT_DIGITS",
    "MAX_LISTED_NAMES",
    "MAX_NAME_CHARS",
    "MAX_SEGMENT_CHARS",
    "MIN_FWHM_NM",
    "MIN_GRID_STEP_NM",
    "PATH_MAX_LENGTH",
    "PATH_PATTERN",
    "SPECTRUM_ID_MAX_LENGTH",
    "SPECTRUM_ID_PATTERN",
    "SUPPORTED_SCHEMA_VERSIONS",
    "Description",
    "FiniteFloat",
    "Id",
    "Metadata",
    "Name",
    "Problem",
    "RelativePath",
    "SchemaVersion",
    "SpecModel",
    "SpectrumId",
    "StrictInt",
    "UtcTimestamp",
    "check_id",
    "custom_error",
    "duplicate_problems",
    "field_title",
    "fixed_length",
    "name_listing",
    "pointer_of",
    "raise_problems",
    "range_problems",
    "safe_count",
    "shorten_name",
    "suffix_extension",
    "unit_of",
]

# --------------------------------------------------------------------------- limits

ID_MAX_LENGTH = 64
ID_PATTERN = r"^[a-z][a-z0-9_-]{0,63}$"
"""The id rule as a regular expression (also published in the JSON Schemas)."""
_ID_RE = re.compile(ID_PATTERN)

PATH_MAX_LENGTH = 1024
_COMPONENT = r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,253}[A-Za-z0-9_-])?"
_COMPONENT_RE = re.compile(f"^{_COMPONENT}$")
PATH_PATTERN = f"^{_COMPONENT}(?:/{_COMPONENT})*$"
"""The path rule's character set as a regular expression (published in the JSON Schemas)."""
_WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(10)} | {f"lpt{i}" for i in range(10)}
)

SPECTRUM_ID_MAX_LENGTH = 256
SPECTRUM_ID_PATTERN = f"^[a-z][a-z0-9_]{{0,63}}:{_COMPONENT}(?:/{_COMPONENT})*$"
"""``collection:local_id``; the local id uses the path rule's components."""
_SPECTRUM_ID_RE = re.compile(SPECTRUM_ID_PATTERN)

NAME_MAX_LENGTH = 200
DESCRIPTION_MAX_LENGTH = 4000

MIN_GRID_STEP_NM = 0.001
"""Smallest step of a run's spectral grid, in nm."""
DERIVED_GRID_SAMPLES = 3.0
"""Steps per narrowest FWHM in a spectral grid derived from the sensor."""
MIN_FWHM_NM = 0.003
"""Narrowest band FWHM a sensor may have, in nm.

The derived spectral grid has step FWHM / :data:`DERIVED_GRID_SAMPLES`, and a run's grid step is at
least :data:`MIN_GRID_STEP_NM`, so a band must have ``FWHM >= DERIVED_GRID_SAMPLES *
MIN_GRID_STEP_NM`` (= 0.003 nm) for a valid grid to exist for it. An explicit grid then needs
step <= FWHM / 2, which 0.003 nm also allows.
"""

MAX_INT_DIGITS = 30
"""Most decimal digits an integer may have anywhere in a document."""

DIVISIBILITY_TOLERANCE = 1e-6
"""How close (in steps) ``(stop - start) / step`` must be to a whole number."""

SUPPORTED_SCHEMA_VERSIONS = (0,)
"""The ``schema_version`` values this version of ORSS reads."""

# Unicode categories never allowed in free text: control, format (zero-width, bidi overrides,
# BOM), surrogate, private use, unassigned (including noncharacters), line and paragraph
# separators.
_BANNED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


# --------------------------------------------------------------------------- errors


def custom_error(code: IssueCode, message: str, **context: Any) -> PydanticCustomError:
    """A pydantic error whose ``type`` is ``code`` and whose message is ``message``.

    ``message`` goes through a context variable, so braces in user values are never
    interpreted as a template.
    """
    return PydanticCustomError(code.value, "{message}", {"message": message, **context})


MAX_SEGMENT_CHARS = 128
"""Longest JSON-Pointer segment kept whole; a longer one is abbreviated (see :func:`pointer_of`)."""
SEGMENT_PREFIX_CHARS = 64
"""How many characters of an abbreviated segment are kept."""
MAX_NAME_CHARS = 64
"""Longest name shown whole in a listing of names inside a message."""
MAX_LISTED_NAMES = 20
"""Most names shown in a listing inside a message; the rest are counted."""


def _escape(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def abbreviate_segment(segment: str, original_length: int | None = None) -> str:
    """``segment`` unchanged if it has at most :data:`MAX_SEGMENT_CHARS` characters.

    Otherwise its first :data:`SEGMENT_PREFIX_CHARS` characters, then ``…(N chars)``
    with N the segment's original length, so the node is still recognisable.
    """
    if len(segment) <= MAX_SEGMENT_CHARS:
        return segment
    length = len(segment) if original_length is None else original_length
    return f"{segment[:SEGMENT_PREFIX_CHARS]}\u2026({length} chars)"


def pointer_of(parts: Iterable[str | int]) -> str:
    """Join path parts into an RFC 6901 JSON Pointer (``""`` for no parts).

    A part longer than :data:`MAX_SEGMENT_CHARS` characters is abbreviated to its
    first 64 characters, ``…`` and ``(N chars)`` with its length N, so a hostile key
    cannot make a path (and every issue at it) huge. Such a pointer names the node
    approximately; keys that differ only after the prefix and have equal length
    share one.
    """
    out: list[str] = []
    for part in parts:
        text = part if type(part) is str else str(part)
        if len(text) > MAX_SEGMENT_CHARS:
            text = _escape(text[:SEGMENT_PREFIX_CHARS]) + f"\u2026({len(text)} chars)"
        elif "~" in text or "/" in text:
            text = _escape(text)
        out.append("/")
        out.append(text)
    return "".join(out)


def shorten_name(name: str) -> str:
    """``name`` cut to :data:`MAX_NAME_CHARS` characters, ending in ``…`` if it was cut."""
    return name if len(name) <= MAX_NAME_CHARS else name[: MAX_NAME_CHARS - 1] + "\u2026"


def name_listing(names: Sequence[str], *, quote: bool = True) -> str:
    """A comma-separated listing of names for a message, bounded in size.

    At most :data:`MAX_LISTED_NAMES` names, each cut to :data:`MAX_NAME_CHARS`
    characters, then ``, ... (N in all)`` when there are more. Names are shown with
    :func:`repr` unless ``quote`` is false.
    """
    shown = [shorten_name(n) for n in names[:MAX_LISTED_NAMES]]
    text = ", ".join(repr(n) if quote else n for n in shown)
    return text + (f", ... ({len(names)} in all)" if len(names) > MAX_LISTED_NAMES else "")


RELATED_PLACEHOLDER = "{related}"


@dataclass(frozen=True, slots=True)
class Problem:
    """One problem found by a model rule.

    ``path`` is relative to the model that found it (field names, mapping keys and
    list indices as they appear in the document). ``related`` is another location
    relative to the same model, mentioned in ``message`` through the placeholder
    ``{related}``, which is replaced by its full JSON Pointer.
    """

    path: tuple[str | int, ...]
    code: IssueCode
    message: str
    value: object = None
    related: tuple[str | int, ...] | None = None
    severity: Severity = Severity.ERROR

    def render(self, prefix: Sequence[str | int] = ()) -> str:
        """The message with ``{related}`` replaced by its pointer below ``prefix``."""
        if self.related is None:
            return self.message
        return self.message.replace(RELATED_PLACEHOLDER, pointer_of([*prefix, *self.related]))


CROSS_FIELD_ERROR_TYPE = "cross_field"
"""Pydantic error type that carries a tuple of :class:`Problem` in its context."""


def raise_problems(problems: Sequence[Problem]) -> None:
    """Raise every error-severity problem at once as one pydantic error, or return.

    :func:`orss.specs.issues.issues_from_validation_error` expands it back into
    one issue per problem.
    """
    errors = tuple(p for p in problems if p.severity is Severity.ERROR)
    if not errors:
        return
    shown = "; ".join(f"{pointer_of(p.path) or '/'}: {p.render()}" for p in errors[:5])
    summary = shown + (f"; and {len(errors) - 5} more" if len(errors) > 5 else "")
    raise PydanticCustomError(
        CROSS_FIELD_ERROR_TYPE, "{message}", {"message": summary, "problems": errors}
    )


def duplicate_problems(
    values: Iterable[tuple[tuple[str | int, ...], object]],
    *,
    what: str,
    code: IssueCode = IssueCode.DUPLICATE_ID,
    limit: int | None = None,
) -> list[Problem]:
    """Report every repeat of a value, naming the first occurrence.

    ``values`` yields ``(path, value)`` pairs; unhashable values are skipped (they
    are reported as type errors elsewhere). With ``limit`` it stops after
    ``limit`` + 1 problems.
    """
    first_seen: dict[object, tuple[str | int, ...]] = {}
    problems: list[Problem] = []
    for path, value in values:
        if limit is not None and len(problems) > limit:
            break
        try:
            first = first_seen.get(value)
        except TypeError:
            continue
        if first is not None:
            problems.append(
                Problem(
                    path,
                    code,
                    f"{what} {_brief(value)} is already used at {RELATED_PLACEHOLDER}; "
                    f"each {what} must be unique",
                    value,
                    related=first,
                )
            )
        else:
            first_seen[value] = path
    return problems


def _brief(value: object) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= 80 else text[:79] + "\u2026"


def safe_count(quotient: float, limit: int) -> int:
    """``floor(quotient)`` for a non-negative ratio, or ``limit + 1`` if it is huge or not finite.

    Used wherever a count is a ratio of user values, so that a tiny divisor gives
    a "too many" issue instead of an ``OverflowError``.
    """
    if not math.isfinite(quotient) or quotient >= limit + 1:
        return limit + 1
    return math.floor(quotient)


def range_problems(start: float, stop: float, step: float, limit: int, what: str) -> list[Problem]:
    """Problems with a start/stop/step range: start < stop, at most ``limit`` values, whole steps.

    ``stop`` is the last value. Shared by the regular band generator and the run's grid.
    """
    if not start < stop:
        return [
            Problem(
                ("stop_nm",),
                IssueCode.INVALID_RANGE,
                f"must be greater than start_nm ({start!r} nm); got {stop!r} nm",
                stop,
            )
        ]
    steps = (stop - start) / step
    if not math.isfinite(steps) or steps + 1 > limit:
        return [
            Problem(
                ("step_nm",),
                IssueCode.TOO_MANY,
                f"gives more than {limit} {what} from {start!r} to {stop!r} nm; step_nm must be "
                f"at least {(stop - start) / (limit - 1):.6g} nm",
                step,
            )
        ]
    if abs(steps - round(steps)) > DIVISIBILITY_TOLERANCE:
        nearest = start + max(1, round(steps)) * step
        return [
            Problem(
                ("stop_nm",),
                IssueCode.INVALID_RANGE,
                f"must be start_nm plus a whole number of steps of {step!r} nm, so that the "
                f"last value is exactly stop_nm; got {stop!r} nm, {steps:.6g} steps from start_nm "
                f"(nearest valid: {nearest:.10g} nm)",
                stop,
            )
        ]
    return []


# --------------------------------------------------------------------------- units and titles

_UNITS = (
    ("_electrons_per_s", "electrons/s"),
    ("_electrons_per_dn", "electrons/DN"),
    ("_electrons", "electrons"),
    ("_deg", "degrees"),
    ("_hpa", "hPa"),
    ("_du", "DU"),
    ("_au", "AU"),
    ("_per_ha", "per hectare"),
    ("_nm", "nm"),
    ("_um", "µm"),
    ("_mm", "mm"),
    ("_cm", "cm"),
    ("_m", "m"),
    ("_s", "s"),
)
_DIMENSIONLESS = frozenset({"aod_550nm", "aod"})
_TITLE_WORDS = {
    "fwhm": "FWHM",
    "gsd": "GSD",
    "brdf": "BRDF",
    "aod": "AOD",
    "utc": "UTC",
    "dn": "DN",
    "id": "ID",
    "ids": "IDs",
}
_SPECIAL_TITLES = {"aod_550nm": "AOD at 550 nm"}


def unit_of(field_name: str | None) -> str:
    """The unit a field's name declares (``solar_zenith_deg`` gives ``degrees``), or ``""``."""
    if field_name is None or field_name in _DIMENSIONLESS:
        return ""
    return next((unit for suffix, unit in _UNITS if field_name.endswith(suffix)), "")


def field_title(field_name: str, _info: object = None) -> str:
    """Form label: words from the name, acronyms in capitals, unit in brackets.

    ``solar_zenith_deg`` gives ``Solar zenith (degrees)``; ``fwhm_nm`` gives
    ``FWHM (nm)``; ``aod_550nm`` gives ``AOD at 550 nm``.
    """
    if field_name in _SPECIAL_TITLES:
        return _SPECIAL_TITLES[field_name]
    base, unit = field_name, ""
    if field_name not in _DIMENSIONLESS:
        for suffix, label in _UNITS:
            if field_name.endswith(suffix):
                base, unit = field_name[: -len(suffix)], label
                break
    words = [_TITLE_WORDS.get(word, word) for word in base.split("_") if word]
    if words and words[0] == words[0].lower():
        words[0] = words[0][:1].upper() + words[0][1:]
    text = " ".join(words)
    return f"{text} ({unit})" if unit else text


# --------------------------------------------------------------------------- the base model


@functools.cache
def _null_defaulted_fields(model: type[BaseModel]) -> frozenset[str]:
    """Fields of ``model`` whose default is not ``None`` (a ``null`` there means "use it"),
    without those the model lists in ``null_means_none``."""
    return frozenset(
        name
        for name, info in model.model_fields.items()
        if not info.is_required() and info.get_default(call_default_factory=True) is not None
    ) - getattr(model, "null_means_none", frozenset())


class SpecModel(BaseModel):
    """Base of every spec model: frozen, unknown fields rejected, no NaN or infinity.

    A field given as ``null`` whose default is not ``null`` (an optional block such
    as ``optics``) is treated as absent, so its default applies, unless the model names it in
    ``null_means_none``: there ``null`` stays and means none. Models with
    mapping fields (``materials``, ``objects``) are not hashable.

    Top-level documents override :meth:`raw_problems` (cross-field rules run on
    raw data, so they are reported even when other fields are invalid) and
    :meth:`spec_warnings`.
    """

    null_means_none: ClassVar[frozenset[str]] = frozenset()

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=False,
        regex_engine="python-re",
        field_title_generator=field_title,
    )

    @model_validator(mode="before")
    @classmethod
    def _null_means_default(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        names = _null_defaulted_fields(cls)
        if not any(data.get(name, ...) is None for name in names):
            return data
        return {k: v for k, v in data.items() if not (v is None and k in names)}

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Cross-field problems found tolerantly in raw (possibly invalid) data.

        Collects at most ``limit`` + 1 problems and then stops: a list longer than
        ``limit`` means "and more".
        """
        del data, limit
        return []

    def spec_warnings(self) -> list[Problem]:
        """Warnings about a valid document (paths from the document root)."""
        return []


# --------------------------------------------------------------------------- scalar types

FiniteFloat = Annotated[float, Strict(), AllowInfNan(False)]
"""A finite float. Integers are accepted and converted; strings and booleans are not."""

StrictInt = Annotated[int, Strict()]
"""An integer. Floats (even ``3.0``), strings and booleans are rejected."""


def _check_schema_version(value: object) -> object:
    if type(value) is not int:
        raise custom_error(
            IssueCode.WRONG_TYPE,
            f"must be the integer {SUPPORTED_SCHEMA_VERSIONS[-1]}; got {_describe(value)}",
        )
    if value not in SUPPORTED_SCHEMA_VERSIONS:
        raise custom_error(
            IssueCode.UNSUPPORTED_VERSION,
            f"schema_version {value} is not supported; this version of ORSS reads "
            f"schema_version {', '.join(str(v) for v in SUPPORTED_SCHEMA_VERSIONS)}",
        )
    return value


def _describe(value: object) -> str:
    if isinstance(value, bool):
        return f"boolean {str(value).lower()}"
    if isinstance(value, float):
        return f"number {value!r}"
    if isinstance(value, str):
        return f"string {value[:40]!r}"
    return type(value).__name__


SchemaVersion = Annotated[
    Literal[0],
    BeforeValidator(_check_schema_version),
    WithJsonSchema({"type": "integer", "const": 0}),
]
"""Schema version 0: an integer (not ``false`` or ``0.0``); other integers are unsupported."""


def check_id(value: str) -> str:
    """Raise ``invalid_id`` unless ``value`` follows the id rule; return it unchanged."""
    if _ID_RE.fullmatch(value) is None:
        if not value:
            reason = "is empty"
        elif len(value) > ID_MAX_LENGTH:
            reason = f"is {len(value)} characters long (at most {ID_MAX_LENGTH})"
        elif not ("a" <= value[0] <= "z"):
            reason = "does not start with a lowercase letter"
        else:
            bad = next(
                c for c in value if not (c.isascii() and (c.islower() or c.isdigit() or c in "_-"))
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
    AfterValidator(check_id),
    WithJsonSchema(
        {"type": "string", "pattern": ID_PATTERN, "minLength": 1, "maxLength": ID_MAX_LENGTH}
    ),
]
"""A short identifier following the id rule (see the module docstring)."""


def _bad_component(component: str) -> str | None:
    """Why a path component is not portable, or ``None``."""
    if component == "..":
        return "'..'"
    if _COMPONENT_RE.fullmatch(component) is None:
        if component.endswith("."):
            return f"{component[:40]!r} (it ends in '.')"
        return f"{component[:40]!r}"
    if component.split(".", 1)[0].lower() in _WINDOWS_DEVICES:
        return f"{component!r} (a reserved Windows device name)"
    return None


def _check_spectrum_id(value: str) -> str:
    if len(value) > SPECTRUM_ID_MAX_LENGTH or _SPECTRUM_ID_RE.fullmatch(value) is None:
        raise custom_error(
            IssueCode.INVALID_SPECTRUM_ID,
            "must be a spectral-library id 'collection:local_id' such as "
            "'usgs_splib07:grass_golden_dry': the collection uses lowercase letters, digits and "
            "'_'; the local id uses A-Z a-z 0-9 . _ - with '/' between parts, no '..' and no "
            f"part ending in '.'; at most {SPECTRUM_ID_MAX_LENGTH} characters; got {value[:80]!r}",
        )
    local = value.split(":", 1)[1]
    for component in local.split("/"):
        if _bad_component(component) is not None:
            raise custom_error(
                IssueCode.INVALID_SPECTRUM_ID,
                f"must be a spectral-library id 'collection:local_id'; part {component[:40]!r} of "
                f"{value[:80]!r} is a reserved name",
            )
    return value


SpectrumId = Annotated[
    str,
    Strict(),
    AfterValidator(_check_spectrum_id),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": SPECTRUM_ID_PATTERN,
            "minLength": 3,
            "maxLength": SPECTRUM_ID_MAX_LENGTH,
        }
    ),
]
"""An opaque spectral-library id ``collection:local_id``; existence is checked later."""


_INVISIBLE_FILLERS = frozenset("\u115f\u1160\u3164\uffa0\u2800")
"""Characters that draw nothing but are letters or symbols to Unicode: the Hangul fillers and the
braille blank. (Zero-width and other format characters are banned outright.)"""


def _is_visible(char: str) -> bool:
    """Whether ``char`` can be seen: not whitespace, a combining mark or an invisible filler."""
    return not (
        char.isspace()
        or char in _INVISIBLE_FILLERS
        or unicodedata.category(char) in ("Mn", "Mc", "Me")
    )


def _text_checker(max_length: int, *, multiline: bool) -> Callable[[str], str]:
    allowed = "\n\t" if multiline else ""

    def check(value: str) -> str:
        if len(value) > max_length:
            raise custom_error(
                IssueCode.WRONG_LENGTH,
                f"must be at most {max_length} characters; got {len(value)} characters",
            )
        if not any(_is_visible(char) for char in value):
            raise custom_error(
                IssueCode.INVALID_TEXT,
                "must contain at least one visible character (not only spaces, combining marks "
                "or invisible fillers); omit the field instead of leaving it blank",
            )
        for char in value:
            if char not in allowed and unicodedata.category(char) in _BANNED_CATEGORIES:
                where = "" if multiline else " (newlines and tabs are not allowed here)"
                raise custom_error(
                    IssueCode.INVALID_TEXT,
                    "must not contain control, zero-width, bidirectional, line-separator, "
                    f"private-use or unassigned characters{where}; found U+{ord(char):04X}",
                )
        return value

    return check


Name = Annotated[
    str,
    Strict(),
    AfterValidator(_text_checker(NAME_MAX_LENGTH, multiline=False)),
    WithJsonSchema({"type": "string", "minLength": 1, "maxLength": NAME_MAX_LENGTH}),
]
"""One line of visible free text, at most 200 characters."""

Description = Annotated[
    str,
    Strict(),
    AfterValidator(_text_checker(DESCRIPTION_MAX_LENGTH, multiline=True)),
    WithJsonSchema({"type": "string", "minLength": 1, "maxLength": DESCRIPTION_MAX_LENGTH}),
]
"""Visible free text that may span lines, at most 4000 characters."""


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
    if any(unicodedata.category(c) in _BANNED_CATEGORIES for c in value):
        raise fail(IssueCode.INVALID_PATH, "contains a control or invisible character")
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
        bad = _bad_component(component)
        if bad is not None:
            raise fail(
                IssueCode.INVALID_PATH,
                f"has component {bad}; each component must use only A-Z a-z 0-9 . _ -, start "
                "with a letter, digit or '_', not end in '.', and not be a Windows device name",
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
    """The lowercase extension of ``path`` including the dot, or ``""``."""
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


def fixed_length(n: int, labels: str) -> Callable[[object], object]:
    """A before-validator that requires a list of exactly ``n`` items (``labels`` names them)."""

    def check(value: object) -> object:
        if isinstance(value, list | tuple) and len(value) != n:
            raise custom_error(
                IssueCode.WRONG_LENGTH,
                f"must be a list of exactly {n} numbers {labels}; got {len(value)} items",
            )
        return value

    return check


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
            IssueCode.INVALID_TIMESTAMP, f"{_TIMESTAMP_HELP}; got {_describe(value)}"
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
        description="Sources for the values in this document, one per entry, each with a title "
        "and a URL or DOI. Required in practice for presets.",
    )
