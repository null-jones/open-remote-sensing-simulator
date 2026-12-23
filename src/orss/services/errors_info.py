"""One serialisable form for every ORSS error, for the CLI, HTTP API and MCP server.

:func:`error_info` converts any :class:`orss.errors.OrssError` (project store, specs, product
I/O, material packs, instrument model, atmosphere, job runner) into a :class:`ServiceErrorInfo`:

* ``code``: the class's stable snake_case ``code`` (the table is in ``docs/guides/error-codes.md``);
* ``message``: what went wrong and what would be valid or what to do next;
* ``field_errors``: ``(path, message)`` pairs when particular fields are at fault (job
  parameters);
* ``issues``: for a spec error, every problem in the :class:`~orss.specs.issues.Issue` format
  (:class:`~orss.services.projects.models.IssueInfo`);
* ``valid``: the accepted names, when the choice is a closed set;
* ``details``: structured data of the failure, for example ``current_revision_id`` and
  ``current_number`` for a revision conflict, ``op_index``, ``path`` and ``existing`` for a
  patch path error, ``found`` and ``supported`` for a newer project version.

An adapter maps ``code`` to its transport (an HTTP status, an MCP error) in one table and never
parses messages.
"""

import itertools
import math

from pydantic import BaseModel, ConfigDict, JsonValue

from orss.errors import JobError, OrssError, SpecError
from orss.services._common import Problem, escape_text
from orss.services.projects.models import SAFE_INTEGER, IssueInfo

__all__ = [
    "MAX_DETAIL_DEPTH",
    "MAX_DETAIL_ITEMS",
    "MAX_DETAIL_TEXT_CHARS",
    "MAX_MESSAGE_CHARS",
    "FieldError",
    "Problem",
    "ServiceErrorInfo",
    "error_info",
]

MAX_MESSAGE_CHARS = 2000
"""Longest ``message`` (longer is cut and marked ``...[truncated]``)."""
MAX_DETAIL_TEXT_CHARS = 500
"""Longest text in ``details``, ``field_errors`` and ``valid``."""
MAX_DETAIL_DEPTH = 8
"""Containers in ``details`` nested deeper than this become text."""
MAX_DETAIL_ITEMS = 100
"""Most entries kept of any list, mapping, ``issues``, ``field_errors`` or ``valid``."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FieldError(_Model):
    """One field at fault: ``path`` (for example ``parameters.steps``) and what is wrong."""

    path: str
    message: str


class ServiceErrorInfo(_Model):
    """A failure in the form interfaces return (see the module docstring). Every text is
    escaped (control, bidirectional and zero-width characters become ``\\x1b``-style escapes)
    and bounded, and no integer beyond +-(2^53 - 1) appears in ``details`` as a number."""

    code: str
    message: str
    error_type: str
    field_errors: tuple[FieldError, ...] = ()
    issues: tuple[IssueInfo, ...] = ()
    valid: tuple[str, ...] = ()
    details: dict[str, JsonValue] = {}


def _text(value: object, limit: int = MAX_DETAIL_TEXT_CHARS) -> str:
    return escape_text(value, limit)


def _json(value: object, depth: int = 0) -> JsonValue:
    """``value`` as strict-JSON data; anything else becomes its (escaped, bounded) text and
    this never raises. Integers beyond +-(2^53 - 1) and non-finite floats become text,
    containers deeper than :data:`MAX_DETAIL_DEPTH` become text, long containers are cut."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) <= SAFE_INTEGER else _text(value, 80)
    if isinstance(value, float):
        return value if math.isfinite(value) else _text(value, 80)
    if isinstance(value, str):
        return _text(value)
    if depth >= MAX_DETAIL_DEPTH:
        return _text(value)
    try:
        if isinstance(value, dict):
            return {
                _text(k, 200): _json(v, depth + 1)
                for k, v in itertools.islice(value.items(), MAX_DETAIL_ITEMS)
            }
        if isinstance(value, list | tuple):
            return [_json(v, depth + 1) for v in itertools.islice(value, MAX_DETAIL_ITEMS)]
        if isinstance(value, set | frozenset):
            items = sorted(itertools.islice(value, MAX_DETAIL_ITEMS), key=repr)
            return [_json(v, depth + 1) for v in items]
    except Exception:  # a hostile container (its iteration raised): show its type
        return _text(f"<{type(value).__name__}>")
    return _text(value)


def _issue(issue: object) -> IssueInfo:
    """An :class:`IssueInfo` for ``issue`` (an :class:`~orss.specs.issues.Issue`, or anything a
    subclass put in ``issues``, shown as text)."""
    try:
        return IssueInfo.from_issue(issue)  # type: ignore[arg-type]
    except Exception:
        return IssueInfo(
            document="",
            source="",
            path="",
            line=None,
            severity="error",
            code="unknown",
            message=_text(issue, 2000),
            value=None,
        )


def _field_error(pair: object) -> FieldError:
    if isinstance(pair, tuple | list) and len(pair) == 2:
        return FieldError(path=_text(pair[0]), message=_text(pair[1]))
    return FieldError(path="", message=_text(pair))


def _convert(exc: OrssError) -> ServiceErrorInfo:
    field_errors: tuple[FieldError, ...] = ()
    valid: tuple[str, ...] = ()
    issues: tuple[IssueInfo, ...] = ()
    if isinstance(exc, JobError):
        field_errors = tuple(
            _field_error(p) for p in itertools.islice(exc.field_errors, MAX_DETAIL_ITEMS)
        )
        valid = tuple(_text(v) for v in itertools.islice(exc.valid, MAX_DETAIL_ITEMS))
    if isinstance(exc, SpecError):
        issues = tuple(_issue(i) for i in itertools.islice(exc.issues, MAX_DETAIL_ITEMS))
    try:
        raw = exc.details
        details = {
            _text(k, 200): _json(v) for k, v in itertools.islice(raw.items(), MAX_DETAIL_ITEMS)
        }
    except Exception:  # a subclass bug must not hide the error itself
        details = {}
    return ServiceErrorInfo(
        code=_text(exc.code, 200),
        message=escape_text(exc, MAX_MESSAGE_CHARS, keep_newlines=True),
        error_type=_text(type(exc).__name__, 200),
        field_errors=field_errors,
        issues=issues,
        valid=valid,
        details=details,
    )


def error_info(exc: OrssError) -> ServiceErrorInfo:
    """Convert an ORSS exception into its serialisable form. Never raises for an OrssError,
    however its fields were built (a ``SpecError`` given a string, a ``details`` that raises, a
    ``JobError`` with malformed field errors): the worst case is a result with an empty
    ``details`` and the message text.

    Raises:
        TypeError: ``exc`` is not an :class:`~orss.errors.OrssError` (a bug, not a service
            failure: let it propagate to the adapter's internal-error handler).
    """
    if not isinstance(exc, OrssError):
        raise TypeError(f"error_info converts orss.errors.OrssError, not {type(exc).__name__}")
    try:
        return _convert(exc)
    except Exception:  # last resort: an exception whose attributes break every conversion
        return ServiceErrorInfo(
            code="orss_error",
            message=_text(type(exc).__name__, 200),
            error_type=_text(type(exc).__name__, 200),
        )
