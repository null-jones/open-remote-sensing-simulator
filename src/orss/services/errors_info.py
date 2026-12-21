"""One serialisable form for every ORSS error, for the CLI, HTTP API and MCP server.

:func:`error_info` converts any :class:`orss.errors.OrssError` (project store, specs, product
I/O, material packs, instrument model, atmosphere, job runner) into a :class:`ServiceErrorInfo`:

* ``code``: the class's stable snake_case ``code`` (the table is in ``docs/projects.md``);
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

from pydantic import BaseModel, ConfigDict, JsonValue

from orss.errors import JobError, OrssError, SpecError
from orss.services.projects.models import IssueInfo

__all__ = ["FieldError", "ServiceErrorInfo", "error_info"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FieldError(_Model):
    """One field at fault: ``path`` (for example ``parameters.steps``) and what is wrong."""

    path: str
    message: str


class ServiceErrorInfo(_Model):
    """A failure in the form interfaces return (see the module docstring)."""

    code: str
    message: str
    error_type: str
    field_errors: tuple[FieldError, ...] = ()
    issues: tuple[IssueInfo, ...] = ()
    valid: tuple[str, ...] = ()
    details: dict[str, JsonValue] = {}


def _json(value: object, depth: int = 0) -> JsonValue:
    """``value`` as JSON data; anything else becomes its text (never raises)."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if depth > 8:
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_json(v, depth + 1) for v in value]
    return str(value)


def error_info(exc: OrssError) -> ServiceErrorInfo:
    """Convert an ORSS exception into its serialisable form. Never raises for an OrssError.

    Raises:
        TypeError: ``exc`` is not an :class:`~orss.errors.OrssError` (a bug, not a service
            failure: let it propagate to the adapter's internal-error handler).
    """
    if not isinstance(exc, OrssError):
        raise TypeError(f"error_info converts orss.errors.OrssError, not {type(exc).__name__}")
    field_errors: tuple[FieldError, ...] = ()
    valid: tuple[str, ...] = ()
    issues: tuple[IssueInfo, ...] = ()
    if isinstance(exc, JobError):
        field_errors = tuple(FieldError(path=p, message=m) for p, m in exc.field_errors)
        valid = exc.valid
    if isinstance(exc, SpecError):
        issues = tuple(IssueInfo.from_issue(issue) for issue in exc.issues)
    try:
        raw = exc.details
    except Exception:  # pragma: no cover - a subclass bug must not hide the error itself
        raw = {}
    details = {str(k): _json(v) for k, v in raw.items()}
    return ServiceErrorInfo(
        code=exc.code,
        message=str(exc),
        error_type=type(exc).__name__,
        field_errors=field_errors,
        issues=issues,
        valid=valid,
        details=details,
    )
