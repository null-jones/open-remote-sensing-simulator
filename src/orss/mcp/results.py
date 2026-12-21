"""Turning service results and errors into MCP results.

Every result is text (compact JSON, plus verbatim blocks for documents so that a model reads
YAML rather than an escaped string). A failure is a result with ``is_error`` whose JSON is
``{"error": ...}`` in the shared :class:`~orss.services.errors_info.ServiceErrorInfo` form.
"""

import base64
import json
from collections.abc import Sequence
from typing import Any

import mcp_types as types
from pydantic import BaseModel, ValidationError

from orss.errors import OrssError
from orss.services.errors_info import error_info
from orss.services.projects.models import IssueInfo

__all__ = [
    "MAX_IMAGE_BYTES",
    "MAX_ISSUES_SHOWN",
    "compact",
    "failure",
    "internal_error",
    "invalid_arguments",
    "issues",
    "png_image",
    "result",
    "service_error",
]

MAX_ISSUES_SHOWN = 20
"""Most validation issues returned by one call (the total is always given)."""
MAX_IMAGE_BYTES = 5 * 1024 * 1024
"""Largest PNG returned as image content."""

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# Keys that only mean something when they hold something.
_OMIT_IF_EMPTY = frozenset(
    {"problems", "warnings", "issues", "field_errors", "valid", "details", "log_tail"}
)


def compact(value: object) -> object:
    """``value`` with models dumped and nulls and empty strings left out (empty lists only for
    the keys where absence says the same)."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        out = {k: compact(v) for k, v in value.items()}
        return {
            k: v
            for k, v in out.items()
            if v is not None and v != "" and not (k in _OMIT_IF_EMPTY and v in ([], {}))
        }
    if isinstance(value, list | tuple):
        return [compact(v) for v in value]
    return value


def _json_text(value: object) -> types.TextContent:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return types.TextContent(type="text", text=text)


def result(
    data: object,
    *blocks: str,
    images: Sequence[types.ImageContent] = (),
    is_error: bool = False,
) -> types.CallToolResult:
    """A tool result: ``data`` as compact JSON, then each text block verbatim, then images."""
    content: list[types.ContentBlock] = [_json_text(compact(data))]
    content.extend(types.TextContent(type="text", text=block) for block in blocks)
    content.extend(images)
    return types.CallToolResult(content=content, is_error=is_error)


def issues(found: Sequence[IssueInfo]) -> dict[str, Any]:
    """Validation issues, errors first, as short records; at most :data:`MAX_ISSUES_SHOWN`."""
    ordered = sorted(found, key=lambda i: i.severity != "error")
    shown = [
        {
            "severity": i.severity,
            "document": i.document,
            "path": i.path,
            "line": i.line,
            "code": i.code,
            "message": i.message,
        }
        for i in ordered[:MAX_ISSUES_SHOWN]
    ]
    out: dict[str, Any] = {"issues": shown}
    if len(found) > MAX_ISSUES_SHOWN:
        out["issues_total"] = len(found)
    return out


def failure(code: str, message: str, **extra: object) -> types.CallToolResult:
    """An error result in the shared form."""
    return result({"error": {"code": code, "message": message, **extra}}, is_error=True)


def service_error(exc: OrssError) -> types.CallToolResult:
    """The shared form of an ORSS error."""
    info = error_info(exc)
    data = info.model_dump(mode="json")
    if info.issues:
        data.pop("issues")
        data.update(issues(info.issues))
        data.pop("message")  # it repeats the issues
    current = info.details.get("current_number")
    if info.code == "revision_conflict" and current is not None:
        # The service names the revision by its long id; these tools speak in numbers.
        data["message"] = (
            "Nothing was saved: the document has changed, or no base_revision was given. The "
            f"current revision is number {current}. Re-read it, redo your change and pass "
            f"base_revision={current}."
        )
    return result({"error": data}, is_error=True)


def invalid_arguments(
    tool: str, exc: ValidationError, accepted: Sequence[str]
) -> types.CallToolResult:
    """The caller's arguments did not match the tool's input schema."""
    errors = [
        {"path": ".".join(str(part) for part in e["loc"]), "message": e["msg"]}
        for e in exc.errors(include_url=False, include_input=False)[:MAX_ISSUES_SHOWN]
    ]
    return failure(
        "invalid_arguments",
        f"the arguments of {tool} are not valid; nothing was done",
        field_errors=errors,
        valid=list(accepted),
    )


def internal_error() -> types.CallToolResult:
    """A fault in ORSS. Never presented as the caller's mistake, and no detail is leaked."""
    return failure(
        "internal_error",
        "ORSS hit an internal fault while handling this call. This is a bug in the server, not "
        "a mistake in your request. The details are in the server's log. Retrying the same call "
        "will probably fail again; try another way or tell the user.",
    )


def png_image(png: bytes) -> types.ImageContent:
    """A PNG as MCP image content, for quick-looks.

    Raises:
        ValueError: ``png`` is not a PNG or is larger than :data:`MAX_IMAGE_BYTES`
            (a bug in the caller: the server makes its own quick-looks).
    """
    if not png.startswith(_PNG_MAGIC):
        raise ValueError("png_image needs PNG bytes")
    if len(png) > MAX_IMAGE_BYTES:
        raise ValueError(f"image is {len(png)} bytes; the limit is {MAX_IMAGE_BYTES}")
    return types.ImageContent(
        type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"
    )
