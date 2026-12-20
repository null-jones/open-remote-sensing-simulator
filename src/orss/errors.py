"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from orss.specs.issues import Issue

__all__ = ["OrssError", "SchemaExportError", "SpecError", "SpecLoadError", "SpecValidationError"]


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
