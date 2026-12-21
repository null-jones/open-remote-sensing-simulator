"""Typed results of the project store.

Every model is frozen, rejects unknown fields and round-trips through JSON
(``Model.model_validate_json(result.model_dump_json()) == result``), so the CLI, HTTP API and
MCP server can return them as they are. Paths are strings; times are UTC.
"""

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from orss.specs.base import Description, Name
from orss.specs.issues import Issue

__all__ = [
    "KIND_DIRECTORIES",
    "Change",
    "DiffResult",
    "DocumentContent",
    "DocumentKind",
    "DocumentList",
    "DocumentRef",
    "DocumentSummary",
    "HistoryResult",
    "IssueInfo",
    "PatchResult",
    "ProjectDescription",
    "ProjectList",
    "ProjectManifest",
    "ProjectSummary",
    "RevisionInfo",
    "SaveResult",
    "VerifyResult",
]

type DocumentKind = Literal["scene", "sensor", "atmosphere", "run"]

KIND_DIRECTORIES: dict[str, str] = {
    "scene": "scenes",
    "sensor": "sensors",
    "atmosphere": "atmospheres",
    "run": "runs",
}
"""Directory name of each document kind under ``documents/`` (and ``revisions/``). A run
document refers to ``scenes/<name>.yaml``, ``sensors/<name>.yaml`` or
``atmospheres/<name>.yaml`` relative to ``documents/``."""

_HEX64 = re.compile(r"[0-9a-f]{64}")


def _hex64(value: str) -> str:
    if not _HEX64.fullmatch(value):
        raise ValueError("must be 64 lowercase hexadecimal characters (a SHA-256 digest)")
    return value


def _utc(value: datetime) -> datetime:
    if value.utcoffset() != UTC.utcoffset(None):
        raise ValueError("must be a UTC timestamp (offset +00:00 or 'Z')")
    return value


Sha256 = Annotated[str, AfterValidator(_hex64)]
UtcTime = Annotated[AwareDatetime, AfterValidator(_utc)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProjectManifest(_Model):
    """``project.yaml``: identifies a directory as an ORSS project."""

    kind: Literal["project"] = Field(description="Always 'project'.")
    schema_version: Literal[0] = Field(description="Version of the project layout; 0.")
    project_id: str = Field(
        pattern=r"^[0-9a-f]{32}$", description="Random identifier, 32 lowercase hex characters."
    )
    name: Name = Field(description="Human-readable project name (one line).")
    description: Description | Literal[""] = Field(default="", description="Free text.")
    created_utc: UtcTime = Field(description="When the project was created (UTC).")


class RevisionInfo(_Model):
    """One immutable revision of a document (its record; the text is fetched separately)."""

    revision_id: Sha256 = Field(
        description="SHA-256 of this record (including its parent id and content hash)."
    )
    kind: DocumentKind
    name: str
    number: int = Field(ge=1, description="1 for the first revision, then 2, 3, ...")
    parent_id: Sha256 | None = Field(description="The revision this one follows; null for 1.")
    content_hash: Sha256 = Field(description="SHA-256 of the canonical document bytes (UTF-8).")
    size_bytes: int = Field(ge=0)
    timestamp_utc: UtcTime
    author: str
    message: str
    restored_from: Sha256 | None = Field(
        default=None, description="For a restore: the id of the revision whose content was copied."
    )


class IssueInfo(_Model):
    """A validation issue, in the format of ``orss.specs.issues.Issue.to_dict``."""

    document: str
    source: str
    path: str = Field(description="JSON Pointer to the offending value; '' for the document.")
    line: int | None
    severity: Literal["error", "warning"]
    code: str
    message: str
    value: str | int | float | bool | None

    @classmethod
    def from_issue(cls, issue: Issue) -> "IssueInfo":
        """Convert a spec issue."""
        return cls.model_validate(issue.to_dict())


class DocumentRef(_Model):
    """A document's identity inside a project."""

    kind: DocumentKind
    name: str


class SaveResult(_Model):
    """Outcome of saving a document."""

    kind: DocumentKind
    name: str
    created: bool = Field(description="False when the content equalled the current revision.")
    revision: RevisionInfo = Field(description="The new revision, or the unchanged current one.")
    previous_revision_id: Sha256 | None
    message: str = Field(description="One sentence saying what happened.")
    warnings: tuple[IssueInfo, ...] = ()


class DocumentContent(_Model):
    """The text of one revision of a document."""

    kind: DocumentKind
    name: str
    revision: RevisionInfo
    is_current: bool
    text: str = Field(description="Canonical YAML.")


class DocumentSummary(_Model):
    """A document in a listing: its current revision and how many there are."""

    kind: DocumentKind
    name: str
    revision_count: int
    current: RevisionInfo


class DocumentList(_Model):
    """The documents of a project (optionally of one kind), sorted by kind then name."""

    documents: tuple[DocumentSummary, ...]


class HistoryResult(_Model):
    """A document's revisions, newest first."""

    kind: DocumentKind
    name: str
    total: int = Field(description="Number of revisions, including any cut by ``limit``.")
    revisions: tuple[RevisionInfo, ...]


class Change(_Model):
    """One difference between two revisions, addressed by JSON Pointer."""

    op: Literal["added", "removed", "changed"]
    path: str = Field(description="RFC 6901 JSON Pointer into the document.")
    before: JsonValue = Field(default=None, description="Old value (null when added).")
    after: JsonValue = Field(default=None, description="New value (null when removed).")


class DiffResult(_Model):
    """Difference between two revisions: structured changes and a unified text diff."""

    kind: DocumentKind
    name: str
    from_revision: RevisionInfo
    to_revision: RevisionInfo
    identical: bool
    changes: tuple[Change, ...]
    unified_diff: str


class PatchResult(_Model):
    """Outcome of applying a patch (or of its dry run)."""

    kind: DocumentKind
    name: str
    dry_run: bool
    valid: bool = Field(description="The patched document passes validation.")
    saved: bool = Field(description="A new revision was created.")
    changed: bool = Field(description="The patched document differs from the current revision.")
    base_revision_id: Sha256
    revision: RevisionInfo | None = Field(description="The new revision when ``saved``.")
    issues: tuple[IssueInfo, ...] = Field(description="Errors and warnings of the patched doc.")
    document: JsonValue = Field(description="The patched document as plain data.")
    text: str | None = Field(description="Canonical YAML of the patched document when valid.")
    message: str


class ProjectSummary(_Model):
    """A project found by :func:`list_projects`."""

    root: str
    name: str
    project_id: str
    created_utc: UtcTime


class ProjectList(_Model):
    """Projects directly inside a directory, and directories that look like projects but are
    unreadable (with the reason)."""

    parent: str
    projects: tuple[ProjectSummary, ...]
    problems: tuple[str, ...] = ()


class ProjectDescription(_Model):
    """A project's manifest, layout and contents."""

    root: str
    manifest: ProjectManifest
    layout: dict[str, str] = Field(description="Each directory and file of the layout, relative.")
    documents: tuple[DocumentSummary, ...]
    revision_total: int
    outputs_entries: int = Field(description="Entries directly under outputs/.")
    cache_entries: int = Field(description="Entries directly under cache/.")


class VerifyResult(_Model):
    """Integrity check of every revision, content file and current-text copy."""

    ok: bool
    revisions_checked: int
    problems: tuple[str, ...]
    repaired: tuple[str, ...] = ()
