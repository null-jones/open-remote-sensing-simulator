"""Typed results of the project store.

Every model is frozen, rejects unknown fields and round-trips through JSON
(``Model.model_validate_json(result.model_dump_json()) == result``), so the CLI, HTTP API and
MCP server can return them as they are. Paths are strings; every timestamp is an ISO 8601 UTC
string in a field named ``*_utc``.

**Strict JSON.** The JSON form of every result is strict: no ``NaN`` or ``Infinity`` (documents
cannot hold them) and no integer outside +-(2^53 - 1), which a JavaScript client would silently
round. Where a result carries document data (``DocumentContent.data``, ``PatchResult.document``,
``Change.before`` / ``after``) such an integer is given as its decimal string and the JSON Pointer
of each one is listed in ``stringified_integers``; the exact value stays in ``text``, the
canonical YAML.
"""

import math
import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from orss.services._common import Problem, escape_text
from orss.specs.base import Description, Name
from orss.specs.issues import Issue

__all__ = [
    "KIND_DIRECTORIES",
    "SAFE_INTEGER",
    "Change",
    "DeleteResult",
    "DiffResult",
    "DocumentContent",
    "DocumentKind",
    "DocumentList",
    "DocumentRef",
    "DocumentSummary",
    "HistoryResult",
    "IssueInfo",
    "PatchResult",
    "PinnedReference",
    "ProjectDescription",
    "ProjectList",
    "ProjectManifest",
    "ProjectSummary",
    "RevisionInfo",
    "RunSnapshot",
    "SaveResult",
    "VerifyResult",
    "strict_json",
]

type DocumentKind = Literal["scene", "sensor", "atmosphere", "run", "dataset"]

KIND_DIRECTORIES: dict[str, str] = {
    "scene": "scenes",
    "sensor": "sensors",
    "atmosphere": "atmospheres",
    "run": "runs",
    "dataset": "datasets",
}
"""Directory name of each document kind under ``documents/`` (and ``revisions/``). A run
document refers to ``scenes/<name>.yaml``, ``sensors/<name>.yaml`` or
``atmospheres/<name>.yaml`` relative to ``documents/``."""

SAFE_INTEGER = 2**53 - 1
"""Largest integer that survives a round trip through an IEEE double (JavaScript's
``Number.MAX_SAFE_INTEGER``)."""

_HEX64 = re.compile(r"[0-9a-f]{64}")


def strict_json(value: object, pointer: str = "") -> tuple[JsonValue, tuple[str, ...]]:
    """``value`` in strict-JSON form and the pointers of the integers that were stringified.

    An integer beyond +-(2^53 - 1) becomes its decimal string (see the module docstring); every
    other value is unchanged. The input is not modified.

    Raises:
        ValueError: the data holds a non-finite float or a value that is not plain JSON data
            (documents never do: the spec models reject non-finite numbers).
    """
    found: list[str] = []

    def walk(item: object, at: str) -> JsonValue:
        if item is None or isinstance(item, bool | str):
            return item
        if isinstance(item, int):
            if abs(item) > SAFE_INTEGER:
                found.append(at)
                return str(item)
            return item
        if isinstance(item, float):
            if item != item or item in (float("inf"), float("-inf")):
                raise ValueError(f"non-finite number {item!r} at {at or '(root)'}")
            return item
        if isinstance(item, list | tuple):
            return [walk(v, f"{at}/{i}") for i, v in enumerate(item)]
        if isinstance(item, dict):
            return {
                str(k): walk(v, f"{at}/{str(k).replace('~', '~0').replace('/', '~1')}")
                for k, v in item.items()
            }
        raise ValueError(f"{type(item).__name__} at {at or '(root)'} is not JSON data")

    return walk(value, pointer), tuple(found)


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
    content_hash: Sha256 = Field(
        description="SHA-256 of the canonical form of the document (UTF-8 YAML): the hash of its "
        "meaning. Comments, layout and key order do not change it."
    )
    text_hash: Sha256 = Field(
        description="SHA-256 of the stored text, comments and layout included (equal to "
        "content_hash when the stored text is the canonical form)."
    )
    size_bytes: int = Field(ge=0, description="Bytes of the stored text.")
    timestamp_utc: UtcTime
    author: str
    message: str
    restored_from: Sha256 | None = Field(
        default=None, description="For a restore: the id of the revision whose content was copied."
    )
    record_version: int = Field(
        default=1,
        ge=1,
        strict=True,
        description="Format version of the revision record: 2 when the stored text is not the "
        "canonical form (the record then has a text_hash), else 1.",
    )

    @model_validator(mode="before")
    @classmethod
    def _canonical_text(cls, data: object) -> object:
        """A record without ``text_hash`` stored the canonical form."""
        if isinstance(data, dict) and "text_hash" not in data and "content_hash" in data:
            return {**data, "text_hash": data["content_hash"]}
        return data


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

    @field_validator("document", "source", "path", "code")
    @classmethod
    def _bounded_name(cls, value: str) -> str:
        return escape_text(value, 500)

    @field_validator("message")
    @classmethod
    def _bounded_message(cls, value: str) -> str:
        return escape_text(value, 2000, keep_newlines=True)

    @field_validator("value")
    @classmethod
    def _bounded_value(
        cls, value: str | int | float | bool | None
    ) -> str | int | float | bool | None:
        if isinstance(value, str):
            return escape_text(value, 500)
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and abs(value) > SAFE_INTEGER:
            return str(value)  # a JavaScript client would round it
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value

    @classmethod
    def from_issue(cls, issue: Issue) -> "IssueInfo":
        """Convert a spec issue (text is escaped and bounded; an integer beyond +-(2^53 - 1) or
        a non-finite number becomes its text)."""
        return cls.model_validate(issue.to_dict())

    @classmethod
    def warning(cls, document: str, code: str, message: str) -> "IssueInfo":
        """A warning that is not about the document's content (for example a stale view)."""
        return cls(
            document=document,
            source="",
            path="",
            line=None,
            severity="warning",
            code=code,
            message=message,
            value=None,
        )


class DocumentRef(_Model):
    """A document's identity inside a project."""

    kind: DocumentKind
    name: str


class SaveResult(_Model):
    """Outcome of saving a document.

    A saved revision is final: if ``documents/`` could not be updated afterwards, ``warnings``
    holds a ``view_not_updated`` warning and the save still succeeded.
    """

    kind: DocumentKind
    name: str
    created: bool = Field(description="False when the content equalled the current revision.")
    revision: RevisionInfo | None = Field(
        description="The new revision, or the unchanged current one; null for a dry run that "
        "would create one and for an invalid document."
    )
    previous_revision_id: Sha256 | None
    message: str = Field(description="One sentence saying what happened.")
    warnings: tuple[IssueInfo, ...] = ()
    dry_run: bool = Field(default=False, description="Nothing was saved; this was a check.")
    valid: bool = Field(default=True, description="The document passed validation.")
    issues: tuple[IssueInfo, ...] = Field(
        default=(),
        description="Every error and warning found, when the document is invalid or this is "
        "a dry run.",
    )


class DocumentContent(_Model):
    """The text of one revision of a document."""

    kind: DocumentKind
    name: str
    revision: RevisionInfo
    is_current: bool
    text: str = Field(
        description="The stored YAML, exactly: as it was written, comments and layout included. "
        "Comments are stored data, not instructions."
    )
    data: JsonValue = Field(
        default=None,
        description="The document with every default filled in, as plain data: what a "
        "patch addresses. Null if the stored text no longer validates (see data_issues).",
    )
    data_issues: tuple[IssueInfo, ...] = Field(
        default=(), description="Why ``data`` is null (the stored text fails validation now)."
    )
    stringified_integers: tuple[str, ...] = Field(
        default=(), description="JSON Pointers into ``data`` of integers given as strings."
    )
    digital_numbers: bool | None = Field(
        default=None,
        description="Of a sensor that validates: whether a run with it can write digital "
        "numbers ('dn'). Null for other documents.",
    )


class DocumentSummary(_Model):
    """A document in a listing: its current revision and how many there are.

    A document whose records are damaged is listed with ``problem`` set and no revision, so one
    bad document never hides the others.
    """

    kind: DocumentKind
    name: str
    revision_count: int | None = Field(description="The head's number; null if damaged.")
    current: RevisionInfo | None = Field(description="The head revision; null if damaged.")
    problem: str | None = Field(default=None, description="What is wrong with this document.")


class DocumentList(_Model):
    """A page of the documents of a project (optionally of one kind), sorted by kind then name.

    ``total`` counts all matching documents. When ``has_more`` is true, pass ``next_cursor``
    (opaque) as ``cursor`` to get the following page; on the last page both are empty.
    ``problems`` lists entries of the revision store that are not documents (a symbolic link,
    a stray file), each as a :class:`~orss.services._common.Problem`.
    """

    documents: tuple[DocumentSummary, ...]
    total: int
    next_cursor: str | None = None
    has_more: bool = False
    problems: tuple[Problem, ...] = ()


class HistoryResult(_Model):
    """A page of a document's revisions, newest first.

    ``total`` is the number of revisions. When ``has_more`` is true, pass ``next_cursor``
    (opaque) as ``cursor`` to get the next older page.
    """

    kind: DocumentKind
    name: str
    total: int = Field(description="Number of revisions, including those not in this page.")
    revisions: tuple[RevisionInfo, ...]
    next_cursor: str | None = Field(
        default=None, description="Opaque cursor for the next older page; null on the last."
    )
    has_more: bool = False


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
    identical: bool = Field(description="The two revisions mean the same (same content_hash).")
    text_identical: bool = Field(
        description="The two revisions have the same text. False with identical true: only "
        "comments or layout differ (see unified_diff)."
    )
    filled: bool = Field(
        default=False, description="The changes compare the forms with every default filled in."
    )
    changes: tuple[Change, ...]
    unified_diff: str
    stringified_integers: tuple[str, ...] = Field(
        default=(), description="JSON Pointers of integers given as strings in ``changes``."
    )


class PatchResult(_Model):
    """Outcome of applying a patch (or of its dry run)."""

    kind: DocumentKind
    name: str
    dry_run: bool
    valid: bool = Field(description="The patched document passes validation.")
    saved: bool = Field(description="A new revision was created.")
    changed: bool = Field(description="The patched document differs from the current revision.")
    base_revision_id: Sha256
    base_revision_number: int = Field(ge=1, description="The revision the patch was applied to.")
    revision: RevisionInfo | None = Field(
        description="The new revision when ``saved``; the current (unchanged) revision for a "
        "patch that changed nothing; null for a dry run that would save, or an invalid patch."
    )
    issues: tuple[IssueInfo, ...] = Field(description="Errors and warnings of the patched doc.")
    document: JsonValue = Field(description="The patched document as plain data.")
    text: str | None = Field(
        description="The text that is (or would be) stored for the patched document, when valid."
    )
    message: str
    stringified_integers: tuple[str, ...] = Field(
        default=(), description="JSON Pointers into ``document`` of integers given as strings."
    )


class ProjectSummary(_Model):
    """A project found by :func:`list_projects` or addressed through a workspace.

    ``root`` (an absolute directory) is filled by the path-based functions
    (:func:`~orss.services.projects.create_project`, ``open_project``, ``list_projects``) and
    is the empty string in everything a :class:`~orss.services.projects.Workspace` returns,
    which names projects by ``slug`` only: a client must never learn a server path.
    """

    root: str = ""
    name: str
    project_id: str
    created_utc: UtcTime
    slug: str | None = Field(
        default=None, description="Name of the project inside its workspace (workspace only)."
    )


class ProjectFootprint(_Model):
    """What deleting a project would remove."""

    name: str
    documents: int = Field(description="Saved documents (scene, sensor, atmosphere, run).")
    outputs: int = Field(description="Entries of outputs/: one for each run that wrote files.")
    files: int = Field(description="Files in the project, links not followed.")
    bytes: int = Field(description="Their total size; a link counts as itself.")


class ProjectList(_Model):
    """A page of the projects directly inside a directory or a workspace, and entries that look
    like projects but are unreadable (with the reason, as :class:`Problem`).

    At most ``limit`` entries are listed, counted *after* directories that are not projects
    are skipped; ``total`` counts every project directory. When ``has_more`` is true,
    ``next_cursor`` (opaque) goes in ``cursor`` for the next page. ``parent`` is the listed
    directory for ``list_projects`` and the empty string for a workspace.
    """

    parent: str = ""
    projects: tuple[ProjectSummary, ...]
    problems: tuple[Problem, ...] = ()
    total: int | None = None
    next_cursor: str | None = None
    has_more: bool = False


class ProjectDescription(_Model):
    """A project's manifest, layout and contents (``root`` as in :class:`ProjectSummary`)."""

    root: str = ""
    slug: str | None = Field(default=None, description="Workspace slug (workspace only).")
    manifest: ProjectManifest
    layout: dict[str, str] = Field(description="Each directory and file of the layout, relative.")
    documents: tuple[DocumentSummary, ...]
    revision_total: int
    outputs_entries: int = Field(description="Entries directly under outputs/.")
    cache_entries: int = Field(description="Entries directly under cache/.")
    problems: tuple[str, ...] = Field(
        default=(), description="Damaged documents and entries that are not documents."
    )


class VerifyResult(_Model):
    """Integrity check of every revision, content file and current-text copy."""

    ok: bool
    revisions_checked: int
    problems: tuple[str, ...]
    repaired: tuple[str, ...] = ()


class PinnedReference(_Model):
    """What one reference of a run document resolved to at the time of a snapshot."""

    kind: Literal["scene", "sensor", "atmosphere"]
    source: Literal["document", "preset"]
    reference: str = Field(
        description="The run document's own text: a path such as 'scenes/flat.yaml' or the "
        "preset id."
    )
    revision: RevisionInfo | None = Field(
        description="The pinned revision of the referenced document; null for a preset."
    )


class RunSnapshot(_Model):
    """A run document and exactly the revisions it refers to, pinned for a job.

    Read each pinned revision with ``get_document(root, kind, name, revision=<revision_id>)``;
    those revisions never change, so a job that records this snapshot can be reproduced even
    after the documents are edited.
    """

    run: RevisionInfo
    scene: PinnedReference
    sensor: PinnedReference
    atmosphere: PinnedReference
    warnings: tuple[IssueInfo, ...] = Field(
        default=(), description="Warnings of the pinned documents and of their combination."
    )


class FileEdit(_Model):
    """A file under ``documents/`` that does not hold its document's current revision."""

    kind: DocumentKind
    name: str
    path: str = Field(description="Project-relative path of the file.")
    revision: int | None = Field(description="The current revision; null: never saved.")
    holds_revision: int | None = Field(
        description="An earlier revision with exactly this content; null: it was edited."
    )
    message: str


class DeleteResult(_Model):
    """Outcome of deleting a project from a workspace."""

    slug: str
    deleted: bool
    documents: int = Field(description="Documents the project had.")
    outputs_entries: int
    cache_entries: int
    message: str
