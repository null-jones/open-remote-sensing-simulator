"""The on-disk store: project layout, manifest, content files and revision records.

Layout (see ``docs/projects.md``)::

    <root>/project.yaml                          manifest
    <root>/documents/<kind>s/<name>.yaml         current text (a view; the revisions are the truth)
    <root>/revisions/objects/<sha256>.yaml       immutable content, named by its SHA-256
    <root>/revisions/<kind>s/<name>/<NNNNNN>.json  one append-only record per revision
    <root>/outputs/   <root>/cache/              written by jobs

Concurrency. A revision record is created with an exclusive hard link
(:func:`orss.io._fs.atomic_file` without ``overwrite``): of two writers racing for revision
``N+1`` exactly one succeeds and the other gets a conflict. That is the compare-and-swap on the
parent revision: the record number is the parent's number plus one, so a stale base always
finds its slot taken. Nothing is ever overwritten except the ``documents/`` view, which every
writer re-derives from the newest record until it is stable.
"""

import contextlib
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from orss.errors import (
    CorruptRevisionError,
    DocumentNotFoundError,
    InvalidProductError,
    InvalidProjectError,
    ProductNotFoundError,
    ProjectNotFoundError,
    RevisionConflictError,
    RevisionNotFoundError,
    TargetExistsError,
)
from orss.io._fs import atomic_file, check_path_arg, read_untrusted
from orss.services.projects._paths import check_document_name, check_real_directory
from orss.services.projects.models import KIND_DIRECTORIES, ProjectManifest, RevisionInfo
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, parse_yaml

__all__ = [
    "MANIFEST_NAME",
    "SUBDIRECTORIES",
    "Clock",
    "Layout",
    "check_kind",
    "commit_revision",
    "find_revision",
    "head_revision",
    "list_document_names",
    "materialise",
    "open_layout",
    "read_history",
    "read_text",
    "utc_now",
]

type Clock = Callable[[], datetime]

MANIFEST_NAME = "project.yaml"
SUBDIRECTORIES = ("documents", "revisions", "outputs", "cache")
MAX_MANIFEST_BYTES = 64 * 1024
_RECORD_FILE = re.compile(r"([0-9]{6})\.json")
_MAX_RECORD_BYTES = 1 << 20
_VIEW_ATTEMPTS = 50
_HEX = re.compile(r"[0-9a-f]{8,64}")


def utc_now() -> datetime:
    """The current time in UTC (the default clock)."""
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def check_kind(kind: object) -> str:
    """Return ``kind`` if it is a document kind, else raise :class:`InvalidProjectError`."""
    if not isinstance(kind, str) or kind not in KIND_DIRECTORIES:
        raise InvalidProjectError(
            f"document kind must be one of {', '.join(repr(k) for k in KIND_DIRECTORIES)}; "
            f"got {kind!r}"
        )
    return kind


@dataclass(frozen=True, slots=True)
class Layout:
    """An opened project: its resolved root and manifest."""

    root: Path
    manifest: ProjectManifest

    @property
    def objects(self) -> Path:
        return self.root / "revisions" / "objects"

    def documents_dir(self, kind: str) -> Path:
        return self.root / "documents" / KIND_DIRECTORIES[kind]

    def revisions_dir(self, kind: str, name: str) -> Path:
        return self.root / "revisions" / KIND_DIRECTORIES[kind] / name


def _validation_text(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        where = "/".join(str(p) for p in err["loc"]) or "(whole file)"
        lines.append(f"  - {where}: {err['msg']}")
    return "\n".join(lines[:20])


def read_manifest(root: Path) -> ProjectManifest:
    """Read and validate ``project.yaml`` in ``root``."""
    path = root / MANIFEST_NAME
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise ProjectNotFoundError(
            f"{str(root)!r} is not an ORSS project: there is no {MANIFEST_NAME}; create one with "
            "create_project"
        ) from None
    if not stat.S_ISREG(info.st_mode):
        raise InvalidProjectError(f"{str(path)!r} must be a regular file, not a link or directory")
    try:
        data = read_untrusted(path, "project manifest", MAX_MANIFEST_BYTES)
        parsed = parse_yaml(data, document="project")
        return ProjectManifest.model_validate(parsed.data)
    except ValidationError as exc:
        raise InvalidProjectError(
            f"{str(path)!r} is not a valid project manifest (schema_version 0 expected):\n"
            f"{_validation_text(exc)}"
        ) from None
    except ProductNotFoundError:  # pragma: no cover - raced with deletion
        raise ProjectNotFoundError(f"{str(root)!r} has no {MANIFEST_NAME}") from None
    except Exception as exc:
        if isinstance(exc, InvalidProjectError):  # pragma: no cover
            raise
        issues = getattr(exc, "issues", None)
        detail = "; ".join(str(i) for i in issues[:3]) if issues else str(exc)
        raise InvalidProjectError(f"cannot read {str(path)!r}: {detail}") from None


def open_layout(root: object) -> Layout:
    """Open the project at ``root``: resolve it, read the manifest, check the layout.

    Raises:
        InvalidProjectError: ``root`` is not a usable path, the manifest is invalid, or a part
            of the layout is missing.
        ProjectNotFoundError: there is no project there.
        UnsafePathError: a part of the layout is a symbolic link.
    """
    try:
        text = check_path_arg(root, "project root")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    path = Path(text).resolve()
    if not path.is_dir():
        raise ProjectNotFoundError(f"{str(path)!r} is not a directory, so it holds no project")
    manifest = read_manifest(path)
    for sub in SUBDIRECTORIES:
        try:
            check_real_directory(path / sub, f"project directory {sub!r}")
        except FileNotFoundError:
            raise InvalidProjectError(
                f"the project at {str(path)!r} is damaged: directory {sub!r} is missing; "
                f"expected {', '.join(SUBDIRECTORIES)} next to {MANIFEST_NAME}"
            ) from None
    return Layout(path, manifest)


def ensure_directory(path: Path, root: Path) -> None:
    """Create ``path`` (inside ``root``) and any parents, refusing symbolic links on the way."""
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current = current / part
        try:
            check_real_directory(current, "project directory")
        except FileNotFoundError:
            with contextlib.suppress(FileExistsError):
                current.mkdir()
            check_real_directory(current, "project directory")


# ---------------------------------------------------------------------- records


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_id(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _digest(canonical.encode("ascii"))


def _numbers(directory: Path) -> list[int]:
    try:
        check_real_directory(directory, "revision directory")
        with os.scandir(directory) as entries:
            found = [m for e in entries if (m := _RECORD_FILE.fullmatch(e.name))]
    except FileNotFoundError:
        return []
    return sorted(int(m.group(1)) for m in found)


def read_record(layout: Layout, kind: str, name: str, number: int) -> RevisionInfo:
    """Read and verify revision ``number``'s record (its own hash, its place, its fields)."""
    path = layout.revisions_dir(kind, name) / f"{number:06d}.json"
    shown = f"revisions/{KIND_DIRECTORIES[kind]}/{name}/{number:06d}.json"
    try:
        raw = read_untrusted(path, "revision record", _MAX_RECORD_BYTES)
    except ProductNotFoundError:
        raise RevisionNotFoundError(f"{kind} {name!r} has no revision number {number}") from None
    try:
        data = json.loads(raw)
        claimed = data.pop("revision_id")
        actual = _record_id(data)
        if claimed != actual:
            raise ValueError(f"its content hashes to {actual}, but it says {claimed}")
        info = RevisionInfo.model_validate({**data, "revision_id": claimed})
        if (info.kind, info.name, info.number) != (kind, name, number):
            raise ValueError(
                f"it describes {info.kind} {info.name!r} revision {info.number}, "
                f"not {kind} {name!r} revision {number}"
            )
    except ValidationError as exc:
        raise CorruptRevisionError(
            f"revision record {shown} is damaged: {_validation_text(exc)}"
        ) from None
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise CorruptRevisionError(f"revision record {shown} is damaged: {exc}") from None
    return info


def head_revision(layout: Layout, kind: str, name: str) -> RevisionInfo | None:
    """The newest revision of a document, or ``None`` if it has none."""
    numbers = _numbers(layout.revisions_dir(kind, name))
    if not numbers:
        return None
    if numbers != list(range(1, numbers[-1] + 1)):
        missing = sorted(set(range(1, numbers[-1] + 1)) - set(numbers))
        raise CorruptRevisionError(
            f"revisions of {kind} {name!r} are not a continuous sequence: record(s) "
            f"{', '.join(f'{n:06d}.json' for n in missing[:5])} missing in "
            f"revisions/{KIND_DIRECTORIES[kind]}/{name}/"
        )
    return read_record(layout, kind, name, numbers[-1])


def read_history(layout: Layout, kind: str, name: str) -> list[RevisionInfo]:
    """Every revision, oldest first, with the parent links checked."""
    numbers = _numbers(layout.revisions_dir(kind, name))
    if not numbers:
        raise _missing_document(layout, kind, name)
    head_revision(layout, kind, name)  # continuity
    records: list[RevisionInfo] = []
    for number in numbers:
        record = read_record(layout, kind, name, number)
        expected = records[-1].revision_id if records else None
        if record.parent_id != expected:
            raise CorruptRevisionError(
                f"revision {number} of {kind} {name!r} names parent {record.parent_id}, "
                f"but revision {number - 1} is {expected}; the history was altered"
            )
        records.append(record)
    return records


def list_document_names(layout: Layout, kind: str) -> list[str]:
    """Names of the documents of ``kind`` that have at least one revision, sorted."""
    base = layout.root / "revisions" / KIND_DIRECTORIES[kind]
    try:
        with os.scandir(base) as entries:
            names = [e.name for e in entries if e.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return []
    return sorted(n for n in names if _numbers(base / n))


def _missing_document(layout: Layout, kind: str, name: str) -> DocumentNotFoundError:
    have = list_document_names(layout, kind)
    listing = ", ".join(repr(n) for n in have[:30]) or "none"
    return DocumentNotFoundError(
        f"the project has no {kind} document {name!r}; existing {kind} documents: {listing}"
    )


def require_head(layout: Layout, kind: str, name: str) -> RevisionInfo:
    """The newest revision, or :class:`DocumentNotFoundError` listing the existing documents."""
    check_document_name(name)
    head = head_revision(layout, kind, name)
    if head is None:
        raise _missing_document(layout, kind, name)
    return head


def find_revision(layout: Layout, kind: str, name: str, ref: str | int) -> RevisionInfo:
    """Resolve a revision reference: a number, a revision id or a prefix of one (8+ hex)."""
    head = require_head(layout, kind, name)
    if isinstance(ref, bool) or not isinstance(ref, str | int):
        raise RevisionNotFoundError(
            f"a revision is given as a number (1-{head.number}) or an id (or 8+ character "
            f"prefix of one); got {type(ref).__name__}"
        )
    if isinstance(ref, str) and ref.isdigit() and len(ref) < 8:
        ref = int(ref)
    if isinstance(ref, int):
        if not 1 <= ref <= head.number:
            raise RevisionNotFoundError(
                f"{kind} {name!r} has no revision {ref}; revisions are numbered 1-{head.number}"
            )
        return head if ref == head.number else read_record(layout, kind, name, ref)
    if not _HEX.fullmatch(ref):
        raise RevisionNotFoundError(
            f"{ref!r} is not a revision number or id; give a number 1-{head.number} or at "
            "least 8 hexadecimal characters of a revision id"
        )
    matches = [r for r in read_history(layout, kind, name) if r.revision_id.startswith(ref)]
    if not matches:
        raise RevisionNotFoundError(
            f"{kind} {name!r} has no revision with id starting {ref!r}; the current revision is "
            f"{head.revision_id[:12]} (number {head.number})"
        )
    if len(matches) > 1:
        raise RevisionNotFoundError(f"id prefix {ref!r} matches several revisions; give more")
    return matches[0]


# ---------------------------------------------------------------------- content


def read_text(layout: Layout, info: RevisionInfo) -> str:
    """The content of a revision, verified against its recorded hash."""
    path = layout.objects / f"{info.content_hash}.yaml"
    check_real_directory(layout.objects, "revision content directory")
    where = f"revision {info.number} of {info.kind} {info.name!r}"
    try:
        data = read_untrusted(path, "revision content file", MAX_DOCUMENT_BYTES + 1024)
    except ProductNotFoundError:
        raise CorruptRevisionError(
            f"{where} refers to content file revisions/objects/{info.content_hash}.yaml, "
            "which is missing"
        ) from None
    actual = _digest(data)
    if actual != info.content_hash:
        raise CorruptRevisionError(
            f"content file revisions/objects/{info.content_hash}.yaml of {where} is corrupted: "
            f"its SHA-256 is {actual}; restore the project from a backup or restore an earlier "
            "revision that is intact"
        )
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:  # pragma: no cover - the hash matched, so we wrote it
        raise CorruptRevisionError(f"content of {where} is not UTF-8") from None


def _store_blob(layout: Layout, data: bytes, digest: str) -> None:
    ensure_directory(layout.objects, layout.root)
    name = f"{digest}.yaml"
    try:
        with atomic_file(layout.objects, name, overwrite=False) as handle:
            handle.write(data)
    except TargetExistsError:
        try:
            existing = read_untrusted(layout.objects / name, "content file", len(data) + 1)
        except Exception:
            existing = b""
        if _digest(existing) != digest:  # damaged copy of the same content: heal it atomically
            with atomic_file(layout.objects, name, overwrite=True) as handle:
                handle.write(data)


def materialise(layout: Layout, kind: str, name: str) -> None:
    """Write the newest revision's text to ``documents/`` until it is stable.

    The view can be momentarily stale when two writers race; each rewrites it from the newest
    record after its own write, so the last writer to finish leaves the newest text.
    """
    directory = layout.documents_dir(kind)
    for _ in range(_VIEW_ATTEMPTS):
        head = head_revision(layout, kind, name)
        if head is None:  # pragma: no cover
            return
        text = read_text(layout, head)
        ensure_directory(directory, layout.root)
        with atomic_file(directory, f"{name}.yaml", overwrite=True) as handle:
            handle.write(text.encode("utf-8"))
        again = head_revision(layout, kind, name)
        if again is not None and again.number == head.number:
            return


@dataclass(frozen=True, slots=True)
class Committed:
    """Outcome of :func:`commit_revision`."""

    created: bool
    revision: RevisionInfo
    previous: RevisionInfo | None


def conflict(kind: str, name: str, head: RevisionInfo, base: object) -> RevisionConflictError:
    """The conflict error naming the current revision."""
    given = "no base_revision" if base is None else f"base_revision {base!r}"
    return RevisionConflictError(
        f"{kind} {name!r} has changed: this save was based on {given}, but the current revision "
        f"is {head.revision_id} (number {head.number}, by {head.author!r} at "
        f"{_stamp(head.timestamp_utc)}). Nothing was saved. Re-read the document, apply your "
        f"change to it and save again with base_revision={head.revision_id!r}",
        current_revision_id=head.revision_id,
        current_number=head.number,
    )


def commit_revision(
    layout: Layout,
    kind: str,
    name: str,
    text: str,
    *,
    base: str | int | None,
    author: str,
    message: str,
    restored_from: str | None,
    clock: Clock,
) -> Committed:
    """Append a revision holding ``text`` (already validated and canonical).

    ``base`` is the revision the caller based the change on (``None`` for a new document).
    Returns the unchanged head with ``created=False`` when ``text`` equals it.

    Raises:
        RevisionConflictError: the base is not the current revision, or the slot was taken by
            a concurrent save. Nothing was changed.
    """
    data = text.encode("utf-8")
    digest = _digest(data)
    head = head_revision(layout, kind, name)
    if head is not None and head.content_hash == digest:
        return Committed(False, head, head)
    if head is None:
        if base is not None:
            raise DocumentNotFoundError(
                f"cannot base a save on revision {base!r}: the project has no {kind} document "
                f"{name!r} yet; omit base_revision to create it"
            )
    else:
        if base is None or find_revision(layout, kind, name, base).revision_id != head.revision_id:
            raise conflict(kind, name, head, base)
    ensure_directory(layout.documents_dir(kind), layout.root)  # refuse a symlinked view first
    _store_blob(layout, data, digest)
    number = 1 if head is None else head.number + 1
    body: dict[str, Any] = {
        "author": author,
        "content_hash": digest,
        "kind": kind,
        "message": message,
        "name": name,
        "number": number,
        "parent_id": None if head is None else head.revision_id,
        "restored_from": restored_from,
        "size_bytes": len(data),
        "timestamp_utc": _stamp(clock()),
    }
    revision_id = _record_id(body)
    record = json.dumps({**body, "revision_id": revision_id}, sort_keys=True, indent=1) + "\n"
    directory = layout.revisions_dir(kind, name)
    ensure_directory(directory, layout.root)
    try:
        with atomic_file(directory, f"{number:06d}.json", overwrite=False) as handle:
            handle.write(record.encode("ascii"))
    except TargetExistsError:
        newest = head_revision(layout, kind, name)
        assert newest is not None  # the slot exists, so there is a head  # noqa: S101
        raise conflict(kind, name, newest, base) from None
    info = RevisionInfo.model_validate({**body, "revision_id": revision_id})
    materialise(layout, kind, name)
    return Committed(True, info, head)
