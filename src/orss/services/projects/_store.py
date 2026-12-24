"""The on-disk store: project layout, manifest, content files and revision records.

Layout (see ``docs/guides/projects.md``)::

    <root>/project.yaml                          manifest
    <root>/documents/<kind>s/<name>.yaml         current text (a view; the revisions are the truth)
    <root>/revisions/objects/<sha256>.yaml       immutable content, named by its SHA-256
    <root>/revisions/<kind>s/<name>/<NNNNNN>.json  one append-only record per revision
    <root>/outputs/   <root>/cache/              written by jobs

Concurrency. A revision record is created with an exclusive hard link
(:func:`orss._fsutil.atomic_file` without ``overwrite``): of two writers racing for revision
``N+1`` exactly one succeeds and the other gets a conflict. That is the compare-and-swap on the
parent revision: the record number is the parent's number plus one, so a stale base always
finds its slot taken. Nothing is ever overwritten except the ``documents/`` view, which every
writer re-derives from the newest record until it is stable. Once the record is linked the save
has succeeded; a failure to update the view is reported as a warning, never raised.
"""

import contextlib
import hashlib
import itertools
import json
import os
import re
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from orss import _os
from orss._fsutil import atomic_file, atomic_write, check_path_arg, read_untrusted
from orss.errors import (
    CorruptRevisionError,
    DocumentEditedError,
    DocumentNotFoundError,
    InvalidProductError,
    InvalidProjectError,
    LimitExceededError,
    OrssError,
    ProductAccessError,
    ProductNotFoundError,
    ProjectIOError,
    ProjectNotFoundError,
    RevisionConflictError,
    RevisionNotFoundError,
    SpecError,
    SpecValidationError,
    TargetExistsError,
    UnsupportedProjectVersionError,
)
from orss.services._common import Problem, escape_text
from orss.services.projects._paths import check_document_name, check_real_directory
from orss.services.projects.models import KIND_DIRECTORIES, ProjectManifest, RevisionInfo
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, parse_yaml
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = [
    "MANIFEST_NAME",
    "RECORD_VERSION",
    "SUBDIRECTORIES",
    "Clock",
    "Committed",
    "Layout",
    "canonical_size_issue",
    "check_kind",
    "commit_revision",
    "find_revision",
    "head_revision",
    "list_document_names",
    "materialise",
    "open_layout",
    "read_history",
    "read_record",
    "read_text",
    "scan_documents",
    "utc_now",
]

type Clock = Callable[[], datetime]

MANIFEST_NAME = "project.yaml"
SUBDIRECTORIES = ("documents", "revisions", "outputs", "cache")
MAX_MANIFEST_BYTES = 64 * 1024
RECORD_VERSION = 2
"""Newest revision record format this ORSS reads. A record is written as version 1 (which every
ORSS reads) unless its stored text differs from the canonical form; then it is version 2 and has
a ``text_hash``."""
MANIFEST_VERSION = 0
"""Newest manifest ``schema_version`` this ORSS reads."""
_RECORD_FILE = re.compile(r"([0-9]{6,})\.json")
_MAX_RECORD_BYTES = 1 << 20
_VIEW_ATTEMPTS = 50
_PRESENCE_ATTEMPTS = 10
_HEX = re.compile(r"[0-9a-f]{8,64}")
_FULL_ID = re.compile(r"[0-9a-f]{64}")
_NUMBER = re.compile(r"[0-9]{1,7}")


def utc_now() -> datetime:
    """The current time in UTC (the default clock)."""
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_clock(clock: Clock) -> str:
    """Call ``clock`` and return its time as a UTC stamp, or raise :class:`InvalidProjectError`
    (the clock raised, or did not return a timezone-aware ``datetime``)."""
    try:
        moment = clock()
    except OrssError:
        raise
    except Exception as exc:
        raise InvalidProjectError(
            f"the clock raised {type(exc).__name__}: {exc}; it must be a function returning a "
            "timezone-aware datetime"
        ) from None
    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        raise InvalidProjectError(
            f"the clock returned {type(moment).__name__} {moment!r}; it must return a "
            "timezone-aware datetime such as datetime.now(timezone.utc)"
        )
    try:
        return _stamp(moment)
    except (OverflowError, ValueError) as exc:
        raise InvalidProjectError(
            f"the clock returned a time outside the usable range: {exc}"
        ) from None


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
    identity: tuple[int, int] | None = None
    """``(device, inode)`` of the project directory when it was opened (an internal view)."""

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


def _check_manifest_version(data: object, path: Path) -> None:
    version = data.get("schema_version") if isinstance(data, dict) else None
    if isinstance(version, int) and not isinstance(version, bool) and version > MANIFEST_VERSION:
        raise UnsupportedProjectVersionError(
            f"{MANIFEST_NAME} was written by a newer ORSS (project schema_version {version}; this "
            f"ORSS reads up to {MANIFEST_VERSION}). It is not damaged: upgrade ORSS to open it",
            found=version,
            supported=MANIFEST_VERSION,
        )


def read_manifest(root: Path) -> ProjectManifest:
    """Read and validate ``project.yaml`` in ``root``."""
    path = root / MANIFEST_NAME
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise ProjectNotFoundError(
            f"the directory is not an ORSS project: there is no {MANIFEST_NAME}; create one with "
            "create_project"
        ) from None
    if not stat.S_ISREG(info.st_mode):
        raise InvalidProjectError(
            f"{MANIFEST_NAME} must be a regular file, not a link or directory"
        )
    try:
        data = read_untrusted(path, "project manifest", MAX_MANIFEST_BYTES)
        parsed = parse_yaml(data, document="project")
        _check_manifest_version(parsed.data, path)
        return ProjectManifest.model_validate(parsed.data)
    except ValidationError as exc:
        raise InvalidProjectError(
            f"{MANIFEST_NAME} is not a valid project manifest (schema_version 0 expected):\n"
            f"{_validation_text(exc)}"
        ) from None
    except ProductNotFoundError:  # pragma: no cover - raced with deletion
        raise ProjectNotFoundError(f"the directory has no {MANIFEST_NAME}") from None
    except ProductAccessError as exc:
        raise ProjectIOError(
            f"cannot read {MANIFEST_NAME}: the file system failed the read"
        ) from exc
    except SpecError as exc:
        detail = "; ".join(str(i) for i in exc.issues[:3]) or str(exc)
        raise InvalidProjectError(f"cannot read {MANIFEST_NAME}: {detail}") from None
    except LimitExceededError as exc:
        raise InvalidProjectError(f"cannot read {MANIFEST_NAME}: {exc}") from None


def _by_its_name(given: Path) -> Path:
    """The project's path by the name it was given, its parents resolved.

    Never by the directory's current name: Windows reads that from an open handle, and a delete
    that renames the project away between the open and the reading would hand a save the hidden
    name. The save would write there, find it still present and be reported as done. Built from
    the given name, the path is gone once the project is renamed, so
    :func:`check_still_present` sees it. A link is followed (the caller named the link).
    """
    if given.name in ("", "..") or _os.is_link_path(given) or given.is_junction():
        return given.resolve()
    return given.parent.resolve() / given.name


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
    path = _by_its_name(Path(text))
    if not path.is_dir():
        raise ProjectNotFoundError("the path is not a directory, so it holds no project")
    manifest = read_manifest(path)
    for sub in SUBDIRECTORIES:
        try:
            check_real_directory(path / sub, f"project directory {sub!r}")
        except FileNotFoundError:
            raise InvalidProjectError(
                f"the project is damaged: directory {sub!r} is missing; "
                f"expected {', '.join(SUBDIRECTORIES)} next to {MANIFEST_NAME}"
            ) from None
    info = path.stat()
    return Layout(path, manifest, (info.st_dev, info.st_ino))


def check_still_present(layout: Layout) -> None:
    """Require the project directory to be where it was when the layout was opened.

    A workspace delete renames the project away before it counts what is inside; a save checks
    this *after* its record is linked, so a save is reported as done only if the project was
    still in place after the write, and anything written before the rename is seen by the
    delete's count.

    A project that is missing is waited for briefly (about 0.2 s), because a delete that is
    refused renames the project away and back again.

    Raises:
        ProjectNotFoundError: the project was deleted (or replaced) while the save ran.
    """
    gone = True
    for _ in range(_PRESENCE_ATTEMPTS):
        try:
            info = layout.root.stat()
        except FileNotFoundError:
            gone = True
        else:
            gone = layout.identity is not None and (info.st_dev, info.st_ino) != layout.identity
        if not gone:
            return
        # A refused delete renames the project away for a moment and then back: wait for it.
        time.sleep(0.02)
    if gone:
        raise ProjectNotFoundError(
            "the project was deleted while this save was running; the revision was not kept "
            "(nothing was saved)"
        )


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
    """Read and verify revision ``number``'s record (its own hash, its place, its fields).

    Raises:
        RevisionNotFoundError: there is no such record file.
        UnsupportedProjectVersionError: the record was written by a newer ORSS.
        CorruptRevisionError: it does not parse, hash or validate.
    """
    path = layout.revisions_dir(kind, name) / f"{number:06d}.json"
    shown = f"revisions/{KIND_DIRECTORIES[kind]}/{name}/{number:06d}.json"
    try:
        raw = read_untrusted(path, "revision record", _MAX_RECORD_BYTES)
    except ProductNotFoundError:
        raise RevisionNotFoundError(f"{kind} {name!r} has no revision number {number}") from None
    except LimitExceededError:
        raise CorruptRevisionError(
            f"revision record {shown} is damaged: it is larger than {_MAX_RECORD_BYTES} bytes"
        ) from None
    except ProductAccessError as exc:
        raise ProjectIOError(
            f"cannot read revision record {shown}: the file system failed the read"
        ) from exc
    try:
        data = json.loads(raw)
        version = data.get("record_version", 1)
        if isinstance(version, int) and not isinstance(version, bool) and version > RECORD_VERSION:
            raise UnsupportedProjectVersionError(
                f"revision record {shown} was written by a newer ORSS (record_version "
                f"{version}; this ORSS reads up to {RECORD_VERSION}). It is not damaged: "
                "upgrade ORSS to read this project",
                found=version,
                supported=RECORD_VERSION,
            )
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
    except UnsupportedProjectVersionError:
        raise
    except ValidationError as exc:
        raise CorruptRevisionError(
            f"revision record {shown} is damaged: {_validation_text(exc)}"
        ) from None
    except RecursionError:
        raise CorruptRevisionError(
            f"revision record {shown} is damaged: it is nested too deeply to be a record"
        ) from None
    except (ValueError, KeyError, AttributeError, TypeError, OverflowError) as exc:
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


def read_page(
    layout: Layout, kind: str, name: str, head: RevisionInfo, *, before: int | None, limit: int
) -> tuple[list[RevisionInfo], int | None]:
    """Up to ``limit`` revisions older than number ``before`` (default: from the head), newest
    first, reading only those records, and the cursor for the next page (``None`` at the end).

    The parent links inside the page are checked, including the link from the page's oldest
    record to the record before it. Reading the whole chain is ``verify_project``'s job.
    """
    newest = head.number if before is None else min(before - 1, head.number)
    lowest = max(1, newest - limit)  # one older than the page, to check its parent link
    page = [
        head if number == head.number else read_record(layout, kind, name, number)
        for number in range(newest, lowest - 1, -1)
    ]
    for newer, older in itertools.pairwise(page):
        if newer.parent_id != older.revision_id:
            raise CorruptRevisionError(
                f"revision {newer.number} of {kind} {name!r} names parent {newer.parent_id}, "
                f"but revision {older.number} is {older.revision_id}; the history was altered"
            )
    shown = page[:limit]
    more = bool(shown) and shown[-1].number > 1
    return shown, (shown[-1].number if more else None)


def scan_documents(layout: Layout, kind: str) -> tuple[list[str], list[Problem]]:
    """``(names, problems)``: the documents of ``kind`` that have at least one revision record
    (sorted), and a :class:`Problem` for each entry of ``revisions/<kind>s/`` that cannot be
    one: a symbolic link, a stray file, a name that is not a document name. Hidden entries
    (``.DS_Store``) are ignored. Nothing is silently dropped."""
    base = layout.root / "revisions" / KIND_DIRECTORIES[kind]
    shown = f"revisions/{KIND_DIRECTORIES[kind]}"
    names: list[str] = []
    problems: list[Problem] = []
    try:
        with os.scandir(base) as entries:
            found = sorted(
                (e.name, e.is_symlink() or e.is_junction(), e.is_dir(follow_symlinks=False))
                for e in entries
            )
    except FileNotFoundError:
        return [], []
    for entry, is_link, is_dir in found:
        if entry.startswith("."):
            continue
        label = escape_text(entry, 100)
        path = f"{shown}/{label}"
        if is_link:
            problems.append(
                Problem(
                    code="symbolic_link",
                    message=f"{path} is a symbolic link, which a project must not contain; "
                    "the document is not listed. Remove the link",
                    path=path,
                )
            )
        elif not is_dir:
            problems.append(
                Problem(
                    code="not_a_document_directory",
                    message=f"{path} is not a document directory; remove or move it",
                    path=path,
                )
            )
        else:
            try:
                check_document_name(entry)
            except OrssError:
                problems.append(
                    Problem(
                        code="invalid_document_name",
                        message=f"{path} is not a valid document name; rename or remove it",
                        path=path,
                    )
                )
                continue
            if _numbers(base / entry):
                names.append(entry)
    return names, problems


def list_document_names(layout: Layout, kind: str) -> list[str]:
    """Names of the documents of ``kind`` that have at least one revision, sorted."""
    return scan_documents(layout, kind)[0]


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


def _bad_reference(head: RevisionInfo, ref: object) -> RevisionNotFoundError:
    return RevisionNotFoundError(
        f"a revision is given as a number (1-{head.number}) or an id (or 8+ hexadecimal "
        f"character prefix of one); got {_shown(ref)}"
    )


def _shown(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:59] + "\u2026"


def names_head(head: RevisionInfo, ref: object) -> bool | None:
    """Whether ``ref`` is the head, decided from the head alone: ``True``/``False`` for a number
    or a full 64-character id, ``None`` when it cannot be decided without the history (an id
    prefix, which might be ambiguous) or ``ref`` is not a usable reference."""
    if isinstance(ref, bool):
        return None
    if isinstance(ref, int):
        return ref == head.number
    if isinstance(ref, str):
        if _NUMBER.fullmatch(ref):
            return int(ref) == head.number
        lowered = ref.lower()
        if _FULL_ID.fullmatch(lowered):
            return lowered == head.revision_id
    return None


_IDS_DIR = ".ids"
"""Per document, ``revisions/<kind>s/<name>/.ids/<revision id>`` holds that revision's number, so
a full id is found by reading one record, not the whole history. It is only a hint: the record
it points to is read and its id compared, a missing or wrong hint falls back to the scan, and
``verify_project`` never relies on it."""


def _write_hint(layout: Layout, kind: str, name: str, revision_id: str, number: int) -> None:
    """Record the id-to-number hint of a committed revision (best effort)."""
    directory = layout.revisions_dir(kind, name) / _IDS_DIR
    try:
        ensure_directory(directory, layout.root)
        atomic_write(
            directory, revision_id, str(number).encode("ascii"), overwrite=True, durable=False
        )
    except (OSError, OrssError):
        return


def _hinted_revision(
    layout: Layout, kind: str, name: str, revision_id: str, head: RevisionInfo
) -> RevisionInfo | None:
    """The revision ``revision_id`` named by its hint, or ``None`` (no usable hint)."""
    try:
        raw = read_untrusted(layout.revisions_dir(kind, name) / _IDS_DIR / revision_id, "hint", 16)
        number = int(raw.decode("ascii"))
        if not 1 <= number <= head.number:
            return None
        info = read_record(layout, kind, name, number)
    except (OSError, OrssError, ValueError):
        return None
    return info if info.revision_id == revision_id else None


def find_revision(layout: Layout, kind: str, name: str, ref: str | int) -> RevisionInfo:
    """Resolve a revision reference: a number, a revision id or a prefix of one (8+ hex).

    Numbers are ASCII digits only (``"3"``, ``3``); ids are case-insensitive hexadecimal. A
    prefix that matches more than one revision is refused.
    """
    head = require_head(layout, kind, name)
    if isinstance(ref, bool) or not isinstance(ref, str | int):
        raise _bad_reference(head, f"a {type(ref).__name__}")
    if isinstance(ref, str) and _NUMBER.fullmatch(ref):
        ref = int(ref)
    if isinstance(ref, int):
        if not 1 <= ref <= head.number:
            raise RevisionNotFoundError(
                f"{kind} {name!r} has no revision {ref}; revisions are numbered 1-{head.number}"
            )
        return head if ref == head.number else read_record(layout, kind, name, ref)
    ref = ref.lower()
    if not _HEX.fullmatch(ref):
        raise RevisionNotFoundError(
            f"{_shown(ref)} is not a revision number or id; give a number 1-{head.number} or "
            "at least 8 hexadecimal characters of a revision id"
        )
    if ref == head.revision_id:
        return head
    if _FULL_ID.fullmatch(ref):
        hinted = _hinted_revision(layout, kind, name, ref, head)
        if hinted is not None:
            return hinted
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
    """The stored text of a revision, verified against its recorded hash."""
    path = layout.objects / f"{info.text_hash}.yaml"
    check_real_directory(layout.objects, "revision content directory")
    where = f"revision {info.number} of {info.kind} {info.name!r}"
    try:
        data = read_untrusted(path, "revision content file", MAX_DOCUMENT_BYTES + 1024)
    except ProductNotFoundError:
        raise CorruptRevisionError(
            f"{where} refers to content file revisions/objects/{info.text_hash}.yaml, "
            "which is missing"
        ) from None
    except LimitExceededError:
        raise CorruptRevisionError(
            f"content file revisions/objects/{info.text_hash}.yaml of {where} is too large to "
            f"be a document (more than {MAX_DOCUMENT_BYTES} bytes)"
        ) from None
    except ProductAccessError as exc:
        raise ProjectIOError(
            f"cannot read content file revisions/objects/{info.text_hash}.yaml of {where}: "
            "the file system failed the read"
        ) from exc
    actual = _digest(data)
    if actual != info.text_hash:
        raise CorruptRevisionError(
            f"content file revisions/objects/{info.text_hash}.yaml of {where} is corrupted: "
            f"its SHA-256 is {actual}; restore the project from a backup or restore an earlier "
            "revision that is intact"
        )
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:  # pragma: no cover - the hash matched, so we wrote it
        raise CorruptRevisionError(f"content of {where} is not UTF-8") from None


def canonical_size_issue(kind: str, name: str, text: str) -> Issue | None:
    """An error issue if the canonical text of a document is larger than the size limit.

    A document can be valid and small as given (compact JSON) yet longer once written as
    canonical YAML; such a revision could be committed but never read back, so it is refused
    before anything is stored.
    """
    size = len(text.encode("utf-8"))
    if size <= MAX_DOCUMENT_BYTES:
        return None
    return Issue(
        kind,
        "",
        IssueCode.TOO_LARGE,
        f"the canonical form of {kind} {name!r} is {size} bytes, more than the "
        f"{MAX_DOCUMENT_BYTES}-byte limit (the canonical YAML is longer than the text you "
        "gave); split the document or use fewer, shorter values",
        size,
    )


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


def read_view(layout: Layout, kind: str, name: str) -> bytes | None:
    """The bytes of ``documents/<kind>/<name>.yaml``; ``None`` if there is no regular file
    (a link or directory there is left for the view refresh to report). A file over the
    document limit is returned cut at one byte more, so that it compares as different.

    Raises:
        DocumentEditedError: the file is there and cannot be read.
    """
    path = layout.documents_dir(kind) / f"{name}.yaml"
    try:
        if _os.is_link_path(path) or not path.is_file():
            return None
        descriptor = _os.open(path, os.O_RDONLY)  # waits out a writer on Windows
        with os.fdopen(descriptor, "rb") as handle:
            return handle.read(MAX_DOCUMENT_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _unreadable(kind, name, exc) from exc


def keep_view(layout: Layout, kind: str, name: str) -> str | None:
    """Before a view is replaced, keep its bytes in the content store; returns their digest."""
    data = read_view(layout, kind, name)
    if data is None or len(data) > MAX_DOCUMENT_BYTES:
        return None
    digest = _digest(data)
    if not (layout.objects / f"{digest}.yaml").exists():
        _store_blob(layout, data, digest)
    return digest


@dataclass(frozen=True, slots=True)
class ViewState:
    """How a view file differs from its document: ``edited`` (it matches no revision) or it
    holds the content of an earlier one (``holds``)."""

    edited: bool
    holds: int | None = None


def view_state(layout: Layout, kind: str, name: str, head: RevisionInfo | None) -> ViewState | None:
    """``None`` when there is no view or it holds the current revision."""
    try:
        data = read_view(layout, kind, name)
    except DocumentEditedError:
        return ViewState(edited=True)  # for all anyone knows
    if data is None:
        return None
    digest = _digest(data)
    if head is None:
        return ViewState(edited=True)
    if digest == head.text_hash:
        return None
    for info in reversed(read_history(layout, kind, name)):
        if info.text_hash == digest:
            return ViewState(edited=False, holds=info.number)
    return ViewState(edited=True)


def edited_error(kind: str, name: str) -> DocumentEditedError:
    path = f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml"
    return DocumentEditedError(
        f"{path} has been edited by hand and holds changes no revision has, so nothing was "
        "saved. Take the edit in as a new revision (take_in_edits) or discard it "
        "(discard_document_edit), then save again",
        kind=kind,
        name=name,
    )


def require_readable(layout: Layout, kind: str, name: str) -> None:
    """Raise :class:`~orss.errors.DocumentEditedError` if the file under ``documents/`` cannot be
    read: whether it holds a hand edit cannot be told, so it is not written over."""
    path = layout.documents_dir(kind) / f"{name}.yaml"
    try:
        if _os.is_link_path(path) or not path.is_file():
            return
        descriptor = _os.open(path, os.O_RDONLY)  # waits out a writer on Windows
        try:
            os.read(descriptor, 1)
        finally:
            os.close(descriptor)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _unreadable(kind, name, exc) from None


def _unreadable(kind: str, name: str, exc: OSError) -> DocumentEditedError:
    return DocumentEditedError(
        f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml cannot be read "
        f"({exc.strerror or type(exc).__name__}), so nothing was saved: saving would write "
        "over a file that may hold changes no revision has. Make it readable, or move it "
        "out of the project, then save again",
        kind=kind,
        name=name,
    )


def require_unedited(layout: Layout, kind: str, name: str, head: RevisionInfo | None) -> None:
    """Raise :class:`~orss.errors.DocumentEditedError` if saving would overwrite a hand edit."""
    require_readable(layout, kind, name)
    state = view_state(layout, kind, name, head)
    if state is not None and state.edited:
        raise edited_error(kind, name)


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
        require_readable(layout, kind, name)
        keep_view(layout, kind, name)
        with atomic_file(directory, f"{name}.yaml", overwrite=True) as handle:
            handle.write(text.encode("utf-8"))
        again = head_revision(layout, kind, name)
        if again is not None and again.number == head.number:
            return


@dataclass(frozen=True, slots=True)
class Committed:
    """Outcome of :func:`commit_revision`.

    ``revision`` is the new revision, or the unchanged head when ``created`` is false (``None``
    for a dry run that would create one). ``view_warning`` says why ``documents/`` could not be
    updated after a successful commit.
    """

    created: bool
    revision: RevisionInfo | None
    previous: RevisionInfo | None
    next_number: int
    view_warning: str | None = None
    view_replaced: str | None = None


def conflict(kind: str, name: str, head: RevisionInfo, base: object) -> RevisionConflictError:
    """The conflict error naming the current revision."""
    given = "no base_revision" if base is None else f"base_revision {_shown(base)}"
    return RevisionConflictError(
        f"{kind} {name!r} has changed: this save was based on {given}, but the current revision "
        f"is {head.revision_id} (number {head.number}, by {head.author!r} at "
        f"{_stamp(head.timestamp_utc)}). Nothing was saved. Re-read the document, apply your "
        f"change to it and save again with base_revision={head.revision_id!r}",
        current_revision_id=head.revision_id,
        current_number=head.number,
    )


def check_base(
    layout: Layout, kind: str, name: str, head: RevisionInfo | None, base: str | int | None
) -> None:
    """Require ``base`` to be the head (or, for a new document, ``None``).

    Compares with the head only, so it costs the same however long the history is.

    Raises:
        DocumentNotFoundError: a base was given for a document that does not exist.
        RevisionNotFoundError: ``base`` is not a usable revision reference of the document.
        RevisionConflictError: ``base`` is a real revision but not the current one, or missing.
    """
    if head is None:
        if base is not None:
            raise DocumentNotFoundError(
                f"cannot base a save on revision {_shown(base)}: the project has no {kind} "
                f"document {name!r} yet; omit base_revision to create it"
            )
        return
    if base is not None:
        if names_head(head, base):
            return
        # An unusable reference is "not found", not a conflict; a prefix is resolved (and
        # checked for ambiguity), which reads the history, but only for a prefix or a stale id.
        if find_revision(layout, kind, name, base).revision_id == head.revision_id:
            return
    raise conflict(kind, name, head, base)


def commit_revision(
    layout: Layout,
    kind: str,
    name: str,
    text: str,
    *,
    canonical: str,
    base: str | int | None,
    author: str,
    message: str,
    restored_from: str | None,
    clock: Clock,
    dry_run: bool = False,
    taking_in: bool = False,
    announce: Callable[[str], None] | None = None,
) -> Committed:
    """Append a revision holding ``text`` (already validated; ``canonical`` is the canonical form
    of what it says, and the caller has checked that the two agree).

    ``base`` is the revision the caller based the change on (``None`` only for a new document);
    it is compared with the current head before anything is written. Returns the unchanged head
    with ``created=False`` when ``text`` equals its text. With ``dry_run`` every check runs and
    nothing is written. ``announce`` is told the id of the revision before it is linked, so
    that a writer of several documents knows which revisions are its own even if it is killed.

    Once the record is linked the save has succeeded; a failure to refresh ``documents/``
    afterwards is returned as ``view_warning``, not raised.

    Raises:
        SpecValidationError: the canonical text is larger than the document size limit (a
            ``too_large`` issue); nothing was stored.
        RevisionConflictError: the base is not the current revision, or the slot was taken by
            a concurrent save. Nothing was changed.
        InvalidProjectError: the clock returned something that is not a time.
    """
    too_large = canonical_size_issue(kind, name, canonical)
    if too_large is not None:
        raise SpecValidationError([too_large])
    data = text.encode("utf-8")
    digest = _digest(data)
    meaning = _digest(canonical.encode("utf-8"))
    head = head_revision(layout, kind, name)
    check_base(layout, kind, name, head, base)
    if head is not None and head.text_hash == digest:
        return Committed(False, head, head, head.number)
    number = 1 if head is None else head.number + 1
    require_readable(layout, kind, name)
    state = None if taking_in else view_state(layout, kind, name, head)
    if state is not None and state.edited:
        raise edited_error(kind, name)
    replaced = None
    if state is not None:
        replaced = (
            f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml held the content of revision "
            f"{state.holds}, not of the current revision; it is replaced by the new revision"
        )
    if dry_run:
        return Committed(False, None, head, number)
    stamp = read_clock(clock)
    ensure_directory(layout.documents_dir(kind), layout.root)  # refuse a symlinked view first
    _store_blob(layout, data, digest)
    body: dict[str, Any] = {
        "author": author,
        "content_hash": meaning,
        "kind": kind,
        "message": message,
        "name": name,
        "number": number,
        "parent_id": None if head is None else head.revision_id,
        "record_version": 1,
        "restored_from": restored_from,
        "size_bytes": len(data),
        "timestamp_utc": stamp,
    }
    if digest != meaning:
        body.update(record_version=RECORD_VERSION, text_hash=digest)
    revision_id = _record_id(body)
    record = json.dumps({**body, "revision_id": revision_id}, sort_keys=True, indent=1) + "\n"
    directory = layout.revisions_dir(kind, name)
    ensure_directory(directory, layout.root)
    if announce is not None:
        announce(revision_id)
    try:
        with atomic_file(directory, f"{number:06d}.json", overwrite=False) as handle:
            handle.write(record.encode("ascii"))
    except TargetExistsError:
        newest = head_revision(layout, kind, name)
        assert newest is not None  # the slot exists, so there is a head  # noqa: S101
        raise conflict(kind, name, newest, base) from None
    info = RevisionInfo.model_validate({**body, "revision_id": revision_id})
    _write_hint(layout, kind, name, revision_id, number)
    check_still_present(layout)
    failed = refresh_view(layout, kind, name)
    return Committed(True, info, head, number, failed, replaced)


def refresh_view(layout: Layout, kind: str, name: str) -> str | None:
    """Update ``documents/`` after a commit; ``None`` on success, else a sentence saying why not
    (the revision is saved regardless; ``verify_project(repair_views=True)`` repairs the view)."""
    try:
        materialise(layout, kind, name)
    except Exception as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        return (
            f"the revision was saved, but documents/{KIND_DIRECTORIES[kind]}/{name}.yaml could "
            f"not be updated ({type(exc).__name__}: {reason}); get_document is not affected; "
            "run verify_project with repair_views=True once the cause is fixed"
        )
    return None
