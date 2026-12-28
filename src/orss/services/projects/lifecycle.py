"""Create, open, list and describe projects."""

import os
import re
import secrets
import shutil
import stat
from collections.abc import Callable, Collection
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from orss._fsutil import atomic_file, check_hard_links, check_path_arg
from orss.errors import (
    InvalidCursorError,
    InvalidProductError,
    InvalidProjectError,
    OrssError,
    ProjectExistsError,
    ProjectIOError,
    TargetExistsError,
)
from orss.services._common import (
    DEFAULT_PAGE,
    Problem,
    check_page_limit,
    decode_cursor,
    encode_cursor,
    escape_text,
)
from orss.services.projects import journal
from orss.services.projects._guard import public
from orss.services.projects._store import (
    MANIFEST_NAME,
    SUBDIRECTORIES,
    Clock,
    Layout,
    head_revision,
    open_layout,
    scan_documents,
    utc_now,
)
from orss.services.projects.models import (
    KIND_DIRECTORIES,
    DocumentSummary,
    ProjectDescription,
    ProjectList,
    ProjectManifest,
    ProjectSummary,
)
from orss.services.specs.serialization import dump_yaml

__all__ = [
    "create_project",
    "describe_project",
    "distinct_name",
    "list_project_page",
    "list_projects",
    "open_project",
    "rename_project",
]

LAYOUT_DESCRIPTION = {
    MANIFEST_NAME: "manifest: kind, schema_version, project_id, name, description, created_utc",
    "documents/": "current text of each document, one YAML file per document, by kind",
    **{
        f"documents/{d}/": f"current {k} documents, <name>.yaml"
        for k, d in KIND_DIRECTORIES.items()
    },
    "revisions/": "immutable history; append-only; the source of truth for documents/",
    "revisions/objects/": "document content named by SHA-256, <sha256>.yaml",
    "revisions/<kind>s/<name>/": "one record per revision, <NNNNNN>.json",
    "outputs/": "products written by jobs",
    "cache/": "regenerable data (atmosphere tables, ...)",
}


def _summary(layout: Layout) -> ProjectSummary:
    m = layout.manifest
    return ProjectSummary(
        root=str(layout.root), name=m.name, project_id=m.project_id, created_utc=m.created_utc
    )


@public
def create_project(
    root: str | os.PathLike[str],
    name: str,
    description: str = "",
    *,
    clock: Clock | None = None,
    id_factory: Callable[[], str] | None = None,
) -> ProjectSummary:
    """Create a project in the directory ``root``.

    ``root`` must not exist (its parent must) or be an empty directory. Creates ``documents/``,
    ``revisions/``, ``outputs/``, ``cache/`` and, last, ``project.yaml``, so a directory holding
    a manifest is always a complete project.

    Args:
        root: directory of the new project.
        name: one line of text naming the project.
        description: optional free text.
        clock: returns the creation time (UTC); defaults to the system clock.
        id_factory: returns the 32-hex-character project id; defaults to a random one.

    Raises:
        InvalidProjectError: ``name``, ``description`` or ``root`` is invalid (the message names
            the field and what is valid).
        ProjectExistsError: ``root`` is already a project or is a non-empty directory.
        UnsupportedFileSystemError: the file system has no hard links (see
        ``docs/guides/projects.md``).
    """
    try:
        text = check_path_arg(root, "project root")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    path = Path(text).absolute()
    parent = path.parent.resolve()
    if not parent.is_dir():
        raise InvalidProjectError(
            "the parent directory of the project root does not exist; create it first"
        )
    path = parent / path.name
    moment: datetime = (clock or utc_now)()
    try:
        manifest = ProjectManifest.model_validate(
            {
                "kind": "project",
                "schema_version": 0,
                "project_id": (id_factory or (lambda: secrets.token_hex(16)))(),
                "name": name,
                "description": description,
                "created_utc": moment,
            }
        )
    except ValidationError as exc:
        detail = "; ".join(
            f"{'/'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidProjectError(f"invalid project {detail}") from None
    created_root = False
    try:
        try:
            path.mkdir()
            created_root = True
        except FileExistsError:
            info = os.lstat(path)
            if not stat.S_ISDIR(info.st_mode) or any(path.iterdir()):
                raise ProjectExistsError(
                    "the project root already exists and is not an empty directory; choose a new "
                    "directory (or open the existing project with open_project)"
                ) from None
        check_hard_links(path)
        for sub in SUBDIRECTORIES:
            (path / sub).mkdir(exist_ok=True)
        for kind_dir in KIND_DIRECTORIES.values():
            (path / "documents" / kind_dir).mkdir(exist_ok=True)
            (path / "revisions" / kind_dir).mkdir(exist_ok=True)
        (path / "revisions" / "objects").mkdir(exist_ok=True)
        data = dump_yaml(manifest.model_dump(mode="json")).encode("utf-8")
        try:
            with atomic_file(path, MANIFEST_NAME, overwrite=False) as handle:
                handle.write(data)
        except TargetExistsError:
            created_root = False  # another creator won; its project must not be removed
            raise ProjectExistsError(
                f"the project root is already a project (it has {MANIFEST_NAME})"
            ) from None
    except OSError as exc:
        if created_root and not (path / MANIFEST_NAME).exists():
            shutil.rmtree(path, ignore_errors=True)
        raise ProjectIOError(f"cannot create the project: {exc.strerror or exc.errno}") from exc
    except BaseException:
        if created_root and not (path / MANIFEST_NAME).exists():
            shutil.rmtree(path, ignore_errors=True)
        raise
    return _summary(open_layout(path))


@public
def rename_project(root: str | os.PathLike[str], name: str) -> ProjectSummary:
    """Give a project another name. Only ``project.yaml`` changes; documents, history and
    outputs stay, and so does the directory.

    Raises:
        InvalidProjectError: ``name`` is not one line of text.
        ProjectNotFoundError, UnsafePathError: as :func:`open_project`.
    """
    layout = open_layout(root)
    try:
        manifest = ProjectManifest.model_validate({**layout.manifest.model_dump(), "name": name})
    except ValidationError as exc:
        detail = "; ".join(
            f"{'/'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidProjectError(f"invalid project {detail}") from None
    data = dump_yaml(manifest.model_dump(mode="json")).encode("utf-8")
    try:
        with atomic_file(layout.root, MANIFEST_NAME, overwrite=True) as handle:
            handle.write(data)
    except OSError as exc:
        raise ProjectIOError(f"cannot rename the project: {exc.strerror or exc.errno}") from exc
    return _summary(open_layout(layout.root))


def distinct_name(name: str, taken: Collection[str]) -> str:
    """``name``, or ``name 2``, ``name 3``, ... so that it differs from every name in
    ``taken``, ignoring case and spaces at the ends."""
    used = {t.strip().casefold() for t in taken}
    if name.strip().casefold() not in used:
        return name
    number = 2
    while f"{name.strip()} {number}".casefold() in used:
        number += 1
    return f"{name.strip()} {number}"


@public
def open_project(root: str | os.PathLike[str]) -> ProjectSummary:
    """Open an existing project and return its summary. A write of several documents that did
    not finish is undone first (:mod:`orss.services.projects.journal`).

    Raises:
        ProjectNotFoundError: no project at ``root``.
        InvalidProjectError: the manifest or layout is invalid.
        UnsafePathError: part of the project is a symbolic link.
    """
    layout = open_layout(root)
    journal.recover(layout.root)
    return _summary(layout)


def list_project_page(
    base_directory: str | os.PathLike[str],
    *,
    limit: int,
    cursor: str | None,
    name_filter: re.Pattern[str] | None,
    scope: str,
    as_slugs: bool,
) -> ProjectList:
    """One page of the projects directly inside ``base_directory`` (see :func:`list_projects`).

    ``name_filter`` limits the directory names considered (a workspace passes its slug
    pattern); ``scope`` names the listing in its cursors; with ``as_slugs`` the summaries carry
    the directory name as ``slug`` and no server path, as a workspace returns them.
    """
    try:
        text = check_path_arg(base_directory, "parent")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    size = check_page_limit(limit)
    after = None if cursor is None else decode_cursor(cursor, f"projects:{scope}")
    if after is not None and not isinstance(after, str):
        raise InvalidCursorError("cursor is malformed; pass back the next_cursor unchanged")
    base = Path(text).resolve()
    if not base.is_dir():
        raise InvalidProjectError("parent is not an existing directory")
    with os.scandir(base) as entries:
        names = sorted(
            e.name
            for e in entries
            if not e.name.startswith(".")
            and (name_filter is None or name_filter.fullmatch(e.name))
            and e.is_dir(follow_symlinks=False)
        )
    candidates = [n for n in names if os.path.lexists(base / n / MANIFEST_NAME)]
    pending = [n for n in candidates if after is None or n > after]
    page = pending[:size]
    projects: list[ProjectSummary] = []
    problems: list[Problem] = []
    for name in page:
        try:
            found = _summary(open_layout(base / name))
        except OrssError as exc:
            problems.append(
                Problem(code=exc.code, message=f"{escape_text(name, 80)}: {exc}", path=name)
            )
            continue
        if as_slugs:
            found = found.model_copy(update={"slug": name, "root": ""})
        projects.append(found)
    more = len(pending) > size
    return ProjectList(
        parent="" if as_slugs else str(base),
        projects=tuple(projects),
        problems=tuple(problems),
        total=len(candidates),
        next_cursor=encode_cursor(f"projects:{scope}", page[-1]) if more else None,
        has_more=more,
    )


@public
def list_projects(
    parent: str | os.PathLike[str],
    *,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
) -> ProjectList:
    """List the projects that are direct subdirectories of ``parent``, sorted by directory name.

    Directories without a ``project.yaml`` are skipped *before* the limit is applied, so a
    thousand empty directories never hide a project. At most ``limit`` entries (1 to 1000,
    default 50) are listed; ``total`` counts every project directory. When ``has_more`` is
    true, ``next_cursor`` (an opaque string) goes in ``cursor`` for the next page; it is
    ``None`` on the last page. A subdirectory that has a ``project.yaml`` but cannot be opened
    is reported in ``problems`` (it counts towards the limit). Symbolic links and hidden
    directories are skipped.

    Raises:
        InvalidProjectError: ``parent`` is not a usable directory, ``limit`` is not 1 to 1000,
            or ``cursor`` is malformed or belongs to another listing.
    """
    return list_project_page(
        parent, limit=limit, cursor=cursor, name_filter=None, scope="path", as_slugs=False
    )


def _count(directory: Path) -> int:
    try:
        with os.scandir(directory) as entries:
            return sum(1 for _ in entries)
    except OSError:  # pragma: no cover
        return 0


@public
def describe_project(root: str | os.PathLike[str]) -> ProjectDescription:
    """Describe a project: manifest, the layout, every document with its current revision, and
    the number of entries in ``outputs/`` and ``cache/``.

    Only each document's newest record is read. A document with damaged records is listed with
    ``problem`` set (and named in ``problems``) rather than failing the call.

    Raises:
        ProjectNotFoundError, InvalidProjectError, UnsafePathError: as :func:`open_project`.
    """
    layout = open_layout(root)
    documents: list[DocumentSummary] = []
    problems: list[str] = []
    total = 0
    for kind in KIND_DIRECTORIES:
        names, found = scan_documents(layout, kind)
        problems += [p.message for p in found]
        for name in names:
            try:
                head = head_revision(layout, kind, name)
            except OrssError as exc:
                problems.append(f"{kind} {name!r}: {exc}")
                documents.append(
                    DocumentSummary(
                        kind=kind,  # type: ignore[arg-type]
                        name=name,
                        revision_count=None,
                        current=None,
                        problem=str(exc),
                    )
                )
                continue
            assert head is not None  # noqa: S101 - the scan found a record
            total += head.number
            documents.append(
                DocumentSummary(
                    kind=kind,  # type: ignore[arg-type]
                    name=name,
                    revision_count=head.number,
                    current=head,
                )
            )
    return ProjectDescription(
        root=str(layout.root),
        manifest=layout.manifest,
        layout=dict(LAYOUT_DESCRIPTION),
        documents=tuple(documents),
        revision_total=total,
        outputs_entries=_count(layout.root / "outputs"),
        cache_entries=_count(layout.root / "cache"),
        problems=tuple(problems),
    )
