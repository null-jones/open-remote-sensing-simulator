"""Create, open, list and describe projects."""

import os
import secrets
import shutil
import stat
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from orss._fsutil import atomic_file, check_hard_links, check_path_arg
from orss.errors import (
    InvalidProductError,
    InvalidProjectError,
    OrssError,
    ProjectExistsError,
    ProjectIOError,
    TargetExistsError,
)
from orss.services.projects._guard import check_limit, public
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

__all__ = ["create_project", "describe_project", "list_projects", "open_project"]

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
        UnsupportedFileSystemError: the file system has no hard links (see ``docs/projects.md``).
    """
    try:
        text = check_path_arg(root, "project root")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    path = Path(text).absolute()
    parent = path.parent.resolve()
    if not parent.is_dir():
        raise InvalidProjectError(
            f"the parent directory {str(parent)!r} of the project root does not exist; "
            "create it first"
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
    except Exception as exc:
        errors = getattr(exc, "errors", None)
        detail = (
            "; ".join(f"{'/'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors())
            if errors
            else str(exc)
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
                    f"{str(path)!r} already exists and is not an empty directory; choose a new "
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
                f"{str(path)!r} is already a project (it has {MANIFEST_NAME})"
            ) from None
    except OSError as exc:
        if created_root and not (path / MANIFEST_NAME).exists():
            shutil.rmtree(path, ignore_errors=True)
        raise ProjectIOError(
            f"cannot create the project at {str(path)!r}: {exc.strerror or exc}"
        ) from exc
    except BaseException:
        if created_root and not (path / MANIFEST_NAME).exists():
            shutil.rmtree(path, ignore_errors=True)
        raise
    return _summary(open_layout(path))


@public
def open_project(root: str | os.PathLike[str]) -> ProjectSummary:
    """Open an existing project and return its summary.

    Raises:
        ProjectNotFoundError: no project at ``root``.
        InvalidProjectError: the manifest or layout is invalid.
        UnsafePathError: part of the project is a symbolic link.
    """
    return _summary(open_layout(root))


@public
def list_projects(
    parent: str | os.PathLike[str], *, limit: int | None = None, after: str | None = None
) -> ProjectList:
    """List the projects that are direct subdirectories of ``parent``, sorted by directory name.

    Directories without a ``project.yaml`` are skipped *before* the limit is applied, so a
    thousand empty directories never hide a project. At most ``limit`` projects (default 50, at
    most 1000) are listed; when more exist ``truncated`` is true and ``next_cursor`` goes in
    ``after`` for the next page. A subdirectory that has a ``project.yaml`` but cannot be opened
    is reported in ``problems`` (it counts towards the limit). Symbolic links and hidden
    directories are skipped.

    Raises:
        InvalidProjectError: ``parent`` is not a usable directory, or ``limit``/``after`` is
            invalid.
    """
    try:
        text = check_path_arg(parent, "parent")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    size = check_limit(limit)
    if after is not None and not isinstance(after, str):
        raise InvalidProjectError(
            f"after must be the next_cursor of a previous page; got {after!r}"
        )
    base = Path(text).resolve()
    if not base.is_dir():
        raise InvalidProjectError(f"parent {str(base)!r} is not an existing directory")
    with os.scandir(base) as entries:
        names = sorted(
            e.name
            for e in entries
            if not e.name.startswith(".") and e.is_dir(follow_symlinks=False)
        )
    projects: list[ProjectSummary] = []
    problems: list[str] = []
    cursor: str | None = None
    truncated = False
    for name in names:
        if after is not None and name <= after:
            continue
        if not os.path.lexists(base / name / MANIFEST_NAME):
            continue
        if len(projects) + len(problems) >= size:
            truncated = True
            break
        cursor = name
        try:
            projects.append(_summary(open_layout(base / name)))
        except OrssError as exc:
            problems.append(f"{name}: {exc}")
    return ProjectList(
        parent=str(base),
        projects=tuple(projects),
        problems=tuple(problems),
        truncated=truncated,
        next_cursor=cursor if truncated else None,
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
        problems += found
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
