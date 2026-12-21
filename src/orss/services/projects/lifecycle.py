"""Create, open, list and describe projects."""

import os
import secrets
import shutil
import stat
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from orss.errors import (
    InvalidProductError,
    InvalidProjectError,
    OrssError,
    ProjectExistsError,
    TargetExistsError,
)
from orss.io._fs import atomic_file, check_path_arg
from orss.services.projects._store import (
    MANIFEST_NAME,
    SUBDIRECTORIES,
    Clock,
    Layout,
    list_document_names,
    open_layout,
    read_history,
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
_MAX_LISTED = 1000


def _summary(layout: Layout) -> ProjectSummary:
    m = layout.manifest
    return ProjectSummary(
        root=str(layout.root), name=m.name, project_id=m.project_id, created_utc=m.created_utc
    )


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
        raise InvalidProjectError(
            f"cannot create the project at {str(path)!r}: {exc.strerror or exc}"
        ) from exc
    except BaseException:
        if created_root and not (path / MANIFEST_NAME).exists():
            shutil.rmtree(path, ignore_errors=True)
        raise
    return _summary(open_layout(path))


def open_project(root: str | os.PathLike[str]) -> ProjectSummary:
    """Open an existing project and return its summary.

    Raises:
        ProjectNotFoundError: no project at ``root``.
        InvalidProjectError: the manifest or layout is invalid.
        UnsafePathError: part of the project is a symbolic link.
    """
    return _summary(open_layout(root))


def list_projects(parent: str | os.PathLike[str]) -> ProjectList:
    """List the projects that are direct subdirectories of ``parent``, sorted by directory name.

    A subdirectory that has a ``project.yaml`` but cannot be opened is reported in ``problems``
    with the reason, not raised. Symbolic links are skipped. At most 1000 are listed.

    Raises:
        InvalidProjectError: ``parent`` is not a usable directory.
    """
    try:
        text = check_path_arg(parent, "parent")
    except InvalidProductError as exc:
        raise InvalidProjectError(str(exc)) from None
    base = Path(text).resolve()
    if not base.is_dir():
        raise InvalidProjectError(f"parent {str(base)!r} is not an existing directory")
    projects: list[ProjectSummary] = []
    problems: list[str] = []
    with os.scandir(base) as entries:
        children = sorted(
            (e for e in entries if e.is_dir(follow_symlinks=False)), key=lambda e: e.name
        )
    for entry in children[:_MAX_LISTED]:
        if not os.path.lexists(Path(entry.path) / MANIFEST_NAME):
            continue
        try:
            projects.append(_summary(open_layout(entry.path)))
        except OrssError as exc:
            problems.append(f"{entry.name}: {exc}")
    return ProjectList(parent=str(base), projects=tuple(projects), problems=tuple(problems))


def _count(directory: Path) -> int:
    try:
        with os.scandir(directory) as entries:
            return sum(1 for _ in entries)
    except OSError:  # pragma: no cover
        return 0


def describe_project(root: str | os.PathLike[str]) -> ProjectDescription:
    """Describe a project: manifest, the layout, every document with its current revision, and
    the number of entries in ``outputs/`` and ``cache/``.

    Raises:
        ProjectNotFoundError, InvalidProjectError, UnsafePathError: as :func:`open_project`.
        CorruptRevisionError: a revision record is damaged.
    """
    layout = open_layout(root)
    documents: list[DocumentSummary] = []
    total = 0
    for kind in KIND_DIRECTORIES:
        for name in list_document_names(layout, kind):
            history = read_history(layout, kind, name)
            total += len(history)
            documents.append(
                DocumentSummary(
                    kind=kind,  # type: ignore[arg-type]
                    name=name,
                    revision_count=len(history),
                    current=history[-1],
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
    )
