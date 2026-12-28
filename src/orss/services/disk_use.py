"""What the runs, exports and data sets of a workspace take on disk, and removing one.

Only what ORSS made under a project's ``outputs/`` and ``cache/datasets/`` is listed and
removed, never its documents or their history. A link is never followed: a folder that is one,
or that is reached through one, is neither listed nor removed. What a queued or running job is
writing is listed as busy and refused.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss import _os
from orss.errors import (
    InvalidArgumentError,
    OrssError,
    ProductNotFoundError,
    ProjectBusyError,
)
from orss.services.dataset_sets import (
    cache_keys,
    dataset_jobs_of,
    delete_dataset,
    folder_size,
    list_datasets,
    project_sets_locked,
)
from orss.services.jobs.models import ACTIVE_STATES, JobStatus
from orss.services.projects import resolve_in_project

if TYPE_CHECKING:
    from orss.services.jobs import JobRunner
    from orss.services.projects import Workspace

__all__ = [
    "DiskItem",
    "DiskKind",
    "DiskUse",
    "FreedDisk",
    "delete_disk_item",
    "disk_use",
]

DiskKind = Literal["run", "export", "dataset", "cache"]
_EXPORTS = "exports"
_CACHE_NAME = "images"
_MOST_ITEMS = 200
_DATASET_OPERATIONS = ("dataset.build", "dataset.preview")
_EXPORT_OPERATION = "product.export"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DiskItem(_Model):
    """One thing that takes disk and can be removed."""

    project: str
    kind: DiskKind
    name: str = Field(description="With project and kind, what delete takes.")
    title: str
    holds: str = Field(description="One line: what removing it deletes.")
    bytes: int
    updated_utc: datetime | None = None
    busy: bool = Field(default=False, description="A job is writing it; it cannot be removed.")


class DiskUse(_Model):
    """What takes disk in the workspace, the largest first."""

    items: tuple[DiskItem, ...]
    total_bytes: int = Field(description="Of everything found, also what is not listed.")
    free_bytes: int
    more: int = Field(default=0, description="Smaller items not listed.")


class FreedDisk(_Model):
    freed_bytes: int


def _folders(path: Path) -> Iterator[Path]:
    """The folders directly in ``path``; links are passed over."""
    if _os.is_link_path(path):
        return
    try:
        with os.scandir(path) as entries:
            found = sorted(e.name for e in entries if e.is_dir(follow_symlinks=False))
    except OSError:
        return
    yield from (path / name for name in found if not name.startswith("."))


def _jobs(runner: JobRunner, slug: str) -> dict[str, JobStatus]:
    found: dict[str, JobStatus] = {}
    cursor = None
    while True:
        page = runner.list_jobs(project=slug, limit=1000, cursor=cursor)
        found.update({job.job_id: job for job in page.jobs})
        cursor = page.next_cursor
        if cursor is None:
            return found


def _modified(folder: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(folder.lstat().st_mtime, UTC)
    except OSError:
        return None


def _run_title(job: JobStatus | None, name: str) -> str:
    if job is None:
        return name
    if job.label:
        return job.label
    named = [i.name for i in job.inputs if i.kind in ("run", "scene")]
    return " · ".join(dict.fromkeys(named)) or name


def _outputs(root: str, slug: str, jobs: dict[str, JobStatus]) -> Iterator[DiskItem]:
    outputs = Path(root) / "outputs"
    exporting = any(
        j.operation == _EXPORT_OPERATION and j.state in ACTIVE_STATES for j in jobs.values()
    )
    for folder in _folders(outputs):
        if folder.name == _EXPORTS:
            for export in _folders(folder):
                yield DiskItem(
                    project=slug,
                    kind="export",
                    name=export.name,
                    title=export.name,
                    holds="The exported files",
                    bytes=folder_size(export),
                    updated_utc=_modified(export),
                    busy=exporting,
                )
            continue
        job = jobs.get(folder.name)
        if job is not None and job.operation in _DATASET_OPERATIONS:
            continue  # counted with its set
        size = folder_size(folder)
        if not size:
            continue  # a job that wrote nothing here, such as an export's
        yield DiskItem(
            project=slug,
            kind="run",
            name=folder.name,
            title=_run_title(job, folder.name),
            holds="The run's picture and data",
            bytes=size,
            updated_utc=(job.finished_utc or job.submitted_utc) if job else _modified(folder),
            busy=job is not None and job.state in ACTIVE_STATES,
        )


def _unused_images(root: str, runner: JobRunner, slug: str, names: set[str]) -> list[Path]:
    """The image caches no set of the project uses any more."""
    used: set[str] = set()
    for operation in _DATASET_OPERATIONS:
        for name, jobs in dataset_jobs_of(runner, slug, operation).items():
            if name in names:
                used.update(key for job in jobs for key in cache_keys(root, job))
    return [f for f in _folders(Path(root) / "cache" / "datasets") if f.name not in used]


def _dataset_at_work(jobs: dict[str, JobStatus]) -> bool:
    return any(
        j.operation in _DATASET_OPERATIONS and j.state in ACTIVE_STATES for j in jobs.values()
    )


def _sets(root: str, runner: JobRunner, slug: str) -> Iterator[DiskItem]:
    listed = list_datasets(runner, root, slug)
    names = {s.name for s in listed.datasets}
    for found in listed.datasets:
        if not found.disk_bytes:
            continue
        busy = found.state in ("queued", "running") or found.preview_left_s is not None
        images = f"{found.made} image{'' if found.made == 1 else 's'}"
        yield DiskItem(
            project=slug,
            kind="dataset",
            name=found.name,
            title=found.title,
            holds=f"The set, its {images}, previews and builds",
            bytes=found.disk_bytes,
            updated_utc=found.updated_utc,
            busy=busy,
        )
    # not while a set is at work: its images are not yet known to be its own
    if listed.problems:
        return  # a set that cannot be read might be the one that uses them
    jobs = _jobs(runner, slug)
    unused = _unused_images(root, runner, slug, names)
    size = sum(folder_size(f) for f in unused)
    if size:
        yield DiskItem(
            project=slug,
            kind="cache",
            name=_CACHE_NAME,
            title="Unused images",
            holds="Images kept from removed or changed sets",
            bytes=size,
            busy=_dataset_at_work(jobs),
        )


def disk_use(workspace: Workspace, runner: JobRunner) -> DiskUse:
    """The runs, exports and data sets of every project, largest first."""
    found: list[DiskItem] = []
    cursor = None
    while True:
        page = workspace.list(limit=1000, cursor=cursor)
        for project in page.projects:
            slug = project.slug
            if slug is None:
                continue
            try:
                root = str(workspace.path(slug))
                found += _outputs(root, slug, _jobs(runner, slug))
                found += _sets(root, runner, slug)
            except OrssError:
                continue  # one broken project does not hide the others
        cursor = page.next_cursor
        if cursor is None:
            break
    found.sort(key=lambda i: (-i.bytes, i.project, i.kind, i.name))
    return DiskUse(
        items=tuple(found[:_MOST_ITEMS]),
        total_bytes=sum(i.bytes for i in found),
        free_bytes=_free(workspace.root),
        more=max(0, len(found) - _MOST_ITEMS),
    )


def _free(path: Path) -> int:
    import shutil

    return shutil.disk_usage(path).free


def _one_name(name: str) -> None:
    if not name or name in (".", "..") or name.startswith(".") or "/" in name or "\\" in name:
        raise InvalidArgumentError(f"{name[:80]!r} is not the name of an item; see disk use")


def _folder(root: str, relative: str, what: str) -> Path:
    folder = resolve_in_project(root, "outputs", relative)
    if not folder.is_dir():
        raise ProductNotFoundError(f"there is no {what} here to remove; see disk use")
    return folder


def delete_disk_item(
    workspace: Workspace, runner: JobRunner, slug: str, kind: str, name: str
) -> FreedDisk:
    """Remove one item of :func:`disk_use`. Documents and their history are never touched,
    except that removing a data set removes its document, as ``delete_dataset`` does.

    Raises:
        InvalidArgumentError: ``kind`` or ``name`` is not an item's.
        ProductNotFoundError, DocumentNotFoundError: there is no such item.
        ProjectBusyError: a job is writing it.
        UnsafePathError: it is, or is reached through, a link.
    """
    root = str(workspace.path(slug))
    if kind == "dataset":
        return FreedDisk(freed_bytes=delete_dataset(runner, root, slug, name).freed_bytes)
    if kind == "cache":
        if name != _CACHE_NAME:
            raise InvalidArgumentError(f"the only cache item is {_CACHE_NAME!r}")
        with project_sets_locked(root):
            if _dataset_at_work(_jobs(runner, slug)):
                raise ProjectBusyError("a set is being made or previewed; wait, then remove them")
            listed = list_datasets(runner, root, slug)
            if listed.problems:
                raise ProjectBusyError(
                    "a set cannot be read, so its images cannot be told apart: "
                    + listed.problems[0]
                )
            names = {s.name for s in listed.datasets}
            freed = 0
            for folder in _unused_images(root, runner, slug, names):
                target = resolve_in_project(root, "cache", f"datasets/{folder.name}")
                freed += folder_size(target)
                _os.remove_tree(target, ignore_errors=True)
        return FreedDisk(freed_bytes=freed)
    if kind not in ("run", "export"):
        raise InvalidArgumentError("kind must be run, export, dataset or cache")
    _one_name(name)
    jobs = _jobs(runner, slug)
    if kind == "export":
        if any(
            j.operation == _EXPORT_OPERATION and j.state in ACTIVE_STATES for j in jobs.values()
        ):
            raise ProjectBusyError("an export is being written; wait for it, then remove this")
        folder = _folder(root, f"{_EXPORTS}/{name}", "export")
        freed = folder_size(folder)
        _os.remove_tree(folder)
        return FreedDisk(freed_bytes=freed)
    job = jobs.get(name)
    if name == _EXPORTS or (job is not None and job.operation in _DATASET_OPERATIONS):
        raise InvalidArgumentError(f"{name[:80]!r} is not a run; see disk use")
    if job is not None and job.state in ACTIVE_STATES:
        raise ProjectBusyError("this run is still going; stop it, then remove it")
    folder = _folder(root, name, "run")
    freed = folder_size(folder)
    if job is not None:
        runner.delete(name)
    _os.remove_tree(folder)
    return FreedDisk(freed_bytes=freed)
