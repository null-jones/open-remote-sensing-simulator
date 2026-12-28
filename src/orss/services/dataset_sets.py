"""The datasets of a project as sets a person makes: list them with their state, start one
from a kind or as a copy, and remove one (docs/development/design/studio-datasets.md).

A set is a dataset document and the builds of it. A client names a project and a set, never
a path.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss import _os
from orss.errors import (
    DatasetExistsError,
    DocumentNotFoundError,
    InvalidArgumentError,
    OrssError,
    ProjectBusyError,
    RevisionConflictError,
)
from orss.services.dataset_kinds import (
    FIRST_QUALITY,
    Quality,
    dataset_document,
    kind_of,
    quality_of,
)
from orss.services.dataset_timing import estimate_time, read_timings
from orss.services.dataset_view import (
    JOURNAL,
    BuildView,
    open_view,
    read_journal,
    time_left_s,
)
from orss.services.file_lock import held
from orss.services.jobs.models import ACTIVE_STATES, JobStatus
from orss.services.projects import (
    check_document_name,
    delete_document,
    get_document,
    list_documents,
    resolve_in_project,
    save_document,
)

if TYPE_CHECKING:
    from orss.factory.spec import DatasetSpec
    from orss.services.jobs import JobRunner

__all__ = [
    "DatasetList",
    "DatasetProblem",
    "DatasetSummary",
    "DeletedDataset",
    "cache_keys",
    "create_dataset",
    "dataset_jobs_of",
    "delete_dataset",
    "folder_size",
    "list_datasets",
    "project_sets_locked",
    "set_folders",
]

SetState = Literal["draft", "queued", "running", "paused", "failed", "ready"]
_COVER = 4
_AUTHOR = "datasets"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetProblem(_Model):
    """Why a set's build ended before every image was made."""

    cause: Literal["disk_full", "images_failed", "other"]
    detail: str = Field(description="One line: the most frequent cause, or what was said.")
    failed: int = 0


class DatasetSummary(_Model):
    """One set: what it is and where it stands."""

    name: str
    title: str
    kind: str
    count: int
    made: int
    job_id: str | None = None
    preview_job_id: str | None = None
    changed: bool = False
    preview_changed: bool = Field(
        default=False,
        description=(
            "The preview shows older choices: the document has changed since, in more than "
            "its number of images and its description."
        ),
    )
    state: SetState
    left_s: float | None = None
    bytes: int = 0
    disk_bytes: int = Field(
        default=0,
        description=(
            "What removing the set frees: its builds, previews and the images kept only for it."
        ),
    )
    cover: tuple[str, ...] = ()
    finishable: int = Field(
        default=0,
        description="The images a set finished now would have: those made from the first on.",
    )
    problem: DatasetProblem | None = None
    updated_utc: datetime
    quality: Quality | None = Field(
        default=None,
        description=(
            "Quick or full, by the samples of the build shown, else of the document; None for "
            "other numbers."
        ),
    )
    folder: str | None = Field(
        default=None, description="Where a finished set is on this computer."
    )
    preview_left_s: float | None = Field(
        default=None,
        description="About the seconds a preview at work still needs; None when none is.",
    )


class DatasetList(_Model):
    datasets: tuple[DatasetSummary, ...]
    problems: tuple[str, ...] = ()
    free_disk_bytes: int = Field(default=0, description="Free where the project lies.")


class DeletedDataset(_Model):
    freed_bytes: int


def _spec(root: str, name: str, revision: str | None = None) -> DatasetSpec:
    from orss.services.datasets import load_dataset

    return load_dataset(get_document(root, "dataset", name, revision).text, root)


def _title(name: str, spec: DatasetSpec) -> str:
    return spec.metadata.name or name.replace("-", " ").replace("_", " ").capitalize()


_PREVIEW = "dataset.preview"


def dataset_jobs_of(
    runner: JobRunner, slug: str, operation: str = "dataset.build"
) -> dict[str, list[JobStatus]]:
    """The builds (or with ``operation`` the previews) of each set, the newest first."""
    found: dict[str, list[JobStatus]] = {}
    cursor = None
    while True:
        page = runner.list_jobs(project=slug, limit=1000, cursor=cursor)
        for job in page.jobs:
            if job.operation != operation:
                continue
            for item in job.inputs:
                if item.kind == "dataset":
                    found.setdefault(item.name, []).append(job)
        cursor = page.next_cursor
        if cursor is None:
            return found


def _names(root: str) -> list[str]:
    names: list[str] = []
    cursor = None
    while True:
        page = list_documents(root, "dataset", limit=1000, cursor=cursor)
        names += [d.name for d in page.documents]
        cursor = page.next_cursor
        if cursor is None:
            return names


def folder_size(folder: Path) -> int:
    """The bytes of the files under ``folder``. Links are counted as links, never followed."""
    if _os.is_link_path(folder):
        return 0
    total = 0
    for base, _, files in os.walk(folder, followlinks=False):
        for name in files:
            try:
                total += (Path(base) / name).lstat().st_size
            except OSError:
                continue
    return total


@lru_cache(maxsize=200_000)
def _image_size(folder: str) -> int:
    """The bytes of a made image, which does not change."""
    return folder_size(Path(folder))


def _state(job: JobStatus, complete: bool) -> SetState:
    if job.state == "queued":
        return "queued"
    if job.state in ("starting", "running"):
        return "running"
    if job.state == "cancelled":
        return "paused"
    if job.state == "failed":
        # the computer was switched off, or the worker was killed: nothing is wrong to remove
        crashed = job.error is not None and job.error.code == "worker_crashed"
        return "paused" if crashed else "failed"
    return "ready" if complete else "failed"


_MOST_DETAIL = 120


def _stopped(folder: Path) -> tuple[str, str]:
    """Why a build that wrote its set stopped early, as its marker says: in words and as a
    code. Sets written before there was a code are told by their words."""
    from orss.services.datasets import STOPPED_DISK_FULL

    try:
        marker = json.loads((folder / "dataset.json").read_text("utf-8"))
        said = str(marker.get("stopped", ""))
        code = marker.get("stopped_code")
    except (OSError, ValueError, AttributeError):
        return "", ""
    if code is None and "disk was free" in said:
        code = STOPPED_DISK_FULL
    return said, str(code or "")


def _problem(job: JobStatus, view: BuildView) -> DatasetProblem:
    """What ended the failed build ``job``."""
    from orss.services.datasets import STOPPED_DISK_FULL

    failed = len(view.failed)
    stopped, code = _stopped(view.folder)
    said = job.error.message if job.error is not None else stopped
    if (job.error is not None and job.error.code == "disk_full") or code == STOPPED_DISK_FULL:
        cause: Literal["disk_full", "images_failed", "other"] = "disk_full"
    elif job.error is None and view.failed:
        cause = "images_failed"
        said = Counter(view.failed.values()).most_common(1)[0][0]
        said = re.sub(r"^[A-Za-z]*(Error|Exception): ", "", said)
    else:
        cause = "other"
    line = " ".join(said.split())
    if len(line) > _MOST_DETAIL:
        line = line[: _MOST_DETAIL - 1] + "…"
    return DatasetProblem(cause=cause, detail=line, failed=failed)


def _preview_of(runner: JobRunner, previews: list[JobStatus]) -> str | None:
    """The preview to show: a running one, else the newest with an image, else the newest."""
    for job in previews:
        if job.state in ACTIVE_STATES or open_view(runner, job.job_id).made:
            return job.job_id
    return previews[0].job_id if previews else None


def _preview_is_old(root: str, name: str, spec: DatasetSpec, job: JobStatus | None) -> bool:
    if job is None:
        return False
    pinned = next(i for i in job.inputs if i.kind == "dataset")
    shown = _spec(root, name, pinned.revision_id)
    skip = {"count", "metadata"}
    return shown.model_dump(exclude=skip) != spec.model_dump(exclude=skip)


def _preview_left(runner: JobRunner, root: str, name: str, job: JobStatus | None) -> float | None:
    """From the images it has timed, else from what images take on this computer."""
    from orss.services.dataset_jobs import preview_spec

    if job is None or job.state not in ACTIVE_STATES:
        return None
    view = open_view(runner, job.job_id)
    seconds = [
        float(line["seconds"])
        for line in view.own.values()
        if isinstance(line.get("seconds"), float | int)
    ]
    todo = view.count - len(view.made) - len(view.failed)
    if seconds:
        return todo * math.fsum(seconds) / len(seconds)
    pinned = next(i for i in job.inputs if i.kind == "dataset")
    spec = preview_spec(_spec(root, name, pinned.revision_id), view.count or 4)
    total = estimate_time(spec, range(spec.count), read_timings()).central_s
    started = job.started_utc
    elapsed = 0.0 if started is None else (datetime.now(UTC) - started).total_seconds()
    return max(0.0, total - elapsed)


def _scene_changed(root: str, job: JobStatus) -> bool:
    """Whether a site's scene has changed since the build of ``job`` was started."""
    for item in job.inputs:
        if item.kind == "scene":
            try:
                head = get_document(root, "scene", item.name).revision
                built = get_document(root, "scene", item.name, item.revision_id).revision
            except OrssError:
                return True  # deleted
            return built.content_hash != head.content_hash
    return False


def _summary(
    runner: JobRunner,
    root: str,
    name: str,
    jobs: list[JobStatus],
    previews: list[JobStatus] | None = None,
    everyones: dict[str, list[JobStatus]] | None = None,
) -> DatasetSummary:
    head = get_document(root, "dataset", name).revision
    spec = _spec(root, name)
    latest = jobs[0] if jobs else None
    view = open_view(runner, latest.job_id) if latest else None
    made = tuple(sorted(view.made)) if view else ()
    changed = False
    shown_spec = spec
    updated = head.timestamp_utc
    if latest is not None:
        pinned = next(i for i in latest.inputs if i.kind == "dataset")
        built = get_document(root, "dataset", name, pinned.revision_id).revision
        changed = built.content_hash != head.content_hash or _scene_changed(root, latest)
        shown_spec = _spec(root, name, pinned.revision_id)
        updated = max(updated, latest.finished_utc or latest.started_utc or latest.submitted_utc)
    state: SetState = "draft"
    size = 0
    if latest is not None and view is not None:
        state = _state(latest, view.finished and len(made) >= view.count)
        size = sum(_image_size(str(view.made[k])) for k in made)
        # finished early: the set has fewer images than its document asks for
        changed = changed or (state == "ready" and view.count != spec.count)
    disk = size
    if state not in ("queued", "running"):
        # a build at work has its folders changing under us: its images say enough
        disk = sum(
            folder_size(folder)
            for folder in set_folders(root, name, jobs, previews or [], everyones or {})
        )
    shown = _preview_of(runner, previews or [])
    preview = next((j for j in previews or [] if j.job_id == shown), None)
    return DatasetSummary(
        name=name,
        title=_title(name, spec),
        kind=kind_of(spec),
        count=view.count if view and view.count else spec.count,
        made=len(made),
        job_id=None if latest is None else latest.job_id,
        preview_job_id=shown,
        changed=changed,
        preview_changed=_preview_is_old(root, name, spec, preview),
        state=state,
        left_s=time_left_s(view) if view else None,
        bytes=size,
        disk_bytes=disk,
        cover=made[:_COVER],
        finishable=view.finishable if view else 0,
        problem=_problem(latest, view) if state == "failed" and latest and view else None,
        updated_utc=updated,
        quality=quality_of(shown_spec),
        folder=str(view.folder) if view and state == "ready" else None,
        preview_left_s=_preview_left(runner, root, name, preview),
    )


def list_datasets(runner: JobRunner, root: str, slug: str) -> DatasetList:
    """Every set of the project with its state, by name. A document that cannot be read is
    named in ``problems``."""
    jobs = dataset_jobs_of(runner, slug)
    previews = dataset_jobs_of(runner, slug, _PREVIEW)
    found: list[DatasetSummary] = []
    problems: list[str] = []
    for name in _names(root):
        try:
            found.append(_summary(runner, root, name, jobs.get(name, []), previews.get(name), jobs))
        except OrssError as exc:
            problems.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")
    return DatasetList(
        datasets=tuple(found),
        problems=tuple(problems),
        free_disk_bytes=shutil.disk_usage(root).free,
    )


@contextmanager
def project_sets_locked(root: str) -> Iterator[None]:
    """One change of the project's sets at a time: two requests never take the same name or
    seed, and no set is removed while a build of it is being asked for."""
    cache = resolve_in_project(root, "cache", "datasets")
    cache.mkdir(parents=True, exist_ok=True)

    def wait(_: str) -> None:
        return None

    with held(cache / ".sets.lock", wait):
        yield


def _next_seed(root: str, names: list[str]) -> int:
    seeds = set()
    for name in names:
        try:
            seeds.add(_spec(root, name).seed)
        except OrssError:
            continue
    highest = max(seeds, default=0)
    if highest < 2**63 - 1:
        return highest + 1
    return next(n for n in range(1, len(seeds) + 2) if n not in seeds)


def _free_name(base: str, names: list[str]) -> str:
    taken = set(names)
    if base not in taken:
        return base
    stem = re.sub(r"-[0-9]{1,6}$", "", base)[:56] or "set"
    return next(f"{stem}-{n}" for n in range(2, len(taken) + 3) if f"{stem}-{n}" not in taken)


def create_dataset(
    runner: JobRunner,
    root: str,
    slug: str,
    *,
    kind: str | None = None,
    copy_of: str | None = None,
    name: str | None = None,
    quality: Quality | None = None,
) -> DatasetSummary:
    """A new set of ``kind``, or a copy of the set ``copy_of`` that differs only in its name
    and its seed. Without ``name`` a free one is chosen; the seed is one above the highest of
    the project's sets, so that two sets never show the same images.

    Raises:
        InvalidArgumentError: not exactly one of ``kind`` and ``copy_of``.
        UnknownDatasetKindError, DocumentNotFoundError, DatasetExistsError,
        InvalidDocumentNameError.
    """
    if (kind is None) == (copy_of is None):
        raise InvalidArgumentError("give exactly one of kind and copy_of")
    if name is not None:
        check_document_name(name)
    with project_sets_locked(root):
        names = _names(root)
        if name is not None and name in names:
            raise DatasetExistsError(f"there is a dataset {name!r} already; choose another name")
        seed = _next_seed(root, names)
        content: dict[str, Any]
        if copy_of is not None:
            original = get_document(root, "dataset", copy_of).data
            assert isinstance(original, dict)  # noqa: S101 - a saved dataset is a mapping
            content = {**original, "seed": seed}
            base = copy_of
        else:
            assert kind is not None  # noqa: S101 - checked above
            content = dataset_document(kind, seed, quality=quality or FIRST_QUALITY).model_dump(
                mode="json"
            )
            base = kind
        chosen = name or _free_name(base, names)
        try:
            saved = save_document(root, "dataset", chosen, content, author=_AUTHOR)
        except RevisionConflictError:
            raise DatasetExistsError(f"there is a dataset {chosen!r} already") from None
        if not saved.valid:
            why = "; ".join(f"{i.path}: {i.message}" for i in saved.issues[:5])
            raise InvalidArgumentError(f"the dataset cannot be saved: {why}")
    return _summary(runner, root, chosen, [])


def delete_dataset(runner: JobRunner, root: str, slug: str, name: str) -> DeletedDataset:
    """Remove a set: its document and history, its builds with what they wrote, and the images
    kept for it that no other set of the project uses.

    Raises:
        DocumentNotFoundError: there is no such set.
        ProjectBusyError: a build of it is queued or running.
    """
    check_document_name(name)
    with project_sets_locked(root):
        jobs = dataset_jobs_of(runner, slug)
        if name not in _names(root):
            raise DocumentNotFoundError(f"there is no dataset {name!r} in this project")
        mine = jobs.get(name, [])
        previews = dataset_jobs_of(runner, slug, _PREVIEW).get(name, [])
        if any(job.state in ACTIVE_STATES for job in mine):
            raise ProjectBusyError(f"dataset {name!r} is being built; pause it, then remove it")
        if any(job.state in ACTIVE_STATES for job in previews):
            raise ProjectBusyError(
                f"dataset {name!r} is being previewed; wait or cancel it, then remove it"
            )
        folders = set_folders(root, name, mine, previews, jobs)
        freed = sum(folder_size(folder) for folder in folders)
        delete_document(root, "dataset", name)
        for job in (*mine, *previews):
            runner.delete(job.job_id)
        for folder in folders:
            _os.remove_tree(folder, ignore_errors=True)
    return DeletedDataset(freed_bytes=freed)


def set_folders(
    root: str,
    name: str,
    mine: list[JobStatus],
    previews: list[JobStatus],
    everyones: dict[str, list[JobStatus]],
) -> list[Path]:
    """The folders that are the set's alone: the outputs of its builds and previews, and the
    images kept for it that no other set of the project uses. Each is checked to lie in the
    project without passing a link."""
    keys = {key for job in mine for key in cache_keys(root, job)}
    for other, others in everyones.items():
        if other != name:
            keys -= {key for job in others for key in cache_keys(root, job)}
    wanted = [
        (job.area, job.job_id)
        for job in (*mine, *previews)
        if job.output_path is not None and job.area is not None
    ]
    wanted += [("cache", f"datasets/{key}") for key in sorted(keys)]
    found = []
    for area, relative in wanted:
        try:
            folder = resolve_in_project(root, area, relative)
        except OrssError:
            continue  # a link or a file where a folder was: not ours to touch
        if folder.is_dir():
            found.append(folder)
    return found


_KEY = re.compile(r"[0-9a-f]{32}")


def cache_keys(root: str, job: JobStatus) -> set[str]:
    """The cache folders a build used."""
    if job.output_path is None:
        return set()
    key = read_journal(Path(root) / job.output_path / JOURNAL).key
    if key is not None:
        return {key}
    try:  # a set made before builds kept a journal
        marker = json.loads(
            (Path(root) / job.output_path / "dataset" / "dataset.json").read_text("utf-8")
        )
        key = str(marker["cache_key"])
    except (OSError, ValueError, KeyError, TypeError):
        return set()
    return {key} if _KEY.fullmatch(key) else set()
