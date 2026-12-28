"""Datasets of a project as jobs: plan, build (``dataset.build``), report and chip pictures.

A client names a project and a saved dataset document, never a path: the asset library and the
material pack come from the server's environment, the chip cache is the project's
``cache/datasets``, the output is the job's ``outputs`` directory. Every report is of bounded
size, whatever the number of chips (docs/development/design/dataset-adapters.md).
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from orss import _os
from orss.errors import (
    InvalidCursorError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    JobNotFinishedError,
    NothingMadeError,
    OrssError,
    ProductNotFoundError,
    ProjectBusyError,
)
from orss.services.dataset_forecast import (
    cached_forecast,
    data_needs,
    model_needs,
)
from orss.services.dataset_kinds import ClassForecast, Need, TimeEstimate
from orss.services.dataset_sets import dataset_jobs_of, project_sets_locked
from orss.services.dataset_timing import (
    CHIP_FIXED_S,
    CHIP_S_PER_PIXEL_SAMPLE,
    KIND_COST,
    Estimate,
    Timing,
    estimate_time,
    note_timing,
    read_timings,
    sensor_seconds,
)
from orss.services.dataset_view import (
    CHIP_ID,
    JOURNAL,
    BuildView,
    ClassCount,
    Journal,
    append_line,
    class_counts,
    journal_chain,
    open_view,
    read_journal,
    split_counts,
    time_left_s,
)
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import (
    ACTIVE_STATES,
    CostEstimate,
    JobInput,
    JobStatus,
    OperationSpec,
)
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner
from orss.services.projects import Workspace, get_document, resolve_in_project

if TYPE_CHECKING:
    from orss.factory.spec import DatasetSpec
    from orss.scene.recipes.assets import AssetLibrary
    from orss.services.datasets import Journal as ChipJournal
    from orss.services.datasets import Renderer

__all__ = [
    "DATASET_BUILD_SPEC",
    "BuildDatasetParameters",
    "BuildDatasetResult",
    "DatasetCheck",
    "DatasetReport",
    "ProjectDatasetPlan",
    "admit_build_dataset",
    "build_project_dataset",
    "check_job_dataset",
    "chip_picture_png",
    "chip_seconds",
    "contact_sheet_png",
    "dataset_report",
    "estimate_build_dataset",
    "plan_project_dataset",
    "preview_spec",
    "register_dataset_operation",
    "resume_dataset",
    "site_scene_input",
]

OPERATION = "dataset.build"
PREVIEW_OPERATION = "dataset.preview"
#: a build estimated longer than this needs confirm_long
CONFIRM_ABOVE_S = 24 * 3600
#: ... and so does one needing more than this share of the free disk
CONFIRM_DISK_SHARE = 0.5
_OUTPUT = "dataset"
_PREVIEW_SAMPLES = 16
_PREVIEW_CACHE = "cache"
#: scenes read by one request to find missing models; later scenes may name more
_REQUEST_SCENES = 200
_PAGE = 50
_IDS_PER_CAUSE = 10
_CAUSES = 5


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BuildDatasetParameters(BaseModel):
    """Parameters of ``dataset.build``."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(max_length=64, description="Name of a saved dataset document.")
    confirm_long: StrictBool = Field(
        default=False,
        description="The user agreed to a build estimated over 24 hours or needing more than "
        "half of the free disk. Ask them first.",
    )
    resume_of: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$",
        description="The build this one goes on from (set by resuming it).",
    )
    made_only: StrictBool = Field(
        default=False,
        description="Render nothing: finish the set with the images made so far, from the "
        "first on. Needs resume_of.",
    )


class PreviewParameters(_Model):
    """Parameters of ``dataset.preview``."""

    dataset: str = Field(min_length=1, max_length=64, description="A saved dataset document.")
    images: StrictInt = Field(
        default=4, ge=1, le=8, description="The first images of the set, at few samples."
    )


class PreviewResult(_Model):
    """What the preview made."""

    chips: int
    failed: int
    output: str


class BuildDatasetResult(_Model):
    """What the build wrote."""

    complete: bool
    for_release: bool
    chips: int
    reused: int
    failed: int
    output: str = Field(description="The dataset's folder inside the job's output directory.")


class MissingModel(_Model):
    """A published model the dataset's scenes name that has not been fetched."""

    id: str
    name: str
    fine: bool = Field(description="Its finer level is needed too.")
    download_bytes: int


class WaitsFor(_Model):
    project: str
    dataset: str
    job_id: str
    left_s: float | None = None


class ProjectDatasetPlan(_Model):
    """What a build would make and cost; nothing is rendered."""

    dataset: str
    chips: int
    splits: dict[str, int]
    recipes: dict[str, int]
    held_out_assets: tuple[str, ...]
    noise: tuple[str, ...] = Field(
        description="By recipe, whether the samples are likely to meet the noise rule."
    )
    warnings: tuple[str, ...] = Field(description="What is wrong with the server's inputs.")
    estimated_time_s: float
    estimated_disk_bytes: int
    free_disk_bytes: int
    fits_count: int = Field(
        default=0, description="About the most images of this document the free disk takes."
    )
    needs_confirm_long: bool
    next_step: str
    missing_models: tuple[MissingModel, ...] = Field(
        default=(),
        description="Published models to fetch before the build, which refuses without them.",
    )
    scenes_looked_at: int = Field(
        default=0,
        description="Scenes read to find missing models; below chips, later ones may need more.",
    )
    made: int = Field(default=0, description="Images of this document that are made already.")
    site: tuple[str, ...] = Field(
        default=(),
        description="For a dataset of one saved scene: blocks, placed objects and classes of "
        "each split.",
    )
    time: TimeEstimate | None = Field(
        default=None, description="The range of time to make the images that are left."
    )
    needs: tuple[Need, ...] = Field(
        default=(), description="What is missing to build the set as it should be."
    )
    waits_for: WaitsFor | None = Field(
        default=None, description="Another build that a build of this set would wait for."
    )
    classes: tuple[ClassForecast, ...] = Field(
        default=(), description="Expected objects and images per class, where asked for."
    )


class DatasetObjects(_Model):
    """What the images of a set are expected to hold, from its scenes drawn, not rendered."""

    drawn: int = Field(description="Scenes looked at; below the set's count they are scaled.")
    classes: tuple[ClassForecast, ...]


class SplitSummary(_Model):
    chips: int
    vehicles: int
    chips_without_vehicles: int


class FailureCause(_Model):
    cause: str
    count: int
    ids: tuple[str, ...]


class DatasetReport(_Model):
    """A summary of bounded size. The first four fields are the answer."""

    complete: bool
    for_release: bool
    why: str
    next_step: str
    warnings: tuple[str, ...] = ()
    job_id: str
    state: str
    dataset: str
    chips: int
    wanted: int
    failed: int
    splits: dict[str, SplitSummary] = {}
    class_share: dict[str, float] = {}
    failures: tuple[FailureCause, ...] = ()
    failed_checks: int = 0
    first_failed_checks: tuple[str, ...] = ()
    near_duplicates: int = 0
    noise_over_rule_chips: int = 0
    noise_unknown_chips: int = 0
    output: str | None = None
    chip_ids: tuple[str, ...] = ()
    next_cursor: str | None = None
    made: int = 0
    finishable: int = Field(
        default=0, description="The images that finishing the set now would keep."
    )
    left_s: float | None = None
    classes: tuple[ClassCount, ...] = ()


def chip_seconds(spec: DatasetSpec, recipe: str) -> float:
    """The estimated seconds to make one image of ``recipe``."""
    spp = spec.samples_of(recipe)
    model = KIND_COST.get(recipe, 1.0) * (
        CHIP_FIXED_S + CHIP_S_PER_PIXEL_SAMPLE * spec.sensor.chip_px**2 * spp
    )
    return float(model + sensor_seconds(spec))


def estimate_of_spec(spec: DatasetSpec) -> tuple[float, int, dict[str, int], dict[str, int]]:
    """Seconds by the model alone, bytes on disk, splits, recipes."""
    from orss.services.datasets import plan_dataset

    plan = plan_dataset(spec)
    seconds = math.fsum(
        count * chip_seconds(spec, recipe) for recipe, count in plan.recipes.items()
    )
    return seconds, 2 * plan.bytes, plan.splits, plan.recipes


def _site_args(
    root: str | Path, spec: DatasetSpec, inputs: Sequence[JobInput] = ()
) -> dict[str, Any]:
    """Where a site dataset's scene is in the project, and its text: the revision the job
    pinned, else the current one. Empty for another dataset."""
    if spec.recipe != "site":
        return {}
    from orss.services.dataset_site import project_scene_text

    pinned = next((i.revision_id for i in inputs if i.kind == "scene"), None)
    folder, text = project_scene_text(root, spec, pinned)
    return {"folder": folder, "scene_text": text}


def site_scene_input(root: str | Path, name: str) -> tuple[JobInput, ...]:
    """The pinned input of the scene that the site dataset ``name`` names, at its current
    revision; empty for another dataset, or one that names no saved scene."""
    try:
        spec = _document(str(root), name)
        if spec.site is None:
            return ()
        scene = spec.site.scene.removeprefix("scenes/").removesuffix(".yaml")
        head = get_document(str(root), "scene", scene).revision
    except OrssError:
        return ()  # the job says what is wrong
    return (JobInput(kind="scene", name=scene, revision_id=head.revision_id),)


def _made(root: str | Path, spec: DatasetSpec) -> set[str]:
    """The images of this document that a build started now would reuse."""
    from orss.services.recipes import asset_library

    return _made_in(
        Path(root) / "cache" / "datasets", spec, asset_library(None), **_site_args(root, spec)
    )


def _made_in(cache: Path, spec: DatasetSpec, library: AssetLibrary | None, **site: Any) -> set[str]:
    """The images of this document that ``cache`` holds for a build started now."""
    from orss.services.datasets import current_build_key

    key = current_build_key(spec, library, **site)
    if key is None:
        return set()
    folder = cache / key
    return {f"{i:05d}" for i in range(spec.count) if (folder / f"{i:05d}" / "chip.json").is_file()}


def _cost(root: str | Path, spec: DatasetSpec) -> tuple[Estimate, int, set[str]]:
    """``(time, bytes still to be written, images made)``: the figures of the plan and of the
    check when a build is submitted. The set holds every image; the cache only gains those
    not made yet."""
    from orss.services.datasets import plan_dataset

    made = _made(root, spec)
    missing = [i for i in range(spec.count) if f"{i:05d}" not in made]
    total = plan_dataset(spec).bytes
    disk = total + total * len(missing) // spec.count
    return estimate_time(spec, missing, read_timings()), disk, made


def forecast_build(
    spec: DatasetSpec, library: AssetLibrary | None, folder: Path | None = None
) -> tuple[Estimate, int]:
    """For a build outside a project (``orss dataset build``): the time of the images its
    default cache does not hold yet, and how many it holds."""
    from orss.services.datasets import default_cache

    site = {} if folder is None else {"folder": folder}
    made = _made_in(default_cache(), spec, library, **site)
    missing = [i for i in range(spec.count) if f"{i:05d}" not in made]
    return estimate_time(spec, missing, read_timings()), len(made)


def describe_build_time(time: Estimate, made: int, count: int) -> str:
    """One line for a person."""

    def said(seconds: float) -> str:
        if seconds < 5400:
            return f"{max(1, round(seconds / 60))} min"
        return f"{seconds / 3600:.1f} h"

    if made >= count:
        return f"nothing left to make: all {count} images are in the cache"
    low, high = said(time.low_s), said(time.high_s)
    length = f"about {low}" if low == high else f"{low} to {high}"
    basis = (
        "from images this computer has made"
        if time.measured_here
        else "a guess: not measured on this computer"
    )
    left = f"; {made} already made and left out" if made else ""
    return f"{length} to make {'the rest' if made else 'them'} ({basis}{left})"


def _document(root: str, name: str, revision: str | None = None) -> DatasetSpec:
    from orss.services.datasets import load_dataset

    return load_dataset(get_document(root, "dataset", name, revision).text, root)


def _pinned(inputs: Sequence[JobInput]) -> JobInput:
    for item in inputs:
        if item.kind == "dataset":
            return item
    raise InvalidJobRequestError("submit with the parameter dataset, which pins the document")


def estimate_build_dataset(
    parameters: BuildDatasetParameters,
    root: str | None = None,
    inputs: Sequence[JobInput] = (),
) -> CostEstimate:
    """Time and disk of a build. Chips already in the cache are not taken off."""
    if root is None or not inputs:
        return CostEstimate(
            time_s=3600.0,
            confidence="low",
            basis="order of magnitude only: no dataset is named here; a submitted job states "
            "its own estimate",
        )
    if parameters.made_only:
        return CostEstimate(time_s=60.0, confidence="low", basis="nothing is rendered")
    try:
        item = _pinned(inputs)
        spec = _document(root, item.name, item.revision_id)
        time, disk, _ = _cost(root, spec)
    except OrssError:
        # the job says what is wrong
        return CostEstimate(time_s=1.0, confidence="low", basis="the dataset cannot be read")
    return CostEstimate(
        time_s=time.central_s,
        disk_bytes=disk,
        confidence="low",
        basis="the images not made yet, timed on this computer where it has been",
    )


def _why_confirm(seconds: float, disk: int, free: int) -> str:
    reasons = []
    if seconds > CONFIRM_ABOVE_S:
        reasons.append(f"about {seconds / 3600:.0f} hours of rendering (over 24)")
    if disk > CONFIRM_DISK_SHARE * free:
        reasons.append(
            f"about {disk / 1e9:.1f} GB of disk with {free / 1e9:.1f} GB free (over half)"
        )
    return " and ".join(reasons)


#: of the free disk a set is planned to take at most
_FITS_SHARE = 0.9


def _fits(free: int, disk: int, count: int, made: int) -> int:
    """About how many images of this document the free disk takes: a set holds every image,
    the cache gains the new ones, so ``disk`` is for ``2 count - made`` images' worth."""
    each = disk / max(1, 2 * count - made)
    return int(_FITS_SHARE * free / (2 * each)) if each > 0 else 0


def _why_no_room(disk: int, free: int, fits: int) -> str:
    way = f"lower count to at most {fits}, or " if fits else ""
    return (
        f"this build needs about {disk / 1e9:.1f} GB of disk and {free / 1e9:.1f} GB is free: "
        f"{way}free space (remove old runs and sets under About, Disk use, or `orss disk`)"
    )


def admit_build_dataset(
    parameters: BuildDatasetParameters, estimate: CostEstimate | None, root: str | None
) -> None:
    """Refuse a build that will not fit on the disk, confirmed or not, and a very large one
    that nobody confirmed."""
    if root is None or estimate is None:
        return
    if estimate.time_s is None or estimate.disk_bytes is None:
        return  # the dataset cannot be read; the job says why
    free = shutil.disk_usage(root).free
    # A resumed build has its made images on disk already, which the figure does not take off,
    # so it is not held to it: if there is no room after all, the job stops and says so.
    if parameters.resume_of is None and estimate.disk_bytes > free:
        raise InvalidJobParametersError(
            _why_no_room(estimate.disk_bytes, free, 0),
            field_errors=[("count", "too many images for the free disk")],
        )
    if parameters.confirm_long:
        return
    why = _why_confirm(estimate.time_s, estimate.disk_bytes, free)
    if why:
        raise InvalidJobParametersError(
            f"this build needs {why}. Tell the user these figures; if they agree, submit again "
            "with confirm_long: true",
            field_errors=[("confirm_long", "needed for a build this large")],
        )


def count_dataset_objects(root: str, name: str) -> DatasetObjects:
    """The objects and images per class that the current revision of dataset ``name`` is
    expected to have. Takes seconds; kept per revision."""
    from orss.services.recipes import asset_library

    head = get_document(root, "dataset", name)
    library = asset_library(None)
    known = "" if library is None else " ".join(sorted(library.assets))
    drawn, classes = cached_forecast(head.revision.revision_id, head.text, known, str(root))
    return DatasetObjects(drawn=drawn, classes=classes)


def _made_before_change(
    runner: JobRunner, slug: str, name: str, spec: DatasetSpec, made: set[str]
) -> int:
    """How many images the last build of this document made that would now be made again,
    because the data or the code has changed."""
    from orss.services.dataset_sets import dataset_jobs_of
    from orss.services.dataset_view import open_view

    jobs = dataset_jobs_of(runner, slug).get(name)
    if not jobs:
        return 0
    view = open_view(runner, jobs[0].job_id)
    skip = {"count", "metadata"}
    if view.spec is None or view.spec.model_dump(exclude=skip) != spec.model_dump(exclude=skip):
        return 0
    return len({k for k in view.made if int(k) < spec.count} - made)


def _waits_for(runner: JobRunner, slug: str, name: str) -> WaitsFor | None:
    """The build ahead of a build of ``name``: the running one, else the first queued."""
    from orss.services.dataset_view import open_view, time_left_s

    listed = runner.list_jobs(states=list(ACTIVE_STATES), limit=1000).jobs
    ahead = sorted(
        (j for j in listed if j.operation == OPERATION),
        key=lambda j: (j.state == "queued", j.submitted_utc),
    )
    for job in ahead:
        item = next((i for i in job.inputs if i.kind == "dataset"), None)
        if item is None or job.project is None or (job.project, item.name) == (slug, name):
            continue
        try:
            left = time_left_s(open_view(runner, job.job_id))
        except OrssError:
            left = None
        return WaitsFor(project=job.project, dataset=item.name, job_id=job.job_id, left_s=left)
    return None


def plan_project_dataset(
    root: str,
    name: str,
    runner: JobRunner | None = None,
    slug: str | None = None,
    *,
    objects: bool = False,
) -> ProjectDatasetPlan:
    """What building the current revision of dataset ``name`` of the project would do.

    Args:
        root, name: the project's folder and the dataset.
        runner, slug: the jobs and the project's name, for what is made and timed already;
            without them the time is the model's.
        objects: also the expected objects per class, which takes some seconds more.
    """
    from orss.services.datasets import input_warnings, memory_shortage, plan_dataset
    from orss.services.recipes import asset_library

    spec = _document(root, name)
    library = asset_library(None)
    planned = plan_dataset(spec, library, scenes=_REQUEST_SCENES, **_site_args(root, spec))
    _, _, splits, recipes = estimate_of_spec(spec)
    time, disk, made = _cost(root, spec)
    again = (
        0 if runner is None or slug is None else _made_before_change(runner, slug, name, spec, made)
    )
    warnings = input_warnings() + planned.site_warnings
    if again:
        warnings += (f"the data changed, {again} images will be made again",)
    data = tuple(need for need, _ in data_needs())
    needed_model = model_needs(planned.missing_models)
    needs = data + (() if needed_model is None else (needed_model,))
    free = shutil.disk_usage(root).free
    confirm = bool(_why_confirm(time.central_s, disk, free))
    fits = _fits(free, disk, spec.count, len(made))
    if memory_shortage(spec):
        next_step = "this set does not fit this computer's memory; change it as the warning says"
    elif disk > free:
        next_step = _why_no_room(disk, free, fits)
    elif confirm:
        next_step = (
            "tell the user the time and disk, and if they agree start it with confirm_long: true"
        )
    else:
        next_step = "start the build"
    missing = tuple(
        MissingModel(id=m.id, name=m.name, fine=m.fine, download_bytes=m.download_bytes)
        for m in planned.missing_models
    )
    if missing:
        next_step = "fetch the missing models first; the build refuses without them"
    if any(need.required for need in data):
        next_step = "fetch the missing data first; the build refuses without it"
    return ProjectDatasetPlan(
        dataset=name,
        chips=spec.count,
        splits=splits,
        recipes=recipes,
        site=planned.site,
        held_out_assets=spec.held_out_assets,
        noise=planned.noise,
        missing_models=missing,
        scenes_looked_at=planned.scenes_looked_at,
        warnings=warnings,
        estimated_time_s=round(time.central_s),
        estimated_disk_bytes=disk,
        free_disk_bytes=free,
        fits_count=fits,
        needs_confirm_long=confirm,
        next_step=next_step,
        made=len(made),
        time=TimeEstimate(
            low_s=math.floor(time.low_s),
            high_s=math.ceil(time.high_s),
            measured_here=time.measured_here,
            basis=time.basis,
        ),
        needs=needs,
        waits_for=None if runner is None or slug is None else _waits_for(runner, slug, name),
        classes=count_dataset_objects(root, name).classes if objects else (),
    )


def _earlier(path: Path, item: JobInput) -> Journal:
    """The journal of the build that is being finished."""
    journal = read_journal(path)
    said = (journal.start.get("dataset"), journal.start.get("revision_id"))
    if journal.key is None or said != (item.name, item.revision_id):
        raise NothingMadeError(
            "the earlier build of this set left no record of its images; resume it instead"
        )
    return journal


def _journal_of(
    context: JobContext, item: JobInput, spec: DatasetSpec, *, preview: bool = False
) -> ChipJournal:
    """Writes the job's line per image, with what the set was, and notes what each image
    made took on this computer."""

    def journal(value: Mapping[str, Any]) -> None:
        if "start" in value:
            value = {
                "start": {**value["start"], "dataset": item.name, "revision_id": item.revision_id}
            }
        chip = value.get("chip", {})
        # a named sensor's images take longer for reasons the record does not hold: keeping
        # them would spoil the estimate of other sets
        timed = not spec.sensor.is_named()
        if timed and chip.get("state") == "made" and chip.get("seconds", 0) > 0:
            recipe = str(chip["recipe"])
            spp = spec.samples_of(recipe)
            note_timing(Timing(recipe, spec.sensor.chip_px, spp, chip["seconds"], preview))
        append_line(context.output_path(JOURNAL), value)

    return journal


def build_project_dataset(
    parameters: BuildDatasetParameters,
    context: JobContext,
    render: Renderer | None = None,
) -> BuildDatasetResult:
    """Build the pinned dataset into the job's output directory."""
    from orss.services.datasets import build_dataset, finish_dataset
    from orss.services.recipes import asset_library
    from orss.services.run import open_materials

    output = context.output_dir
    if output is None:
        raise InvalidJobRequestError("dataset.build needs a project")
    if parameters.made_only and parameters.resume_of is None:
        raise InvalidJobRequestError("made_only goes with resume_of")
    root = output.parent.parent
    item = _pinned(context.inputs)
    context.progress.report(0.0, "reading the dataset and the libraries")
    spec = _document(str(root), item.name, item.revision_id)
    cache = resolve_in_project(root, "cache", "datasets")
    cache.mkdir(parents=True, exist_ok=True)

    def progress(fraction: float, stage: str) -> None:
        context.check_output_dir()
        context.progress.report(fraction, stage)
        context.progress.log(stage)

    journal = _journal_of(context, item, spec)

    with _os.stay_awake():
        if parameters.made_only:
            assert parameters.resume_of is not None  # noqa: S101 - checked above
            earlier = _earlier(output.parent / parameters.resume_of / JOURNAL, item)
            progress(0.0, "finishing the set with the images made so far")
            report = finish_dataset(
                spec,
                context.output_path(_OUTPUT),
                cache / str(earlier.key),
                sources=earlier.start.get("sources", {}),
                warnings=tuple(earlier.start.get("warnings", ())),
                journal=journal,
                scene_sha256=str(earlier.start.get("scene_sha256", "")),
            )
        else:
            report = build_dataset(
                spec,
                context.output_path(_OUTPUT),
                library=asset_library(None),
                # without a pack in the environment each run finds its own
                pack=open_materials(None),
                cache=cache,
                render=render,
                progress=progress,
                check_cancelled=context.cancel.raise_if_cancelled,
                journal=journal,
                **_site_args(root, spec, context.inputs),
            )
    return BuildDatasetResult(
        complete=report.complete,
        for_release=report.for_release,
        chips=report.chips,
        reused=report.reused,
        failed=report.failed,
        output=_OUTPUT,
    )


def preview_spec(spec: DatasetSpec, images: int) -> DatasetSpec:
    """The set's first ``images`` images, at few samples; never more than the set's own."""
    few = {
        name: min(getattr(spec.samples_per_pixel, name), _PREVIEW_SAMPLES)
        for name in type(spec.samples_per_pixel).model_fields
    }
    update: dict[str, Any] = {
        "count": min(images, spec.count),
        "samples_per_pixel": spec.samples_per_pixel.model_copy(update=few),
    }
    if spec.site is not None:
        samples = min(spec.site.samples_per_pixel, _PREVIEW_SAMPLES)
        update["site"] = spec.site.model_copy(update={"samples_per_pixel": samples})
    return spec.model_copy(update=update)


def estimate_preview_dataset(
    parameters: PreviewParameters,
    root: str | None = None,
    inputs: Sequence[JobInput] = (),
) -> CostEstimate:
    """Time and disk of a preview."""
    basis = "images at 16 samples"
    if root is None or not inputs:
        return CostEstimate(time_s=120.0, confidence="low", basis=basis)
    try:
        item = _pinned(inputs)
        spec = preview_spec(_document(root, item.name, item.revision_id), parameters.images)
        seconds = estimate_time(spec, range(spec.count), read_timings()).central_s
        disk = estimate_of_spec(spec)[1]
    except OrssError:
        return CostEstimate(time_s=1.0, confidence="low", basis="the dataset cannot be read")
    return CostEstimate(time_s=seconds, disk_bytes=disk, confidence="low", basis=basis)


def _remove_earlier_previews(output: Path, dataset: str) -> None:
    """Remove the output folders of the earlier preview jobs of ``dataset``, as the job store
    lists them: nothing a file says is believed, and no link is followed. Only one preview runs
    at a time, so none of them is writing."""
    from orss.services.dataset_sets import dataset_jobs_of

    project = output.parent.parent
    runner = JobRunner.for_workspace(Workspace(project.parent))
    for job in dataset_jobs_of(runner, project.name, PREVIEW_OPERATION).get(dataset, []):
        folder = output.parent / job.job_id
        ours = folder != output and job.output_path == f"outputs/{job.job_id}"
        if ours and not _os.is_link_path(folder) and folder.is_dir():
            _os.remove_tree(folder, ignore_errors=True)


def preview_project_dataset(
    parameters: PreviewParameters,
    context: JobContext,
    render: Renderer | None = None,
) -> PreviewResult:
    """Render the first images of the pinned dataset into a folder of this job's own."""
    from orss.services.datasets import build_dataset
    from orss.services.recipes import asset_library
    from orss.services.run import open_materials

    output = context.output_dir
    if output is None:
        raise InvalidJobRequestError("dataset.preview needs a project")
    item = _pinned(context.inputs)
    spec = preview_spec(
        _document(str(output.parent.parent), item.name, item.revision_id), parameters.images
    )
    context.progress.report(0.0, "reading the dataset and the libraries")

    def progress(fraction: float, stage: str) -> None:
        context.check_output_dir()
        context.progress.report(fraction, stage)
        context.progress.log(stage)

    cache = context.output_path(_PREVIEW_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    with _os.stay_awake():
        report = build_dataset(
            spec,
            context.output_path(_OUTPUT),
            library=asset_library(None),
            pack=open_materials(None),
            cache=cache,
            render=render,
            progress=progress,
            check_cancelled=context.cancel.raise_if_cancelled,
            journal=_journal_of(context, item, spec, preview=True),
            **_site_args(output.parent.parent, spec, context.inputs),
        )
    _remove_earlier_previews(output, item.name)
    return PreviewResult(chips=report.chips, failed=report.failed, output=_OUTPUT)


DATASET_PREVIEW_SPEC = OperationSpec(
    name=PREVIEW_OPERATION,
    function="orss.services.dataset_jobs:preview_project_dataset",
    parameters="orss.services.dataset_jobs:PreviewParameters",
    result="orss.services.dataset_jobs:PreviewResult",
    estimator="orss.services.dataset_jobs:estimate_preview_dataset",
    description=(
        "Show a few images of a saved dataset (parameter dataset) before building it: the "
        "first ones, at 16 samples. A new preview replaces the one before."
    ),
    needs_dataset=True,
    one_at_a_time=True,
)


DATASET_BUILD_SPEC = OperationSpec(
    name=OPERATION,
    function="orss.services.dataset_jobs:build_project_dataset",
    parameters="orss.services.dataset_jobs:BuildDatasetParameters",
    result="orss.services.dataset_jobs:BuildDatasetResult",
    estimator="orss.services.dataset_jobs:estimate_build_dataset",
    admit="orss.services.dataset_jobs:admit_build_dataset",
    description=(
        "Build a dataset of labelled image chips from a saved dataset document (parameter "
        "dataset). Finished chips are kept in the project's cache, so a build that was "
        "cancelled or failed is submitted again and renders only what is missing. One build "
        "runs at a time."
    ),
    needs_dataset=True,
    one_at_a_time=True,
)


def resume_dataset(runner: JobRunner, job_id: str, *, made_only: bool = False) -> JobStatus:
    """Go on with the build ``job_id``, on the revision of the document it was given: a new job
    that renders only the images that are missing. With ``made_only`` it renders none and
    writes the set of the images made so far, from the first on.

    Raises:
        UnknownJobError, InvalidJobRequestError: no such dataset build.
        JobNotFinishedError: the build is still queued or running.
        ProjectBusyError: another build of the set is.
        NothingMadeError: ``made_only`` and the first image is not there.
    """
    status, _ = _job(runner, job_id)
    if status.operation != OPERATION:
        raise InvalidJobRequestError(f"job {job_id!r} is a preview; start a build")
    item = next((i for i in status.inputs if i.kind == "dataset"), None)
    details = runner.inspect(job_id, log_lines=0)
    if item is None or status.project is None or details.project_root is None:
        raise InvalidJobRequestError(f"job {job_id!r} cannot be resumed")
    if status.state in ACTIVE_STATES:
        raise JobNotFinishedError(f"job {job_id!r} is {status.state}; there is nothing to resume")
    root = details.project_root
    with project_sets_locked(root):
        if any(
            j.state in ACTIVE_STATES
            for j in dataset_jobs_of(runner, status.project).get(item.name, [])
        ):
            raise ProjectBusyError(f"dataset {item.name!r} is being built already")
        earlier = job_id
        # a build that was stopped before it started has no record: go on from the one before
        for journal in journal_chain(runner, Path(root), status):
            if journal.key is not None:
                break
            found = runner.parameters(earlier).get("resume_of")
            if not isinstance(found, str):
                break
            earlier = found
        if made_only and not open_view(runner, job_id).finishable:
            raise NothingMadeError(
                "no image of this set has been made, so there is nothing to finish"
            )
        return runner.submit(
            OPERATION,
            {
                "dataset": item.name,
                "resume_of": earlier,
                "made_only": made_only,
                "confirm_long": True,  # agreed to when the set was started
            },
            project=status.project,
            # a site's scene too, at the revision the set was started with
            inputs=[i for i in status.inputs if i.kind in ("dataset", "scene")],
        )


def register_dataset_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer the dataset operations in ``registry``; safe to call twice."""
    from orss.services.dataset_data import register_get_data_operation

    registry.register(DATASET_BUILD_SPEC, replace=True)
    registry.register(DATASET_PREVIEW_SPEC, replace=True)
    register_get_data_operation(registry)


# ---------------------------------------------------------------------- reading a build


def _job(runner: JobRunner, job_id: str) -> tuple[JobStatus, Path]:
    status = runner.status(job_id)
    if status.operation not in (OPERATION, PREVIEW_OPERATION):
        raise InvalidJobRequestError(f"job {job_id!r} is not a dataset build")
    output = runner.inspect(job_id).output_dir
    if output is None:
        raise InvalidJobRequestError(f"job {job_id!r} has no output directory")
    return status, Path(output) / _OUTPUT


def _finished(folder: Path) -> bool:
    return (folder / "dataset.json").is_file()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _samples_needed(folder: Path, ids: Sequence[str]) -> str:
    """The samples per pixel each kind of scene above the noise limit would need, from its own
    chips' measurements (noise falls with at least the square root of the samples)."""
    from orss.factory.checks import chip_noise
    from orss.factory.noise import HELD, NOISE_LIMIT

    need: dict[str, float] = {}
    for key in ids:
        chip = _json(folder / "chips" / key / "chip.json")
        noise = chip_noise(chip)
        for region, (ratio, _) in noise.ratios.items():
            if region in HELD[noise.recipe] and ratio > NOISE_LIMIT:
                wanted = chip["samples_per_pixel"] * (ratio / NOISE_LIMIT) ** 2
                need[noise.recipe] = max(need.get(noise.recipe, 0.0), wanted)
    return ", ".join(
        f"{recipe}: {min(4096, 2 ** math.ceil(math.log2(value)))}"
        for recipe, value in sorted(need.items())
    )


def _verdict(
    folder: Path, check: dict[str, Any], failures: int, ids: Sequence[str]
) -> tuple[str, str]:
    """Why the set is or is not for release, and the one thing to do next."""
    from orss.factory.assemble import noise_summary

    if not check["complete"]:
        stopped = check.get("stopped")
        return (
            f"incomplete: {failures} chips failed" + (f"; {stopped}" if stopped else ""),
            "free disk space and start the build again; finished chips are kept"
            if stopped and "disk" in stopped
            else "read failures, remove the cause and start the build again; finished chips "
            "are kept",
        )
    if check["fails"]:
        return (
            f"{len(check['fails'])} checks failed, so the set is not usable",
            "read first_failed_checks and change the dataset document (another seed, say)",
        )
    if check["release"]:
        why = noise_summary(check)
        why = why[:1].lower() + why[1:]
        needed = _samples_needed(folder, ids)
        advice = f" to about {needed}" if needed else ""
        return why, f"raise samples_per_pixel{advice} and build again"
    if check.get("warnings"):
        return (
            "every check passed, but every chip is limited: " + "; ".join(check["warnings"]),
            "fetch the measured sun and the gas table and build again",
        )
    return (
        "complete and every check passed",
        "use it; read README.md in the output folder first",
    )


def _unfinished(view: BuildView, start: int) -> DatasetReport:
    """The report of a build that has written no set (yet)."""
    status = view.status
    made = sorted(view.made)
    if status.state in ACTIVE_STATES:
        why = f"still {status.state}: {status.progress.stage or 'waiting'}"
        step = f"wait: watch job {status.job_id}"
    else:
        error = f": {status.error.message}" if status.error else ""
        why = f"the build {status.state}{error}"
        step = "resume it; finished chips are kept"
    causes: dict[str, list[str]] = {}
    for key, said in sorted(view.failed.items()):
        causes.setdefault(said[:200], []).append(key)
    counts = class_counts(view, made)
    chips: Counter[str] = Counter()
    empty: Counter[str] = Counter()
    vehicles: Counter[str] = Counter()
    for split, count, without, seen in split_counts(view, made):
        chips[split], empty[split], vehicles[split] = count, without, seen
    splits = {
        split: SplitSummary(
            chips=n,
            vehicles=vehicles[split],
            chips_without_vehicles=empty[split],
        )
        for split, n in sorted(chips.items())
    }
    total = math.fsum(c.area for c in counts) or 1.0
    return DatasetReport(
        complete=False,
        for_release=False,
        why=why[:600],
        next_step=step,
        chips=len(made),
        wanted=view.count,
        failed=len(view.failed),
        splits=splits,
        class_share={c.id: round(c.area / total, 4) for c in sorted(counts, key=lambda c: c.id)},
        failures=tuple(
            FailureCause(cause=c, count=len(v), ids=tuple(v[:_IDS_PER_CAUSE]))
            for c, v in sorted(causes.items(), key=lambda kv: -len(kv[1]))[:_CAUSES]
        ),
        chip_ids=tuple(made[start : start + _PAGE]),
        next_cursor=str(start + _PAGE) if start + _PAGE < len(made) else None,
        job_id=status.job_id,
        state=status.state,
        dataset=view.name,
        made=len(made),
        finishable=view.finishable,
        left_s=time_left_s(view),
        classes=counts,
    )


def dataset_report(runner: JobRunner, job_id: str, cursor: str | None = None) -> DatasetReport:
    """A summary of a ``dataset.build`` job at any moment, of the images it has so far;
    ``cursor`` pages the chip ids."""
    view = open_view(runner, job_id)
    status, folder = view.status, view.folder
    name, wanted = view.name, view.count
    if cursor is not None and not re.fullmatch(r"[0-9]{1,9}", cursor):
        raise InvalidCursorError("cursor must be the next_cursor of a previous report")
    start = 0 if cursor is None else int(cursor)
    if not view.finished:
        return _unfinished(view, start)
    check = _json(folder / "check.json")
    manifest = _lines(folder / "manifest.jsonl")
    ids = [line["id"] for line in manifest]
    failures = _lines(folder / "failures.jsonl")
    causes: dict[str, list[str]] = {}
    for failure in failures:
        causes.setdefault(str(failure.get("error", ""))[:200], []).append(
            f"{failure.get('scene', 0):05d}"
        )
    why, step = _verdict(folder, check, len(failures), ids)
    classes: Counter[str] = Counter()
    for numbers in check["splits"].values():
        for key, share in numbers["class_share"].items():
            classes[key] += share * numbers["chips"]
    total = sum(classes.values()) or 1.0
    return DatasetReport(
        complete=check["complete"],
        for_release=check["for_release"],
        why=why,
        next_step=step,
        warnings=tuple(_json(folder / "dataset.json").get("warnings", ())),
        chips=len(ids),
        failed=len(failures),
        splits={
            split: SplitSummary(
                chips=n["chips"],
                vehicles=n["vehicles"],
                chips_without_vehicles=n["chips_without_vehicles"],
            )
            for split, n in check["splits"].items()
        },
        class_share={k: round(v / total, 4) for k, v in sorted(classes.items())},
        failures=tuple(
            FailureCause(cause=c, count=len(v), ids=tuple(v[:_IDS_PER_CAUSE]))
            for c, v in sorted(causes.items(), key=lambda kv: -len(kv[1]))[:_CAUSES]
        ),
        failed_checks=len(check["fails"]),
        first_failed_checks=tuple(str(f)[:200] for f in check["fails"][:_IDS_PER_CAUSE]),
        near_duplicates=sum("are the same" in str(f) for f in check["fails"]),
        noise_over_rule_chips=check["noise"]["chips_above"],
        noise_unknown_chips=check["noise"]["chips_unknown"],
        output=f"{status.output_path}/{_OUTPUT}",
        chip_ids=tuple(ids[start : start + _PAGE]),
        next_cursor=str(start + _PAGE) if start + _PAGE < len(ids) else None,
        job_id=job_id,
        state=status.state,
        dataset=name,
        wanted=wanted,
        made=len(view.made),
        finishable=view.finishable,
        classes=class_counts(view, view.made),
    )


class DatasetCheck(_Model):
    """A finished set read again, every file of it (what ``orss dataset check`` does)."""

    complete: bool
    for_release: bool
    chips: int
    failed_checks: int
    first_failed_checks: tuple[str, ...]
    over_noise_rule: int = Field(description="Chips with noise above the release rule.")
    warnings: tuple[str, ...]


def check_job_dataset(runner: JobRunner, job_id: str) -> DatasetCheck:
    """Check the set a finished build wrote, writing nothing.

    Raises:
        UnknownJobError, InvalidJobRequestError: no such dataset build.
        ProductNotFoundError: the build has not finished.
        OrssError: the folder is no longer a dataset that can be read.
    """
    from orss.services.datasets import check_dataset

    view = open_view(runner, job_id)
    if not view.finished:
        raise ProductNotFoundError("the set is not finished yet: there is nothing to check")
    root = str(view.folder)
    report = check_dataset(view.folder)

    def said(lines: Sequence[object]) -> tuple[str, ...]:
        return tuple(str(line).replace(root, "<set>")[:200] for line in lines[:_IDS_PER_CAUSE])

    return DatasetCheck(
        complete=report["complete"],
        for_release=report["for_release"],
        chips=report["chips"],
        failed_checks=len(report["fails"]),
        first_failed_checks=said(report["fails"]),
        over_noise_rule=report["noise"]["chips_above"],
        warnings=said(report["warnings"]),
    )


def contact_sheet_png(runner: JobRunner, job_id: str) -> bytes:
    """Up to 40 chips of a finished build in one picture.

    Raises:
        ProductNotFoundError: the build has not finished, or made no chip.
    """
    _, folder = _job(runner, job_id)
    sheet = folder / "contact_sheet.png"
    if not _finished(folder) or not sheet.is_file():
        raise ProductNotFoundError(f"job {job_id!r} has no contact sheet (yet)")
    return sheet.read_bytes()


def chip_picture_png(runner: JobRunner, job_id: str, chip: str, scale: int = 2) -> bytes:
    """One chip with its vehicle boxes and masks, enlarged ``scale`` times.

    Raises:
        ProductNotFoundError: there is no such chip among those made.
    """
    from orss.factory.checks import read_json, read_png
    from orss.factory.chip import draw_overlay

    where = open_view(runner, job_id).made.get(chip) if CHIP_ID.fullmatch(chip) else None
    if where is None:
        raise ProductNotFoundError(
            f"job {job_id!r} has no chip {chip[:20]!r}; get_dataset_report lists the ids"
        )
    picture = draw_overlay(
        read_png(where / "rgb.png"),
        read_json(where / "annotations.json")["annotations"],
        read_png(where / "mask_instance.png"),
        scale=max(1, min(scale, 8)),
    )
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()
