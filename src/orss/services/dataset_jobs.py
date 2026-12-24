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
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from orss.errors import (
    InvalidCursorError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    OrssError,
    ProductNotFoundError,
)
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, JobInput, JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.projects import get_document, resolve_in_project

if TYPE_CHECKING:
    from orss.factory.spec import DatasetSpec
    from orss.services.datasets import Renderer
    from orss.services.jobs import JobRunner

__all__ = [
    "DATASET_BUILD_SPEC",
    "BuildDatasetParameters",
    "BuildDatasetResult",
    "DatasetReport",
    "ProjectDatasetPlan",
    "admit_build_dataset",
    "build_project_dataset",
    "chip_picture_png",
    "contact_sheet_png",
    "dataset_report",
    "estimate_build_dataset",
    "plan_project_dataset",
    "register_dataset_operation",
]

OPERATION = "dataset.build"
#: a build estimated longer than this needs confirm_long
CONFIRM_ABOVE_S = 24 * 3600
#: ... and so does one needing more than this share of the free disk
CONFIRM_DISK_SHARE = 0.5
# Measured on an 8-core Mac under load: 119 s for a 256 px chip at 64 samples, 25 s for 128 px
# at 16. Planning and loading is the fixed part, the render grows with pixels times samples.
_CHIP_FIXED_S = 19.0
_CHIP_S_PER_PIXEL_SAMPLE = 2.4e-5
_OUTPUT = "dataset"
_PAGE = 50
_IDS_PER_CAUSE = 10
_CAUSES = 5
_CHIP_ID = re.compile(r"[0-9]{5,6}")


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


def _estimate_of(spec: DatasetSpec) -> tuple[float, int, dict[str, int], dict[str, int]]:
    """Seconds, bytes on disk (chips in the cache and copied into the dataset), splits, recipes."""
    from orss.services.datasets import plan_dataset

    plan = plan_dataset(spec)
    pixels = spec.sensor.chip_px**2
    seconds = math.fsum(
        count
        * (
            _CHIP_FIXED_S
            + _CHIP_S_PER_PIXEL_SAMPLE * pixels * getattr(spec.samples_per_pixel, recipe)
        )
        for recipe, count in plan.recipes.items()
    )
    return seconds, 2 * plan.bytes, plan.splits, plan.recipes


def build_time_s(spec: DatasetSpec) -> tuple[float, float]:
    """The least and the most seconds a build of ``spec`` is expected to take, not counting
    chips already in a cache. Today the estimate is one figure, so both are the same."""
    seconds = _estimate_of(spec)[0]
    return seconds, seconds


def describe_build_time(low_s: float, high_s: float) -> str:
    """One line for a person."""

    def said(seconds: float) -> str:
        if seconds < 5400:
            return f"{max(1, round(seconds / 60))} min"
        return f"{seconds / 3600:.1f} h"

    low, high = said(low_s), said(high_s)
    length = f"about {low}" if low == high else f"{low} to {high}"
    return f"{length} to make them (a rough figure, from a busy 8-core Mac)"


def _document(root: str, name: str, revision: str | None = None) -> DatasetSpec:
    from orss.services.datasets import load_dataset

    return load_dataset(get_document(root, "dataset", name, revision).text)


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
    try:
        item = _pinned(inputs)
        seconds, disk, _, _ = _estimate_of(_document(root, item.name, item.revision_id))
    except OrssError:
        # the job says what is wrong
        return CostEstimate(time_s=1.0, confidence="low", basis="the dataset cannot be read")
    return CostEstimate(
        time_s=seconds,
        disk_bytes=disk,
        confidence="low",
        basis="chips x measured time per chip on a loaded 8-core Mac, not counting cached chips",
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


def admit_build_dataset(
    parameters: BuildDatasetParameters, estimate: CostEstimate | None, root: str | None
) -> None:
    """Refuse a very large build that nobody confirmed."""
    if parameters.confirm_long or root is None or estimate is None:
        return
    if estimate.time_s is None or estimate.disk_bytes is None:
        return  # the dataset cannot be read; the job says why
    why = _why_confirm(estimate.time_s, estimate.disk_bytes, shutil.disk_usage(root).free)
    if why:
        raise InvalidJobParametersError(
            f"this build needs {why}. Tell the user these figures; if they agree, submit again "
            "with confirm_long: true",
            field_errors=[("confirm_long", "needed for a build this large")],
        )


def plan_project_dataset(root: str, name: str) -> ProjectDatasetPlan:
    """What building the current revision of dataset ``name`` of the project would do."""
    from orss.services.datasets import input_warnings, plan_dataset
    from orss.services.recipes import asset_library

    spec = _document(root, name)
    library = asset_library(None)
    planned = plan_dataset(spec, library)
    seconds, disk, splits, recipes = _estimate_of(spec)
    free = shutil.disk_usage(root).free
    confirm = bool(_why_confirm(seconds, disk, free))
    if disk > free:
        next_step = "free disk space or lower count: this build does not fit"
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
    return ProjectDatasetPlan(
        dataset=name,
        chips=spec.count,
        splits=splits,
        recipes=recipes,
        held_out_assets=spec.held_out_assets,
        noise=planned.noise,
        missing_models=missing,
        scenes_looked_at=planned.scenes_looked_at,
        warnings=input_warnings(),
        estimated_time_s=round(seconds),
        estimated_disk_bytes=disk,
        free_disk_bytes=free,
        needs_confirm_long=confirm,
        next_step=next_step,
    )


def build_project_dataset(
    parameters: BuildDatasetParameters,
    context: JobContext,
    render: Renderer | None = None,
) -> BuildDatasetResult:
    """Build the pinned dataset into the job's output directory."""
    from orss.services.datasets import build_dataset
    from orss.services.recipes import asset_library
    from orss.services.run import open_materials

    output = context.output_dir
    if output is None:
        raise InvalidJobRequestError("dataset.build needs a project")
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
    )
    return BuildDatasetResult(
        complete=report.complete,
        for_release=report.for_release,
        chips=report.chips,
        reused=report.reused,
        failed=report.failed,
        output=_OUTPUT,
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
        "cancelled or failed is submitted again and renders only what is missing."
    ),
    needs_dataset=True,
)


def register_dataset_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``dataset.build`` in ``registry``; safe to call twice."""
    registry.register(DATASET_BUILD_SPEC, replace=True)


# ---------------------------------------------------------------------- reading a build


def _job(runner: JobRunner, job_id: str) -> tuple[JobStatus, Path]:
    status = runner.status(job_id)
    if status.operation != OPERATION:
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


def dataset_report(runner: JobRunner, job_id: str, cursor: str | None = None) -> DatasetReport:
    """A summary of a ``dataset.build`` job at any moment; ``cursor`` pages the chip ids."""
    status, folder = _job(runner, job_id)
    item = next((i for i in status.inputs if i.kind == "dataset"), None)
    name = item.name if item else ""
    wanted = 0
    if item and status.project:
        root = str(runner.inspect(job_id).project_root)
        try:
            wanted = _document(root, item.name, item.revision_id).count
        except OrssError:
            wanted = 0
    if not _finished(folder):
        if status.state in ("queued", "starting", "running"):
            done = round(status.progress.fraction * wanted)
            why = f"still {status.state}: {status.progress.stage or 'waiting'}"
            step = f"wait: watch job {job_id}"
        else:
            done = 0
            error = f": {status.error.message}" if status.error else ""
            why = f"the build {status.state}{error}"
            step = "start the build again; finished chips are kept"
        return DatasetReport(
            complete=False,
            for_release=False,
            why=why[:600],
            next_step=step,
            chips=done,
            failed=0,
            job_id=job_id,
            state=status.state,
            dataset=name,
            wanted=wanted,
        )
    check = _json(folder / "check.json")
    manifest = _lines(folder / "manifest.jsonl")
    ids = [line["id"] for line in manifest]
    failures = _lines(folder / "failures.jsonl")
    causes: dict[str, list[str]] = {}
    for failure in failures:
        causes.setdefault(str(failure.get("error", ""))[:200], []).append(
            f"{failure.get('scene', 0):05d}"
        )
    if cursor is not None and not re.fullmatch(r"[0-9]{1,9}", cursor):
        raise InvalidCursorError("cursor must be the next_cursor of a previous report")
    start = 0 if cursor is None else int(cursor)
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
        ProductNotFoundError: there is no such chip in the finished build.
    """
    from orss.factory.checks import read_json, read_png
    from orss.factory.chip import draw_overlay

    _, folder = _job(runner, job_id)
    where = folder / "chips" / chip
    if not (_CHIP_ID.fullmatch(chip) and _finished(folder) and where.is_dir()):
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
