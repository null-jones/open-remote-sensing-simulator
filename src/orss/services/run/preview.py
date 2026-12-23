"""The live picture of a running ``render.run`` job: what it says and how it is read.

While the job runs, :mod:`orss.services.run.live` writes ``preview.png`` and its state into the
job's own directory (never into the output); :func:`job_preview` reads them. When the job has
succeeded the same call gives the product's ``quicklook.png``, so that a page can go from the
last live picture to the final one without a gap. The live files are removed when the job ends.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orss.errors import PreviewNotAvailableError, UnknownJobError
from orss.services.jobs import JobRunner, JobState, JobStatus
from orss.services.projects import open_project
from orss.services.run.output import PRODUCT_NAME
from orss.services.run.picture import job_picture, picture_identity

__all__ = [
    "JobPreview",
    "LiveState",
    "NoiseEstimate",
    "PictureSource",
    "PreviewStatus",
    "job_preview",
]

TileState = Literal["coarse", "finished"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NoiseEstimate(_Model):
    wavelength_nm: float
    relative_standard_error: float = Field(
        description="estimate of the standard error over the radiance: the root mean square "
        "over each finished tile, averaged over the finished pixels"
    )


class LiveState(_Model):
    """What the live picture shows."""

    schema_version: Literal[0] = 0
    version: int = Field(description="counts the pictures of this job, from 1")
    stage: Literal["coarse", "rendering", "finishing"] = Field(
        description="coarse: no tile is finished yet; rendering: tiles are replacing the coarse "
        "picture; finishing: all tiles are finished and the product is being made"
    )
    width: int = Field(description="of the picture, at most 1024 pixels a side")
    height: int
    image_width: int = Field(description="of the image being simulated")
    image_height: int
    tile_px: int = Field(description="side of a tile in pixels of the simulated image")
    tile_columns: int
    tile_rows: int
    tiles: tuple[TileState, ...] = Field(description="one per tile, row by row")
    tiles_done: int
    tiles_total: int
    samples_per_pixel: int = Field(description="of a finished tile")
    samples_done: int = Field(description="camera samples of finished tiles")
    samples_total: int
    preview_samples: int = Field(description="extra camera samples spent on the coarse picture")
    noise: NoiseEstimate | None = None
    seconds_left: float | None = Field(
        default=None,
        description="rough; None until a tenth of the tiles are finished, and while finishing",
    )
    white: float = Field(description="apparent reflectance shown as white; may change")
    updated_utc: datetime
    quick: bool = Field(default=False, description="the run is a quick (preview) one")
    without_blur: bool = Field(
        default=False,
        description="true: the sensor has a blur that the live picture does not show; the "
        "finished picture does, and is less sharp",
    )


class PreviewStatus(_Model):
    """The answer to "what does this job look like?"."""

    job_id: str
    job_state: JobState
    picture: Literal["none", "live", "final"] = Field(
        description="none: no picture (not started, ended without success, a run too small "
        "to show one, or the live preview is off); live: a picture of the running job; final: the "
        "finished product's quicklook"
    )
    live: LiveState | None = None
    product_id: str | None = Field(default=None, description="final: the finished product")
    message: str | None = Field(
        default=None, description="why there is no picture, where that would not be expected"
    )


@dataclass(frozen=True)
class PictureSource:
    """A job's picture, not yet made."""

    #: changes exactly when the picture does
    identity: str
    #: the PNG; for a finished job this decodes and reduces the whole quicklook
    render: Callable[[], bytes | None]
    #: whether ``render`` is that expensive
    heavy: bool


@dataclass(frozen=True)
class JobPreview:
    status: PreviewStatus
    picture: PictureSource | None


def job_preview(
    runner: JobRunner,
    project_root: str | os.PathLike[str],
    slug: str,
    job_id: str,
) -> JobPreview:
    """What job ``job_id`` of the project ``slug`` looks like. Cheap: the picture itself is
    made by :attr:`PictureSource.render`.

    Raises:
        UnknownJobError: no such job in this project.
    """
    project_id = open_project(project_root).project_id
    job = _of_project(runner, slug, project_id, job_id)
    if job.operation != "render.run":
        return _nothing(job)
    if job.state in ("starting", "running"):
        try:
            files = runner.preview_files(job_id)
        except PreviewNotAvailableError as exc:
            return _nothing(job, str(exc))
        if files is not None:
            text, png = files
            try:
                live = LiveState.model_validate_json(text)
            except ValidationError:
                return _nothing(job, "the live picture's state is damaged")
            status = PreviewStatus(job_id=job_id, job_state=job.state, picture="live", live=live)
            digest = hashlib.sha256(png).hexdigest()
            return JobPreview(status, PictureSource(digest, lambda: png, heavy=False))
        # it may have ended between the two reads
        job = _of_project(runner, slug, project_id, job_id)
    if job.state == "succeeded" and job.output_path is not None:
        identity = picture_identity(project_root, job.output_path)
        if identity is not None:
            render = partial(job_picture, project_root, job.output_path)
            product = f"{job.output_path.removeprefix('outputs/')}/{PRODUCT_NAME}"
            status = PreviewStatus(
                job_id=job_id,
                job_state=job.state,
                picture="final",
                product_id=product.replace("/", "~"),
            )
            return JobPreview(status, PictureSource(f"{job_id}:{identity}", render, heavy=True))
    return _nothing(job)


def _of_project(runner: JobRunner, slug: str, project_id: str, job_id: str) -> JobStatus:
    job = runner.status(job_id, log_lines=0)
    if job.project != slug or (job.project_id is not None and job.project_id != project_id):
        raise UnknownJobError(f"project {slug!r} has no job {job_id!r}")
    return job


def _nothing(job: JobStatus, message: str | None = None) -> JobPreview:
    status = PreviewStatus(job_id=job.job_id, job_state=job.state, picture="none", message=message)
    return JobPreview(status, None)
