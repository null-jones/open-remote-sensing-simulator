"""The live picture of a running ``render.run`` job: what it says and how it is read.

While the job runs, :mod:`orss.services.run.live` writes ``preview.png`` and its state into the
job's own directory (never into the output); :func:`job_preview` reads them. When the job has
succeeded the same call gives the product's ``quicklook.png``, so that a page can go from the
last live picture to the final one without a gap. The live files are removed when the job ends.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orss.errors import UnknownJobError
from orss.services.jobs import JobRunner, JobState, JobStatus
from orss.services.projects import open_project
from orss.services.run.picture import final_picture

__all__ = [
    "JobPreview",
    "LiveState",
    "NoiseEstimate",
    "PreviewStatus",
    "job_preview",
]

TileState = Literal["coarse", "finished"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NoiseEstimate(_Model):
    wavelength_nm: float
    relative_standard_error: float = Field(
        description="upper estimate of the standard error over the radiance: the median over "
        "each finished tile, averaged over the finished pixels"
    )


class LiveState(_Model):
    """What the live picture shows."""

    schema_version: Literal[0] = 0
    version: int = Field(description="counts the pictures of this job, from 1")
    stage: Literal["coarse", "rendering", "assembling"] = Field(
        description="coarse: no tile is finished yet; rendering: tiles are replacing the coarse "
        "picture; assembling: all tiles are finished and the product is being made"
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
        default=None, description="rough; None until the first tile is finished"
    )
    white: float = Field(description="apparent reflectance shown as white; may change")
    updated_utc: datetime


class PreviewStatus(_Model):
    """The answer to "what does this job look like?"."""

    job_id: str
    job_state: JobState
    picture: Literal["none", "live", "final"] = Field(
        description="none: no picture (not started, ended without success, a quick preview "
        "run, or the live preview is off); live: a picture of the running job; final: the "
        "finished product's quicklook"
    )
    live: LiveState | None = None


@dataclass(frozen=True)
class JobPreview:
    status: PreviewStatus
    png: bytes | None


def job_preview(
    runner: JobRunner,
    project_root: str | os.PathLike[str],
    slug: str,
    job_id: str,
) -> JobPreview:
    """The picture of job ``job_id`` of the project ``slug`` and what it shows.

    Raises:
        UnknownJobError: no such job in this project.
    """
    project_id = open_project(project_root).project_id
    job = _of_project(runner, slug, project_id, job_id)
    if job.operation != "render.run":
        return _nothing(job)
    if job.state in ("starting", "running"):
        files = runner.preview_files(job_id)
        if files is not None:
            text, png = files
            try:
                live = LiveState.model_validate_json(text)
            except ValidationError:  # damaged: as good as none
                return _nothing(job)
            status = PreviewStatus(job_id=job_id, job_state=job.state, picture="live", live=live)
            return JobPreview(status, png)
        # it may have ended between the two reads
        job = _of_project(runner, slug, project_id, job_id)
    if job.state == "succeeded" and job.output_path is not None:
        final = final_picture(project_root, job.output_path)
        if final is not None:
            status = PreviewStatus(job_id=job_id, job_state=job.state, picture="final")
            return JobPreview(status, final)
    return _nothing(job)


def _of_project(runner: JobRunner, slug: str, project_id: str, job_id: str) -> JobStatus:
    job = runner.status(job_id, log_lines=0)
    if job.project != slug or (job.project_id is not None and job.project_id != project_id):
        raise UnknownJobError(f"project {slug!r} has no job {job_id!r}")
    return job


def _nothing(job: JobStatus) -> JobPreview:
    return JobPreview(PreviewStatus(job_id=job.job_id, job_state=job.state, picture="none"), None)
