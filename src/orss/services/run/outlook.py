"""What a saved run of a project will take and record, asked before it is started: the time at
preview and at full quality, and the sensor's bands."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict

from orss.services.geometry import check_project_run
from orss.services.run.estimate import estimate_run, run_camera

__all__ = ["RunBand", "RunBands", "RunTimes", "TimeRange", "run_bands", "run_times"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TimeRange(_Model):
    """One quality of a run: the size of its picture, and the seconds a simulation is expected to
    take, on a quiet fast machine and on a busy one."""

    columns: int
    rows: int

    low_s: float
    typical_s: float
    """The one figure to show: the modelled time, between the two."""
    high_s: float


class RunTimes(_Model):
    preview: TimeRange
    full: TimeRange
    preview_gsd_m: float
    """A pixel on the ground straight down, m: a preview's are larger than the sensor's."""
    full_gsd_m: float


class RunBand(_Model):
    id: str
    center_nm: float
    fwhm_nm: float


class RunBands(_Model):
    bands: tuple[RunBand, ...]
    """Every band of the run's sensor, by increasing centre."""


def run_times(root: str | os.PathLike[str], run_name: str) -> RunTimes:
    """The run's estimated time, seconds, from its documents at their current revisions: the
    figures a submitted job states for itself (``estimate_run``; nothing is rendered and no
    material pack is loaded). Rough: the rates were measured on one eight-core machine.

    Raises:
        DocumentNotFoundError, SpecValidationError, RevisionConflictError: as
            :func:`~orss.services.geometry.check_project_run`.
    """
    bundle = check_project_run(root, run_name).bundle

    def at(preview: bool) -> TimeRange:
        estimate = estimate_run(bundle, preview=preview)
        return TimeRange(
            columns=estimate.columns,
            rows=estimate.rows,
            low_s=estimate.time_s,
            typical_s=estimate.typical_s,
            high_s=estimate.time_max_s,
        )

    return RunTimes(
        preview=at(True),
        full=at(False),
        preview_gsd_m=run_camera(bundle, True).nadir_gsd_m,
        full_gsd_m=run_camera(bundle, False).nadir_gsd_m,
    )


def run_bands(root: str | os.PathLike[str], run_name: str) -> RunBands:
    """Every band of the sensor the saved run uses; centre and full width at half maximum, nm.

    Raises:
        DocumentNotFoundError, SpecValidationError, RevisionConflictError: as
            :func:`~orss.services.geometry.check_project_run`.
    """
    table = check_project_run(root, run_name).bundle.sensor.band_table()
    return RunBands(
        bands=tuple(RunBand(id=b.id, center_nm=b.center_nm, fwhm_nm=b.fwhm_nm) for b in table)
    )
