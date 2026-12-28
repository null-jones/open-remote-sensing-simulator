"""Run summary, geometry checks and the top-down plan: what a run will see, before rendering.

The MCP server, HTTP API, command line and Studio adapt these:

* :func:`check_run_file` and :func:`check_project_run` give a :class:`RunCheck` (summary,
  geometry report, document warnings, ``plan_png()``).
* :func:`check_geometry` checks a scene, with or without a sensor.
* :func:`summarise_run` describes a loaded run.
* :func:`run_effects` says what an edit of a document does to the runs that use it.
"""

from orss.services.geometry.advice import framing_line
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.effects import RunEffect, RunEffects, run_effects
from orss.services.geometry.models import GeometryProblem, GeometryReport, RunSummary
from orss.services.geometry.report import RunReport, report_run, run_report
from orss.services.geometry.run import (
    RunCheck,
    check_project_run,
    check_run,
    check_run_file,
    run_qualities,
    with_disk_warning,
)
from orss.services.geometry.summary import summarise_run
from orss.services.geometry.text import render_check

__all__ = [
    "GeometryProblem",
    "GeometryReport",
    "RunCheck",
    "RunEffect",
    "RunEffects",
    "RunReport",
    "RunSummary",
    "check_geometry",
    "check_project_run",
    "check_run",
    "check_run_file",
    "framing_line",
    "render_check",
    "report_run",
    "run_effects",
    "run_qualities",
    "run_report",
    "summarise_run",
    "with_disk_warning",
]
