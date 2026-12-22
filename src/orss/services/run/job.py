"""``render.run``: a simulation as a job, with progress by tile and cancellation between tiles.

Submit it for a project's run, which pins the document revisions::

    register_run_operation()
    runner.submit("render.run", {"preview": True}, project=slug, run_name="car_park")

or, outside a project (library use), after ``register_run_operation(run_files=True)``, with
``run_path`` and an ``output_dir``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import OrssError, RunRequestError
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry

if TYPE_CHECKING:
    from orss.services.run.plan import RunPlan

__all__ = [
    "RENDER_RUN_SPEC",
    "RenderRunFileParameters",
    "RenderRunParameters",
    "RenderRunResult",
    "estimate_render_run",
    "register_run_operation",
    "render_run",
]

_MAX_RESULT_WARNINGS = 50

#: Calibrated on the example runs on a eight-core Mac (Embree), 2026-12: seconds for the
#: atmosphere tables and for building a scene, pixel samples rendered per second, and pixel
#: by spectral-grid points assembled per second. The car park demo (1280 x 960, 64 samples,
#: about 440 grid points) took 3 s, 112 s and 24 s.
_ATMOSPHERE_S = 4.0
_BUILD_S = 2.5
_SAMPLES_PER_S = 7.0e5
_ASSEMBLY_POINTS_PER_S = 2.0e7
#: Layered surfaces: surface hits per camera sample, and how much faster than one core the
#: tracing threads evaluate them together.
_HITS_PER_SAMPLE = 1.5
_SURFACE_THREADS = 2.0
#: Rays per pixel of the surface-reflectance truth, which also evaluates the surfaces.
_TRUTH_RAYS = 64


class RenderRunParameters(BaseModel):
    """Parameters of ``render.run``."""

    model_config = ConfigDict(extra="forbid")

    preview: bool = Field(
        default=False, description="quick low-quality version, at most 320 pixels a side"
    )


class RenderRunFileParameters(RenderRunParameters):
    """Parameters of ``render.run`` where jobs may name a run file (library use only)."""

    run_path: str | None = Field(
        default=None,
        description="run document file; only for jobs without a project (in a project, submit "
        "with run_name instead)",
    )


class RenderRunResult(BaseModel):
    """What the job wrote into its output directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    product: str
    quicklook: str
    summary: str
    layers: tuple[str, ...]
    rows: int
    columns: int
    bands: int
    preview: bool
    warnings: tuple[str, ...]
    warning_count: int
    key_warnings: tuple[str, ...] = ()


def _in_project(directory: Path) -> bool:
    from orss.services.projects import open_project

    try:
        open_project(directory.parent.parent)
    except OrssError:
        return False
    return True


def render_run(parameters: RenderRunParameters, context: JobContext) -> RenderRunResult:
    """Simulate the pinned run (or ``run_path``) into the job's output directory."""
    from orss.services.run.api import run_simulation
    from orss.services.run.materials import needs_pack
    from orss.services.run.pipeline import SUMMARY_NAME
    from orss.services.run.plan import load_run, open_materials
    from orss.services.run.project import load_project_bundle

    run_path = getattr(parameters, "run_path", None)
    output = context.output_dir
    if output is None:
        raise RunRequestError("render.run needs an output directory")
    context.progress.report(0.0, "reading the documents")
    if context.inputs:
        if run_path is not None:
            raise RunRequestError("give run_name or run_path, not both")
        bundle, base = load_project_bundle(output.parent.parent, context.inputs)
        surroundings = bundle.run.surroundings
        source = None if surroundings is None else surroundings.reflectance
        pack = open_materials(None) if needs_pack(bundle.expanded_scene, source) else None
    else:
        if run_path is None:
            raise RunRequestError("submit with run_name, which pins the run's documents")
        if _in_project(output):
            raise RunRequestError("a project's job takes its run by run_name, not by a file path")
        bundle, pack = load_run(run_path)
        base = Path(run_path).parent

    def progress(fraction: float, stage: str) -> None:
        context.check_output_dir()
        context.progress.report(fraction, stage)

    report = run_simulation(
        bundle,
        base,
        output,
        pack=pack,
        preview=parameters.preview,
        into_existing=True,
        progress=progress,
        check_cancelled=context.cancel.raise_if_cancelled,
    )
    for warning in report.warnings:
        context.progress.log(warning)
    return RenderRunResult(
        product=report.product,
        quicklook=report.quicklook,
        summary=SUMMARY_NAME,
        layers=report.layers,
        rows=report.rows,
        columns=report.columns,
        bands=report.bands,
        preview=report.preview,
        warnings=report.warnings[:_MAX_RESULT_WARNINGS],
        warning_count=len(report.warnings),
        key_warnings=report.notes,
    )


def estimate_render_run(parameters: RenderRunParameters) -> CostEstimate:
    """Time and disk of a run.

    With ``run_path``, from the resolved plan: the atmosphere and scene, then the pixel samples
    to render and the pixel spectra to assemble, at rates measured on the examples (low
    confidence: it depends on the scene and the machine). A project job's parameters do not say
    which run it is, so only that is stated.
    """
    run_path = getattr(parameters, "run_path", None)
    if run_path is None:
        return CostEstimate(
            time_s=60.0 if parameters.preview else 600.0,
            confidence="low",
            basis="order of magnitude only: the parameters do not say which run it is",
        )
    from orss.services.run.pipeline import disk_bytes
    from orss.services.run.plan import load_run, plan_run

    try:
        bundle, pack = load_run(run_path)
        base = Path(run_path).parent
        plan = plan_run(bundle, base, pack=pack, preview=parameters.preview)
    except (OrssError, OSError):
        # The job itself reports what is wrong; an estimator that raised would stop the submit.
        return CostEstimate(
            time_s=1.0, confidence="low", basis="the run cannot be resolved; the job will say why"
        )
    pixels = plan.camera.rows * plan.camera.columns
    seconds = (
        _ATMOSPHERE_S
        + _BUILD_S
        + pixels * plan.samples_per_pixel / _SAMPLES_PER_S
        + pixels * plan.grid.size / _ASSEMBLY_POINTS_PER_S
    )
    surface_s = _surface_seconds(plan)
    seconds += surface_s
    layered = f", {surface_s:.0f} s of it evaluating layered surfaces" if surface_s else ""
    return CostEstimate(
        time_s=seconds,
        disk_bytes=disk_bytes(plan),
        confidence="low",
        basis=f"{plan.camera.columns} x {plan.camera.rows} pixels at "
        f"{plan.samples_per_pixel} samples and {plan.grid.size} grid points{layered}, at rates "
        "measured "
        "on an eight-core machine; disk is the peak while running",
    )


def _surface_seconds(plan: RunPlan) -> float:
    """Time to evaluate layered surfaces at the hits, as if every hit met the dearest one."""
    if plan.scene.layered is None:
        return 0.0
    from orss.scene.spec.surface_checks import estimate_seconds_per_million, surfaces_of

    scene = plan.bundle.expanded_scene
    per_million = max((estimate_seconds_per_million(s) for _, s in surfaces_of(scene)), default=0.0)
    per_pixel = plan.samples_per_pixel * _HITS_PER_SAMPLE
    if "surface_reflectance" in plan.bundle.run.outputs:
        per_pixel += _TRUTH_RAYS
    hits = plan.camera.rows * plan.camera.columns * per_pixel
    return hits * per_million / 1e6 / _SURFACE_THREADS


RENDER_RUN_SPEC = OperationSpec(
    name="render.run",
    function="orss.services.run.job:render_run",
    parameters="orss.services.run.job:RenderRunParameters",
    result="orss.services.run.job:RenderRunResult",
    estimator="orss.services.run.job:estimate_render_run",
    description=(
        "Simulate a run: at-sensor spectral cube, true-colour picture and labels. Submit with "
        "run_name; preview gives a quick low-quality version."
    ),
)


def register_run_operation(
    registry: OperationRegistry = DEFAULT_REGISTRY, *, run_files: bool = False
) -> None:
    """Offer ``render.run`` in ``registry`` (the runner's default); safe to call twice.

    Args:
        registry: where to register.
        run_files: also accept a ``run_path`` parameter. Leave it off wherever parameters come
            from a client: the job and its estimate would read any file they name.
    """
    spec = RENDER_RUN_SPEC
    if run_files:
        spec = spec.model_copy(
            update={"parameters": "orss.services.run.job:RenderRunFileParameters"}
        )
    registry.register(spec, replace=True)
