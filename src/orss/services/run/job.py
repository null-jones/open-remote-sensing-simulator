"""``render.run``: a simulation as a job, with progress by tile and cancellation between tiles.

Submit it for a project's run, which pins the document revisions::

    register_run_operation()
    runner.submit("render.run", {"preview": True}, project=slug, run_name="car_park")

or, outside a project (library use), after ``register_run_operation(run_files=True)``, with
``run_path`` and an ``output_dir``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import OrssError, RunRequestError, SpecValidationError
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, JobInput, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry

if TYPE_CHECKING:
    from orss.scene.spec.models import SceneSpec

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


class RenderRunParameters(BaseModel):
    """Parameters of ``render.run``."""

    model_config = ConfigDict(extra="forbid")

    preview: bool = Field(
        default=False,
        description="A preview is a quick, coarse version of the whole run, at most 320 pixels "
        "a side.",
    )
    live_preview: bool = Field(
        default=True,
        description="While a run works, publish pictures of it. The product is the same with or "
        "without.",
    )


class RenderRunFileParameters(RenderRunParameters):
    """Parameters of ``render.run`` where jobs may name a run file (library use only)."""

    run_path: str | None = Field(
        default=None,
        description="run document file; only for jobs without a project (in a project, submit "
        "with run_name instead)",
    )


class KeyCaveat(BaseModel):
    """One thing that limits the picture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["note", "caution"]
    text: str
    plain: str = ""
    """``text`` in everyday words, for a viewer; empty where ``text`` already is."""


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
    key_caveats: tuple[KeyCaveat, ...] = ()
    """``key_warnings`` with a code and a severity each, for a viewer."""


#: What building the material library takes on a quiet machine, s: its share of the progress bar
#: is its share of this and the run's modelled time, at most :data:`_LIBRARY_SHARE_MAX`; none
#: when it is cached.
_LIBRARY_S = 10.0
_LIBRARY_SHARE_MAX = 0.6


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
    from orss.services.run.estimate import estimate_run
    from orss.services.run.materials import needs_pack
    from orss.services.run.output import SUMMARY_NAME
    from orss.services.run.pipeline import check_resources
    from orss.services.run.plan import load_run, open_materials
    from orss.services.run.product import require_product
    from orss.services.run.project import load_project_bundle
    from orss.services.specs.crosscheck import load_run_bundle

    run_path = getattr(parameters, "run_path", None)
    output = context.output_dir
    if output is None:
        raise RunRequestError("render.run needs an output directory")
    context.progress.report(0.0, "reading the documents")
    said: list[str] = []
    reached = 0.0
    library_share = 0.0

    def report(fraction: float, stage: str) -> None:
        nonlocal reached
        reached = max(reached, fraction)  # the bar never runs backwards
        context.progress.report(reached, stage)

    def library(share: float | None) -> None:
        stage = "Building the material library (only the first time)"
        if share is not None:
            stage += f": {share:.0%}"
        if not said or said[-1] != stage:
            said.append(stage)
            report(library_share * (share or 0.0), stage)

    if context.inputs:
        if run_path is not None:
            raise RunRequestError("give run_name or run_path, not both")
        bundle, base = load_project_bundle(output.parent.parent, context.inputs)
        # before the pack, which can take a minute to load
        require_product(bundle, preview=parameters.preview)
        scene_dir = base / bundle.run.scene.path.rpartition("/")[0]
        _require_models(bundle.scene, scene_dir)
        estimate = estimate_run(
            bundle, preview=parameters.preview, scene_dir=scene_dir, restarts=True
        )
        check_resources(estimate, output)
        library_share = min(_LIBRARY_S / (_LIBRARY_S + estimate.time_s), _LIBRARY_SHARE_MAX)
        surroundings = bundle.run.surroundings
        source = None if surroundings is None else surroundings.reflectance
        pack = None
        if needs_pack(bundle.expanded_scene, source):
            pack = open_materials(
                None, progress=library, check_cancelled=context.cancel.raise_if_cancelled
            )
    else:
        if run_path is None:
            raise RunRequestError("submit with run_name, which pins the run's documents")
        if _in_project(output):
            raise RunRequestError("a project's job takes its run by run_name, not by a file path")
        base = Path(run_path).parent
        documents = load_run_bundle(Path(run_path))
        scene_dir = base / documents.run.scene.path.rpartition("/")[0]
        _require_models(documents.scene, scene_dir)
        estimate = estimate_run(
            documents, preview=parameters.preview, scene_dir=scene_dir, restarts=True
        )
        check_resources(estimate, output)
        bundle, pack = load_run(run_path)

    built = library_share if said else 0.0  # the bar does not go back after a build

    def progress(fraction: float, stage: str) -> None:
        context.check_output_dir()
        report(built + (1.0 - built) * fraction, stage)

    made = run_simulation(
        bundle,
        base,
        output,
        pack=pack,
        preview=parameters.preview,
        into_existing=True,
        progress=progress,
        check_cancelled=context.cancel.raise_if_cancelled,
        # a context built by hand may report progress without being able to show pictures
        live=context.progress
        if parameters.live_preview and hasattr(context.progress, "publish_preview")
        else None,
    )
    for warning in made.warnings:
        context.progress.log(warning)
    return RenderRunResult(
        product=made.product,
        quicklook=made.quicklook,
        summary=SUMMARY_NAME,
        layers=made.layers,
        rows=made.rows,
        columns=made.columns,
        bands=made.bands,
        preview=made.preview,
        warnings=made.warnings[:_MAX_RESULT_WARNINGS],
        warning_count=len(made.warnings),
        key_warnings=made.notes,
        key_caveats=tuple(
            KeyCaveat(code=c.code, severity=c.severity, text=c.text, plain=c.plain)
            for c in made.caveats
        ),
    )


def _require_models(scene: SceneSpec, scene_dir: Path) -> None:
    from orss.services.models import missing_model_issues

    if missing := missing_model_issues(scene, scene_dir):
        raise SpecValidationError(list(missing))


def estimate_render_run(
    parameters: RenderRunParameters,
    root: str | None = None,
    inputs: Sequence[JobInput] = (),
) -> CostEstimate:
    """Time and disk of a run, from its documents alone (``orss run`` uses the same figures).

    The run is the project's pinned one (``root`` and ``inputs``, which ``submit`` passes) or
    ``run_path``. Without either, only the order of magnitude can be stated.
    """
    from orss.services.run.estimate import estimate_run
    from orss.services.run.project import load_project_bundle
    from orss.services.specs.crosscheck import load_run_bundle

    run_path = getattr(parameters, "run_path", None)
    if run_path is None and not (root and inputs):
        return CostEstimate(
            time_s=60.0 if parameters.preview else 600.0,
            confidence="low",
            basis="order of magnitude only: no run is named here; a submitted job states its "
            "run's own estimate",
        )
    try:
        if run_path is None:
            assert root is not None  # noqa: S101 - checked above
            bundle, base = load_project_bundle(root, inputs)
        else:
            bundle, base = load_run_bundle(Path(run_path)), Path(run_path).parent
        scene_dir = base / bundle.run.scene.path.rpartition("/")[0]
        estimate = estimate_run(
            bundle, preview=parameters.preview, scene_dir=scene_dir, restarts=True
        )
    except (OrssError, OSError):
        # The job itself reports what is wrong; an estimator that raised would stop the submit.
        return CostEstimate(
            time_s=1.0, confidence="low", basis="the run cannot be resolved; the job will say why"
        )
    return CostEstimate(
        time_s=estimate.time_s,
        time_max_s=estimate.time_max_s,
        disk_bytes=estimate.disk_bytes,
        confidence="low",
        basis=f"{estimate.describe()}; rates measured on an eight-core machine",
    )


def preflight_render_run(
    parameters: RenderRunParameters, root: str, inputs: Sequence[JobInput]
) -> None:
    """Refuse at submit a run the atmosphere cannot compute (a sun more than 70 degrees from
    the zenith, say), so that it does not fail after it has started.

    Raises:
        SpecValidationError: naming the document and field.
    """
    from orss.services.run.plan import refuse_atmosphere
    from orss.services.run.project import load_project_bundle

    try:
        bundle, base = load_project_bundle(root, inputs)
        refuse_atmosphere(bundle, base)
    except SpecValidationError:
        raise
    except (OrssError, OSError):
        return  # the job itself says what else is wrong


def needs_thrift(
    parameters: Mapping[str, object], output_dir: str | None, inputs: Sequence[JobInput]
) -> bool:
    """Whether the run of a job fits in memory only without kept blocks
    (:attr:`~orss.services.run.estimate.RunEstimate.thrifty`)."""
    from orss.services.run.estimate import estimate_run
    from orss.services.run.project import load_project_bundle
    from orss.services.specs.crosscheck import load_run_bundle

    if inputs:
        assert output_dir is not None  # noqa: S101 - a project's job has one
        bundle, base = load_project_bundle(Path(output_dir).parent.parent, inputs)
    else:
        path = Path(str(parameters["run_path"]))
        bundle, base = load_run_bundle(path), path.parent
    scene_dir = base / bundle.run.scene.path.rpartition("/")[0]
    preview = bool(parameters.get("preview", False))
    return estimate_run(bundle, preview=preview, scene_dir=scene_dir, restarts=True).thrifty


RENDER_RUN_SPEC = OperationSpec(
    name="render.run",
    function="orss.services.run.job:render_run",
    parameters="orss.services.run.job:RenderRunParameters",
    result="orss.services.run.job:RenderRunResult",
    estimator="orss.services.run.job:estimate_render_run",
    description=(
        "Simulate a run: at-sensor spectral cube, true-colour picture and labels. Submit with "
        "run_name; preview gives a quick low-quality version. live_preview (on by default) "
        "only publishes pictures while the run works."
    ),
    needs_run=True,
    preflight="orss.services.run.job:preflight_render_run",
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
        # a run file is another way to say which run
        spec = spec.model_copy(
            update={
                "parameters": "orss.services.run.job:RenderRunFileParameters",
                "needs_run": False,
            }
        )
    registry.register(spec, replace=True)
