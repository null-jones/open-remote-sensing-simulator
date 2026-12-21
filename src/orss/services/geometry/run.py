"""Check a run: its summary, geometry warnings and plan, from a file or a project."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from orss.errors import SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.scene.scatter import Bounds, expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.camera import Camera
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import instances_of
from orss.services.geometry.models import GeometryReport, RunSummary
from orss.services.geometry.plan import draw_plan
from orss.services.geometry.summary import summarise_run
from orss.services.geometry.sun import sun_angles
from orss.services.specs.acquisition import effective_acquisition
from orss.services.specs.crosscheck import (
    RunBundle,
    effective_grid,
    load_run_bundle,
    read_mesh_extents,
)
from orss.specs.issues import Issue

__all__ = ["RunCheck", "check_project_run", "check_run", "check_run_file"]


@dataclass(frozen=True)
class RunCheck:
    """A run's summary and geometry report; :meth:`plan_png` draws it."""

    summary: RunSummary
    geometry: GeometryReport
    warnings: tuple[Issue, ...]
    """Warnings of the documents themselves (:attr:`RunBundle.warnings`)."""
    bundle: RunBundle
    mesh_bounds: Mapping[str, Bounds]

    def plan_png(self) -> bytes:
        """The top-down plan as PNG bytes."""
        camera = Camera.of(self.bundle.sensor, self.bundle.acquisition)
        items = instances_of(self.bundle.expanded_scene, self.mesh_bounds)
        return draw_plan(items, camera, sun_angles(self.bundle.acquisition), self.geometry)

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable record: ``summary``, ``geometry`` and ``warnings``."""
        return {
            "summary": self.summary.model_dump(mode="json"),
            "geometry": self.geometry.model_dump(mode="json"),
            "warnings": [w.to_dict() for w in self.warnings],
        }


def check_run(bundle: RunBundle, base_dir: Path, scene_dir: str = "") -> RunCheck:
    """Summary and geometry of a loaded run. Mesh paths are read relative to
    ``base_dir / scene_dir`` for their extents; one that cannot be read is noted and its
    objects are not checked."""
    bounds, _ = read_mesh_extents(bundle.expanded_scene, base_dir, scene_dir)
    geometry = check_geometry(
        bundle.expanded_scene,
        sensor=bundle.sensor,
        acquisition=bundle.acquisition,
        mesh_bounds=bounds,
        scatter_ids=tuple(bundle.scene.scatter),
    )
    return RunCheck(summarise_run(bundle), geometry, bundle.warnings, bundle, bounds)


def check_run_file(run_path: Path) -> RunCheck:
    """Load a run file and check it.

    Raises:
        SpecLoadError, SpecValidationError: as :func:`load_run_bundle`.
    """
    bundle = load_run_bundle(run_path)
    return check_run(bundle, run_path.parent, bundle.run.scene.path.rpartition("/")[0])


def check_project_run(root: str | os.PathLike[str], run_name: str) -> RunCheck:
    """Check a saved run of a project, at the revisions
    :func:`~orss.services.projects.snapshot_run` pins.

    Raises:
        DocumentNotFoundError, SpecValidationError, RevisionConflictError: as
            :func:`~orss.services.projects.snapshot_run`.
    """
    from orss.atmosphere.spec.models import AtmosphereSpec
    from orss.services.projects import get_document, snapshot_run
    from orss.services.specs.documents import check_text
    from orss.services.specs.presets import load_preset
    from orss.services.specs.run import RunSpec

    snapshot = snapshot_run(root, run_name)
    run_text = get_document(root, "run", run_name, snapshot.run.revision_id).text
    run_result = check_text(run_text, kind="run")
    specs: list[object] = [run_result.spec]
    issues: list[Issue] = list(run_result.issues)
    for pin in (snapshot.scene, snapshot.sensor, snapshot.atmosphere):
        if pin.revision is None:
            specs.append(load_preset(pin.kind, pin.reference))
            continue
        name = pin.reference.rpartition("/")[2].removesuffix(".yaml")
        text = get_document(root, pin.kind, name, pin.revision.revision_id).text
        result = check_text(text, kind=pin.kind, source=pin.reference)
        specs.append(result.spec)
        issues += result.issues
    run, scene, sensor, atmosphere = specs
    if not (
        isinstance(run, RunSpec)
        and isinstance(scene, SceneSpec)
        and isinstance(sensor, SensorSpec)
        and isinstance(atmosphere, AtmosphereSpec)
    ):  # pragma: no cover - snapshot_run has validated all four
        raise SpecValidationError(issues)
    base_dir = Path(root) / "documents"
    bounds, unreadable = read_mesh_extents(scene, base_dir, "scenes")
    if unreadable and scene.scatter:
        raise SpecValidationError(unreadable)
    bundle = RunBundle(
        run,
        scene,
        sensor,
        atmosphere,
        effective_grid(run, sensor),
        effective_acquisition(run.acquisition, scene, sensor),
        expand_scatter(scene, bounds),
        _warnings(issues),
    )
    return check_run(bundle, base_dir, "scenes")


def _warnings(issues: Sequence[Issue]) -> tuple[Issue, ...]:
    return tuple(i for i in issues if not i.is_error)
