"""Check a run: its summary, geometry warnings and plan, from a file or a project."""

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from orss.errors import InvalidInstrumentParameterError, OrssError, SpecValidationError
from orss.geo import TerrainSurface
from orss.instrument import blur_from_sensor
from orss.instrument.spec.models import SensorSpec
from orss.scene.scatter import Bounds, expand_copies
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.terrain import load_terrain, scatter_heights
from orss.services.geometry.camera import Camera
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import instances_of
from orss.services.geometry.models import GeometryReport, Qualities, QualityCheck, RunSummary
from orss.services.geometry.plan import draw_plan, ground_shapes, plan_relief, water_sentence
from orss.services.geometry.summary import summarise_run
from orss.services.geometry.sun import sun_angles
from orss.services.material_classes import class_catalog, with_configured_pack
from orss.services.run.water import clarity_sentence
from orss.services.specs.acquisition import effective_acquisition
from orss.services.specs.crosscheck import (
    RunBundle,
    effective_grid,
    load_run_bundle,
    read_mesh_extents,
)
from orss.services.specs.tables import read_tables
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack

__all__ = [
    "RunCheck",
    "check_project_run",
    "check_run",
    "check_run_file",
    "materials_needed_problem",
    "run_qualities",
    "with_disk_warning",
]


@dataclass(frozen=True)
class RunCheck:
    """A run's summary and geometry report; :meth:`plan_png` draws it."""

    summary: RunSummary
    geometry: GeometryReport
    warnings: tuple[Issue, ...]
    """Warnings of the documents themselves (:attr:`RunBundle.warnings`) and, where the run is
    checked for simulating (:func:`with_disk_warning`), of the machine."""
    bundle: RunBundle
    mesh_bounds: Mapping[str, Bounds]
    scene_dir: Path
    """Where the scene's mesh paths start."""
    terrain: TerrainSurface | None = None

    def plan_png(self) -> bytes:
        """The top-down plan as PNG bytes."""
        camera = replace(
            Camera.of(self.bundle.sensor, self.bundle.acquisition), terrain=self.terrain
        )
        items = instances_of(self.bundle.expansion, self.mesh_bounds)
        sun = sun_angles(self.bundle.acquisition)
        ground = self.bundle.scene.ground.semantic_class
        note = None if self.terrain is None else "object shadows as if level"
        layers = ground_shapes(self.bundle.scene)
        return draw_plan(
            items,
            camera,
            sun,
            self.geometry,
            ground,
            layers,
            note,
            water=self.bundle.scene.water,
            terrain=self.terrain,
        )

    def terrain_text(self) -> str | None:
        """The terrain the plan shows, in words; None on flat ground."""
        if self.terrain is None:
            return None
        camera = replace(
            Camera.of(self.bundle.sensor, self.bundle.acquisition), terrain=self.terrain
        )
        items = instances_of(self.bundle.expansion, self.mesh_bounds)
        relief = plan_relief(items, camera, self.terrain)
        return None if relief is None else relief.words(self.terrain.vertical_datum)

    def brief(self) -> dict[str, object]:
        """The few facts of the summary that say whether the picture is the intended one,
        rounded, for a compact reply."""
        s, counts = self.summary, self.geometry.counts
        camera = s.camera
        out: dict[str, object] = {
            "gsd_nadir_m": s.pixel.nadir_gsd_m,
            "image_px": [s.image.columns, s.image.rows],
        }
        centre = s.pixel.at_centre
        if camera.view_zenith_deg and centre is not None:
            out["pixel_at_centre_m"] = [centre.horizontal_m, centre.vertical_m]
        footprint = s.footprint
        out["footprint_m"] = (
            "unbounded: the horizon is in view"
            if footprint is None
            else {
                "east": [round(v, 1) for v in footprint.east_range_m],
                "north": [round(v, 1) for v in footprint.north_range_m],
            }
        )
        view: dict[str, object] = {
            "position_m": [round(v, 1) for v in camera.position_m],
            "view_zenith_deg": camera.view_zenith_deg,
            "image_top_azimuth_deg": s.image.top_points_to_azimuth_deg,
        }
        if camera.view_zenith_deg:
            view["view_azimuth_deg"] = camera.view_azimuth_deg
        out["camera"] = view
        out["objects"] = {
            "total": counts.total,
            "in_view": counts.in_view,
            "partly": counts.partly_in_view,
            "out": counts.out_of_view,
        }
        if counts.partly_in_view:
            named = counts.partly_in_view_names[:5]
            out["partly_in_view"] = [*named]
            if counts.partly_in_view > len(named):
                out["partly_in_view_more"] = counts.partly_in_view - len(named)
        sun = s.sun
        if sun is not None:
            out["shadows"] = {
                "towards_azimuth_deg": sun.shadow_azimuth_deg,
                "length_m_per_m_height": sun.shadow_length_m_per_m_height,
            }
        if self.geometry.notes:
            out["notes"] = list(self.geometry.notes)
        return out

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable record: ``summary``, ``geometry`` and ``warnings``."""
        return {
            "summary": self.summary.model_dump(mode="json"),
            "geometry": self.geometry.model_dump(mode="json"),
            "warnings": [w.to_dict() for w in self.warnings],
        }


def check_run(
    bundle: RunBundle,
    base_dir: Path,
    scene_dir: str = "",
    *,
    terrain: TerrainSurface | None = None,
) -> RunCheck:
    """Summary and geometry of a loaded run. Mesh paths are read relative to
    ``base_dir / scene_dir`` for their extents; one that cannot be read is noted and its
    objects are not checked. ``terrain`` is the ground if a caller has read it already."""
    bounds, _ = read_mesh_extents(bundle.expansion, base_dir, scene_dir)
    if terrain is None:
        terrain = run_terrain(bundle, base_dir / scene_dir, bounds)
    geometry = check_geometry(
        bundle.expansion,
        sensor=bundle.sensor,
        acquisition=bundle.acquisition,
        mesh_bounds=bounds,
        scatter_ids=tuple(bundle.scene.scatter),
        terrain=terrain,
    )
    if (water := bundle.scene.water) is not None:
        angles = sun_angles(bundle.acquisition)
        clear = clarity_sentence(water, None if angles is None else angles[0])
        said = (*geometry.notes, water_sentence(water), clear)
        geometry = geometry.model_copy(update={"notes": said})
    summary = summarise_run(bundle, terrain)
    accepted = with_configured_pack(bundle.warnings, bundle.scene)
    warnings = (*accepted, *_sharpness(bundle), *_elsewhere(bundle))
    return RunCheck(summary, geometry, warnings, bundle, bounds, base_dir / scene_dir, terrain)


SAME_PLACE_M = 10.0
"""A run's place this near its scene's origin is the same place."""


def _elsewhere(bundle: RunBundle) -> list[Issue]:
    """A warning when the run states a place that is not the scene's."""
    stated = bundle.run.acquisition.place if bundle.run.acquisition is not None else None
    origin = bundle.scene.origin
    if stated is None or origin is None:
        return []
    north = (stated.latitude_deg - origin.latitude_deg) * 111_200.0
    east = (stated.longitude_deg - origin.longitude_deg + 180.0) % 360.0 - 180.0
    east *= 111_200.0 * math.cos(math.radians(origin.latitude_deg))
    apart = math.hypot(north, east)
    if apart <= SAME_PLACE_M:
        return []
    text = (
        f"the run's place is {apart:.0f} m from the scene's origin: the run may belong to another "
        "scene of this name, or the sun is that of another place"
    )
    where = "/acquisition/place"
    return [Issue("run", where, IssueCode.CONFLICTING_FIELDS, text, severity=Severity.WARNING)]


def run_terrain(
    bundle: RunBundle, directory: Path, mesh_bounds: Mapping[str, Bounds]
) -> TerrainSurface | None:
    """The terrain of a run's scene, holding what its camera sees; ``None`` on flat ground.

    Raises:
        TerrainError, ElevationError: as :func:`orss.scene.terrain.load_terrain`.
    """
    if not isinstance(bundle.expansion.ground, TerrainGround):
        return None
    camera = Camera.of(bundle.sensor, bundle.acquisition)
    below = camera.position_m[:2]
    points = np.array([*(camera.footprint() or ()), camera.target_m, (below[0], below[1])])
    low, high = points.min(axis=0), points.max(axis=0)
    # hills move what a slanted ray sees: half as much again and 200 m, all round
    grow = 0.5 * float((high - low).max()) + 200.0
    (x0, y0), (x1, y1) = (low - grow).tolist(), (high + grow).tolist()
    return load_terrain(
        bundle.expansion,
        directory,
        cover_m=(x0, y0, x1, y1),
        mesh_bounds=mesh_bounds,
        pixel_m=camera.nadir_gsd_m,
    )


def _sharpness(bundle: RunBundle) -> list[Issue]:
    """What the run would warn about a stated blur (:meth:`SensorBlur.notes`). A sensor that
    states none is a correct document: only the run says that its image is sharper."""
    sensor = bundle.sensor
    if sensor.optics.blur is None:
        return []
    camera = Camera.of(sensor, bundle.acquisition)
    try:
        blur = blur_from_sensor(
            sensor,
            image_gsd_m=camera.nadir_gsd_m,
            full_gsd_m=camera.nadir_gsd_m,
            altitude_m=camera.altitude_m,
        )
    except InvalidInstrumentParameterError:
        return []  # planning the run refuses it, with the field
    return [
        Issue("sensor", "/optics/blur", IssueCode.APPROXIMATED, text, severity=Severity.WARNING)
        for text in blur.notes([band.id for band in sensor.band_table()])
    ]


def _configured_pack() -> "MaterialPack | None":
    # Imported here: the run services load the renderer's modules.
    from orss.services.run.plan import pack_to_hand

    try:
        return pack_to_hand()
    except (OrssError, OSError):
        return None  # the run says what is wrong with the pack


def check_run_file(run_path: Path, materials: str | os.PathLike[str] | None = None) -> RunCheck:
    """Load a run file and check it. ``materials`` is the path of a saved material pack, used
    as ``orss run --pack`` uses it: its classes and spectrum ids are what the run may name.

    Raises:
        SpecLoadError, SpecValidationError: as :func:`load_run_bundle`.
        MaterialError: ``materials`` cannot be read (only if the scene takes spectra from it).
    """
    pack = None
    # else the pack a run here would take, if it needs no building: the run's own checks then
    source = _configured_pack() if materials is None else materials
    if source is None:
        bundle = load_run_bundle(run_path, catalog=class_catalog())
    else:
        # Imported here: the run services load the renderer's modules.
        from orss.services.run.plan import load_run

        bundle, pack = load_run(run_path, source)
    check = check_run(bundle, run_path.parent, bundle.run.scene.path.rpartition("/")[0])
    # Imported here: the run services load the renderer's modules.
    from orss.services.run.api import default_output_dir
    from orss.services.run.plan import refuse_atmosphere, spectra_issues
    from orss.services.run.product import require_product

    require_product(check.bundle)
    refuse_atmosphere(check.bundle, run_path.parent)
    # a scene that loads can still lack models: the run refuses that, so the check does too
    if models := missing_models_of(check):
        raise SpecValidationError(list(models))
    if spectra := spectra_issues(check.bundle, pack=pack):
        raise SpecValidationError(list(spectra))
    return with_disk_warning(check, default_output_dir(run_path))


def _missing_models(scene: SceneSpec, scene_dir: Path) -> tuple[Issue, ...]:
    # Imported here: the services of the models are not needed to read a run.
    from orss.services.models import missing_model_issues

    return missing_model_issues(scene, scene_dir)


def missing_models_of(check: RunCheck) -> tuple[Issue, ...]:
    """The ``missing_models`` issue of a checked run, or nothing."""
    return _missing_models(check.bundle.scene, check.scene_dir)


def with_disk_warning(check: RunCheck, output: str | os.PathLike[str]) -> RunCheck:
    """``check`` with a warning if ``output``'s disk is too full for the full run."""
    # Imported here: the run services load the renderer's modules.
    from orss.services.run.estimate import estimate_run
    from orss.services.run.product import disk_issue, product_issues

    if product_issues(check.bundle):
        return check  # refused anyway
    try:
        estimate = estimate_run(check.bundle, scene_dir=check.scene_dir)
    except SpecValidationError:
        return check  # planning refuses it, with the field; see run_qualities
    warning = disk_issue(estimate, output)
    if warning is None:
        return check
    return replace(check, warnings=(*check.warnings, warning))


def materials_needed_problem(check: RunCheck) -> str | None:
    """Why the run cannot be simulated for want of a material pack, or None."""
    from orss.services.run.materials import needs_pack
    from orss.services.run.plan import materials_problem

    surroundings = check.bundle.run.surroundings
    needed = needs_pack(
        check.bundle.expanded_scene,
        None if surroundings is None else surroundings.reflectance,
    )
    return materials_problem() if needed else None


def _sun_refusal(check: RunCheck) -> str | None:
    """Why the atmosphere cannot compute this run's sun, as a run would say."""
    # Imported here: it takes its models from this module.
    from orss.services.geometry.advice import sun_limit

    limit = sun_limit(check)
    if limit is None:
        return None
    return (
        f"the sun must be at least {90 - limit.max_zenith_deg:g} degrees above the horizon: the "
        f"atmosphere accepts zenith angles up to {limit.max_zenith_deg:g} degrees, got "
        f"{limit.solar_zenith_deg:.2f}"
    )


def run_qualities(check: RunCheck, output: str | os.PathLike[str]) -> Qualities:
    """For a preview and a full run separately: would it start, and if not, why. The same
    tests the start of a run makes: its product's size, the material pack, memory and disk."""
    from orss.errors import RunResourceError
    from orss.services.run.estimate import estimate_run
    from orss.services.run.pipeline import check_resources
    from orss.services.run.plan import spectra_issues
    from orss.services.run.product import PREVIEW_POSSIBLE, product_issues

    materials = materials_needed_problem(check)
    models = " ".join(i.message for i in missing_models_of(check))
    sun = _sun_refusal(check)

    def quality(preview: bool) -> QualityCheck:
        refused = product_issues(check.bundle, preview=preview)
        if refused:
            return QualityCheck(can_run=False, reason=" ".join(i.message for i in refused))
        if models:
            return QualityCheck(can_run=False, reason=models)
        if sun is not None:
            return QualityCheck(can_run=False, reason=sun)
        if materials is not None:
            return QualityCheck(can_run=False, reason=materials)
        if spectra := spectra_issues(check.bundle, preview=preview):
            return QualityCheck(can_run=False, reason=" ".join(i.message for i in spectra))
        try:
            estimate = estimate_run(
                check.bundle, preview=preview, scene_dir=check.scene_dir, restarts=True
            )
            check_resources(estimate, Path(output))
        except RunResourceError as exc:
            return QualityCheck(can_run=False, reason=str(exc))
        except SpecValidationError as exc:  # for one, a blur too wide at this quality
            return QualityCheck(can_run=False, reason=" ".join(i.message for i in exc.issues))
        return QualityCheck(can_run=True)

    preview, full = quality(True), quality(False)
    if not preview.can_run and full.reason is not None:
        full = QualityCheck(can_run=False, reason=full.reason.replace(PREVIEW_POSSIBLE, ""))
    return Qualities(preview=preview, full=full)


def check_project_run(
    root: str | os.PathLike[str],
    run_name: str,
    overrides: Mapping[tuple[str, str], str] | None = None,
) -> RunCheck:
    """Check a saved run of a project, at the revisions
    :func:`~orss.services.projects.snapshot_run` pins.

    ``overrides`` (``{(kind, name): text}``) checks the run as it would be with those
    documents' text replaced; nothing is saved.

    Raises:
        DocumentNotFoundError, SpecValidationError, RevisionConflictError: as
            :func:`~orss.services.projects.snapshot_run`.
    """
    from orss.atmosphere.spec.models import AtmosphereSpec
    from orss.services.projects import candidate_run, get_document, journal, snapshot_run
    from orss.services.specs.documents import check_text
    from orss.services.specs.presets import load_preset
    from orss.services.specs.run import RunSpec

    if overrides is None:
        journal.recover(root)
        snapshot = snapshot_run(root, run_name)
        run_text = get_document(root, "run", run_name, snapshot.run.revision_id).text
        texts: dict[str, str] = {}
        for pin in (snapshot.scene, snapshot.sensor, snapshot.atmosphere):
            if pin.revision is not None:
                name = pin.reference.rpartition("/")[2].removesuffix(".yaml")
                texts[pin.kind] = get_document(root, pin.kind, name, pin.revision.revision_id).text
    else:
        run_text, texts, _ = candidate_run(root, run_name, overrides)
    catalog = class_catalog()
    run_result = check_text(run_text, kind="run", catalog=catalog)
    run = run_result.spec
    if not isinstance(run, RunSpec):  # pragma: no cover - validated above
        raise SpecValidationError(run_result.errors)
    specs: list[object] = []
    issues: list[Issue] = list(run_result.issues)
    kinds: tuple[Literal["scene", "sensor", "atmosphere"], ...] = ("scene", "sensor", "atmosphere")
    for kind in kinds:
        reference = getattr(run, kind)
        if kind not in texts:
            specs.append(load_preset(kind, reference.preset))
            continue
        result = check_text(texts[kind], kind=kind, source=reference.path, catalog=catalog)
        specs.append(result.spec)
        issues += result.issues
    scene, sensor, atmosphere = specs
    if not (
        isinstance(scene, SceneSpec)
        and isinstance(sensor, SensorSpec)
        and isinstance(atmosphere, AtmosphereSpec)
    ):  # pragma: no cover - the set has been validated
        raise SpecValidationError(issues)
    base_dir = Path(root) / "documents"
    bounds, unreadable = read_mesh_extents(scene, base_dir, "scenes")
    tables, wrong = read_tables(scene, base_dir, "scenes")
    if unreadable and scene.scatter:
        missing = _missing_models(scene, base_dir / "scenes")
        if missing:
            raise SpecValidationError(list(missing))
    if wrong or (unreadable and scene.scatter):
        raise SpecValidationError([*unreadable, *wrong])
    bundle = RunBundle(
        run,
        scene,
        sensor,
        atmosphere,
        effective_grid(run, sensor),
        effective_acquisition(run.acquisition, scene, sensor),
        expand_copies(scene, bounds, tables, scatter_heights(scene, base_dir / "scenes")),
        _warnings(issues),
    )
    return check_run(bundle, base_dir, "scenes")


def _warnings(issues: Sequence[Issue]) -> tuple[Issue, ...]:
    return tuple(i for i in issues if not i.is_error)
