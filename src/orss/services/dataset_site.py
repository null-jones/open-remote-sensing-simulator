"""The saved scene of a site dataset: read and validated once, and a chip's run made from it
without reading it again.

The scene is kept for the life of the process, under the hash of its text; a change of a file
it names (a mesh or a table) is seen by its size and time.
"""

import hashlib
import math
import re
from dataclasses import replace
from datetime import datetime
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from orss.atmosphere.sun import solar_position
from orss.errors import OrssError, SpecValidationError
from orss.factory.labels import CLASSES, surface_index
from orss.factory.site import (
    Rect,
    SiteFacts,
    SiteModel,
    chip_radius_m,
    drawn_scatter,
    lay_blocks,
)
from orss.factory.spec import DatasetSpec, Sun
from orss.scene.placement import footprint
from orss.scene.scatter import MeshBounds, expand_scatter
from orss.scene.spec.models import (
    Mesh,
    RectangleRegion,
    SceneSpec,
    SunAngles,
    TerrainGround,
)
from orss.services.material_classes import class_catalog, pack_catalog
from orss.services.run.materials import needs_pack
from orss.services.specs.crosscheck import (
    RunBundle,
    check_mesh_slots,
    effective_acquisition,
    effective_grid,
    map_pixels_of,
    read_mesh_extents,
    validate_run_documents,
)
from orss.services.specs.documents import check_text
from orss.services.specs.files import FileProblem, read_relative_file
from orss.services.specs.run import RunSpec
from orss.services.specs.tables import read_tables
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

if TYPE_CHECKING:
    from orss.factory.documents import SceneDocuments
    from orss.materials.pack import MaterialPack

__all__ = ["open_site", "project_scene_text", "site_bundle"]

_MAX_SCENE_BYTES = 4 * 1024 * 1024
_TOP_SHARE = 0.9
_SCENE_NAME = re.compile(r"scenes/([a-z0-9][a-z0-9_-]*)\.yaml")
#: by what says which scene: the model and the stamps of the files it was read with
_KEPT: dict[tuple[str, str, str], tuple[SiteModel, tuple[tuple[str, int, int], ...]]] = {}
_MOST_KEPT = 4


def project_scene_text(
    root: str | Path, spec: DatasetSpec, revision: str | None = None
) -> tuple[Path, str]:
    """``(documents folder, text)`` of the saved scene a project's site dataset names.

    Raises:
        SpecValidationError: the dataset does not name ``scenes/<name>.yaml``.
        DocumentNotFoundError: there is no such scene.
    """
    from orss.services.projects import get_document

    assert spec.site is not None  # noqa: S101 - a site dataset
    match = _SCENE_NAME.fullmatch(spec.site.scene)
    if match is None:
        raise _refuse(
            "in a project it must be 'scenes/<name>.yaml', the name of a saved scene; got "
            f"{spec.site.scene!r}"
        )
    text = get_document(root, "scene", match.group(1), revision).text
    return Path(root) / "documents", text


def _refuse(
    message: str, where: str = "scene", code: IssueCode = IssueCode.UNSUPPORTED_BY_BACKEND
) -> SpecValidationError:
    return SpecValidationError([Issue("dataset", f"/site/{where}", code, message)])


def _stamps(folder: Path, scene: SceneSpec) -> tuple[tuple[str, int, int], ...]:
    paths = {o.geometry.path for o in scene.objects.values() if isinstance(o.geometry, Mesh)}
    for entry in scene.scatter.values():
        paths |= {c.geometry.path for c in entry.choices if isinstance(c.geometry, Mesh)}
        if path := getattr(entry.layout, "path", None):
            paths.add(path)
    out = []
    for path in sorted(paths):
        try:
            status = (folder / path).stat()
        except OSError:
            out.append((path, -1, -1))
        else:
            out.append((path, status.st_size, status.st_mtime_ns))
    return tuple(out)


def _digest(text: str, folder: Path, stamps: tuple[tuple[str, int, int], ...]) -> str:
    """Of the scene and the content of the files it names."""
    digest = hashlib.sha256(text.encode())
    for path, size, _ in stamps:
        digest.update(f"|{path}|".encode())
        if size >= 0:
            with (folder / path).open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def _area(scene: SceneSpec, expanded: SceneSpec, meshes: MeshBounds) -> tuple[Rect | None, float]:
    """The bounds of what the scene places, and the height of its tallest object."""
    points: list[np.ndarray] = []
    top = 0.0
    for name, obj in expanded.objects.items():
        found = footprint(name, obj, meshes)
        points.append(found.rings.points)
        top = max(top, found.top_m)
    for entry in scene.scatter.values():
        region = entry.region
        if isinstance(region, RectangleRegion):
            turn = math.radians(region.rotation_deg)
            rotation = np.array(
                [[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]
            )
            half = np.array(region.size_m) / 2
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
            points.append(corners @ rotation.T + np.array(region.center_m))
        elif region is not None:
            points.append(np.asarray(region.vertices_m, np.float64))
    if not points:
        return None, top
    every = np.concatenate(points)
    west, south = every.min(axis=0)
    east, north = every.max(axis=0)
    return (float(west), float(south), float(east), float(north)), top


def _written_sun(scene: SceneSpec) -> tuple[str, float, float]:
    sun = scene.sun
    if isinstance(sun, SunAngles):
        return "", sun.solar_zenith_deg, sun.solar_azimuth_deg
    assert scene.origin is not None  # noqa: S101 - required by the scene model
    time: datetime = sun.time_utc
    origin = scene.origin
    found = solar_position(time, origin.latitude_deg, origin.longitude_deg, origin.height_m)
    return (
        time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        round(float(found.solar_zenith_deg), 4),
        round(float(found.solar_azimuth_deg), 4),
    )


def _read(folder: Path, relative: str, text: str, pack: "MaterialPack | None") -> SiteModel:
    """Everything that does not depend on the dataset: the validated scene and its parts."""
    catalog = class_catalog() if pack is None else pack_catalog(pack)
    result = check_text(text, kind="scene", source=relative, catalog=catalog)
    if not result.ok or not isinstance(result.spec, SceneSpec):
        raise SpecValidationError(result.issues)
    scene = result.spec
    if isinstance(scene.ground, TerrainGround):
        raise _refuse(
            "the scene's ground is terrain; a site dataset needs a flat ground for now "
            "(ground.type flat)"
        )
    scene_dir = relative.rpartition("/")[0]
    here = folder / scene_dir
    classes = {o.semantic_class for o in scene.objects.values()}
    classes |= {c.semantic_class for e in scene.scatter.values() for c in e.choices}
    classes |= {scene.ground.semantic_class}
    known = {*CLASSES, "lamp", "fence", "barrier", "pallet"}
    if unknown := sorted(classes - known):
        raise _refuse(
            f"the scene labels things {', '.join(map(repr, unknown[:5]))}, which the dataset "
            f"has no class for; its classes are {', '.join(CLASSES)}"
        )
    from orss.services.models import missing_model_issues

    if missing := missing_model_issues(scene, here):
        raise SpecValidationError(list(missing))
    slots = check_mesh_slots(scene, folder, scene_dir)
    if any(i.is_error for i in slots):
        raise SpecValidationError(slots)
    meshes, problems = read_mesh_extents(scene, folder, scene_dir)
    tables, wrong = read_tables(scene, folder, scene_dir)
    if problems or wrong:
        raise SpecValidationError([*problems, *wrong])
    expanded = expand_scatter(scene, meshes, tables) if scene.scatter else scene
    area, top = _area(scene, expanded, meshes)
    others = []
    for name in scene.materials:
        try:
            surface_index(name)
        except OrssError:
            others.append(name)
    warnings = (
        (f"materials {', '.join(others)} are 'other' in the surface labels",) if others else ()
    )
    facts = SiteFacts(
        area or (0.0, 0.0, 0.0, 0.0),
        top,
        None if scene.origin is None else (scene.origin.latitude_deg, scene.origin.longitude_deg),
        _written_sun(scene),
        drawn_scatter(scene),
        (),
    )
    return SiteModel(facts, scene, expanded, here, meshes, tables, "", warnings)


def _needed_pack(text: str) -> "MaterialPack | None":
    """The installed material pack, if the scene's materials need one."""
    parsed = check_text(text, kind="scene")
    if not isinstance(parsed.spec, SceneSpec) or not needs_pack(parsed.spec, None):
        return None  # or the validating read says what is wrong
    from orss.services.run.plan import open_materials

    return open_materials(None)


def _check_sun(spec: DatasetSpec, latitude_deg: float) -> None:
    from orss.factory.spec import sunny_share

    fixed = spec.sun.latitude_deg.model_copy(update={"min": latitude_deg, "max": latitude_deg})
    sun = Sun.model_construct(**{**dict(spec.sun), "latitude_deg": fixed})
    if sunny_share(sun) < 0.01:
        raise _refuse(
            f"at the scene's latitude {latitude_deg:g} the sun is hardly ever within "
            f"sun.max_zenith_deg {spec.sun.max_zenith_deg:g}; raise it, widen sun.hour_utc or "
            "set site.vary_sun false",
            "vary_sun",
        )


def open_site(
    spec: DatasetSpec,
    folder: str | PathLike[str],
    *,
    scene_text: str | None = None,
    pack: "MaterialPack | None" = None,
) -> SiteModel:
    """The site of the site dataset ``spec``: the scene ``spec.site.scene`` below ``folder``,
    read and validated once per process, with its ground cut into the splits' blocks.

    Args:
        folder: where the scene's path starts: the dataset document's folder, or a project's
            ``documents``.
        scene_text: the scene's text, if not the file's (a project's pinned revision).
        pack: material pack, if the scene's classes need one; opened if ``None``.

    Raises:
        SpecValidationError: the scene cannot be read, does not validate or cannot be a site,
            or the site is too small for one chip or for the splits.
    """
    plan = spec.site
    assert plan is not None  # noqa: S101 - a site dataset
    base = Path(folder)
    if scene_text is None:
        try:
            raw = read_relative_file(base, plan.scene, _MAX_SCENE_BYTES + 1)
            scene_text = raw.decode("utf-8")
        except FileProblem as problem:
            raise _refuse(problem.message, "scene", problem.code) from None
        except UnicodeDecodeError:
            raise _refuse(f"{plan.scene!r} is not UTF-8 text", "scene") from None
    here = base / plan.scene.rpartition("/")[0]
    key = (
        str(here.resolve()),
        hashlib.sha256(scene_text.encode()).hexdigest(),
        "" if pack is None else pack.content_sha256,
    )
    kept = _KEPT.get(key)
    if kept is not None and _stamps(here, kept[0].scene) == kept[1]:
        model = kept[0]
    else:
        if pack is None:
            pack = _needed_pack(scene_text)
        model = _read(base, plan.scene, scene_text, pack)
        stamps = _stamps(here, model.scene)
        model = replace(model, digest=_digest(scene_text, here, stamps))
        while len(_KEPT) >= _MOST_KEPT:
            _KEPT.pop(next(iter(_KEPT)))
        _KEPT[key] = (model, stamps)
    area = plan.area_m or model.facts.area
    if area == (0.0, 0.0, 0.0, 0.0):
        raise _refuse(
            "the scene places no object and has no scatter region, so its ground has no "
            "bounds; give site.area_m as [west, south, east, north] in metres",
            "area_m",
        )
    top = model.facts.top_m
    if top >= _TOP_SHARE * spec.sensor.altitude_m:
        raise _refuse(
            f"the scene is {top:.0f} m high and the camera flies at "
            f"{spec.sensor.altitude_m:g} m; raise sensor.altitude_m"
        )
    if plan.vary_sun and model.facts.origin is not None:
        _check_sun(spec, model.facts.origin[0])
    blocks = lay_blocks(spec, area, chip_radius_m(spec, top))
    return replace(model, facts=replace(model.facts, area=area, blocks=blocks))


def site_bundle(documents: "SceneDocuments") -> RunBundle:
    """The validated run of a site chip. The scene is not read or validated again.

    Raises:
        SpecValidationError: the chip's documents do not go together.
    """
    from orss.atmosphere.spec.models import AtmosphereSpec
    from orss.instrument.spec.models import SensorSpec

    site = documents.site
    assert site is not None  # noqa: S101 - a site chip
    run = RunSpec.model_validate(documents.run)
    sensor = SensorSpec.model_validate(documents.sensor)
    atmosphere = AtmosphereSpec.model_validate(documents.atmosphere)
    issues = validate_run_documents(run, site.scene, sensor, atmosphere)
    if any(i.is_error for i in issues):
        raise SpecValidationError(issues)
    return RunBundle(
        run,
        site.scene,
        sensor,
        atmosphere,
        effective_grid(run, sensor),
        effective_acquisition(run.acquisition, site.scene, sensor),
        site.expanded,
        tuple(issues),
        map_pixels_of(site.expanded, site.folder, ""),
    )
