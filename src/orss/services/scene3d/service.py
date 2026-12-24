"""The 3D view of a saved scene or run of a project: what adapters call.

A *scene* view shows the scene document as saved; a *run* view shows the scene a run uses,
with the run's sun and the sensor's camera. Both use the latest saved revisions.
:func:`view_revision` is cheap and changes whenever the view would, so that an adapter can
cache what :func:`build_view` makes.
"""

import hashlib
import itertools
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import orss
from orss.atmosphere.sun import solar_position
from orss.errors import (
    DocumentNotFoundError,
    FrameOutsideTerrainError,
    InvalidArgumentError,
    InvalidDocumentNameError,
    InvalidInstrumentParameterError,
    OutsideTerrainError,
    SpecValidationError,
)
from orss.geo import TerrainSurface
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import Mesh, SceneSpec, SunAngles, TableLayout, TerrainGround
from orss.scene.spec.surfaces import LayeredMaterial
from orss.scene.terrain import load_terrain
from orss.services.geometry.camera import Camera
from orss.services.geometry.run import RunCheck, check_project_run
from orss.services.geometry.sun import sun_angles
from orss.services.material_library import (
    MaterialLibraryBuilding,
    material_library_warming,
    warm_material_library,
)
from orss.services.projects import get_document
from orss.services.run.materials import needs_pack, used_materials
from orss.services.scene3d.meshes import MeshLoader, file_mesh_loader
from orss.services.scene3d.models import ViewSun
from orss.services.scene3d.spectra import PackSpectra, configured_pack, pack_identity, run_draws
from orss.services.scene3d.view import (
    DEFAULT_TEXTURE_PX,
    SceneView,
    SpectrumLookup,
    terrain_cover,
    view_of,
)
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.crosscheck import read_mesh_extents
from orss.services.specs.documents import check_text
from orss.services.specs.run import RunSpec
from orss.services.specs.tables import read_tables

__all__ = ["build_view", "view_revision"]

_SCENE_DIR = "scenes"


def _table_ids(scene: SceneSpec) -> tuple[str, ...]:
    return tuple(n for n, e in scene.scatter.items() if isinstance(e.layout, TableLayout))


def _uses_library(scene: SceneSpec) -> bool:
    """Whether colouring the scene needs the material pack (layered surfaces and dirt may)."""
    used = [scene.materials[name] for name in used_materials(scene)]
    return (
        needs_pack(scene)
        or any(isinstance(m, LayeredMaterial) for m in used)
        or any(getattr(o, "dirt", None) is not None for o in scene.objects.values())
    )


def _one(scene: str | None, run: str | None) -> None:
    if (scene is None) == (run is None):
        raise InvalidArgumentError("give a scene or a run, one of the two")


def _head(root: str | os.PathLike[str], kind: str, name: str) -> str:
    """The id of a document's latest saved revision."""
    return get_document(root, kind, name).revision.revision_id


@lru_cache(maxsize=64)
def _mesh_paths(text: str) -> tuple[str, ...]:
    scene = check_text(text, kind="scene").spec
    if not isinstance(scene, SceneSpec):
        return ()
    geometries = [o.geometry for o in scene.objects.values()]
    geometries += [c.geometry for entry in scene.scatter.values() for c in entry.choices]
    paths = {g.path for g in geometries if isinstance(g, Mesh)}
    paths |= {e.layout.path for e in scene.scatter.values() if isinstance(e.layout, TableLayout)}
    if isinstance(scene.ground, TerrainGround):
        paths.add(scene.ground.elevation.path)
    return tuple(sorted(paths))


def _mesh_stamps(root: str | os.PathLike[str], name: str) -> list[tuple[str, int, int]]:
    """``(path, size, mtime)`` of the mesh, table and elevation files the scene names; the files
    are not read."""
    text = get_document(root, "scene", name).text
    base = Path(root) / "documents" / _SCENE_DIR
    out = []
    for path in _mesh_paths(text) if any(w in text for w in ("mesh", "table", "terrain")) else ():
        try:
            found = (base / path).lstat()
            out.append((path, found.st_size, found.st_mtime_ns))
            if path.endswith(".gltf"):  # its buffers and images lie beside it
                out += _beside(base, path)
        except OSError:
            out.append((path, -1, -1))
    return out


def _beside(base: Path, path: str) -> list[tuple[str, int, int]]:
    out = []
    with os.scandir((base / path).parent) as entries:
        for entry in itertools.islice(entries, 200):
            found = entry.stat(follow_symlinks=False)
            out.append((entry.name, found.st_size, found.st_mtime_ns))
    return sorted(out)


def view_revision(
    root: str | os.PathLike[str],
    *,
    scene: str | None = None,
    run: str | None = None,
    texture_px: int = DEFAULT_TEXTURE_PX,
) -> str:
    """A key of the view: changes with the saved documents, the mesh files and the version.
    Cheap enough to ask every few seconds; a run whose documents are broken still has one.

    Raises:
        InvalidArgumentError: not exactly one of ``scene`` and ``run``.
        DocumentNotFoundError: no such scene or run.
    """
    _one(scene, run)
    parts: list[object] = [orss.__version__, texture_px, list(pack_identity())]
    if run is not None:
        parts.append(["run", _head(root, "run", run)])
        spec = check_text(get_document(root, "run", run).text, kind="run").spec
        if not isinstance(spec, RunSpec):
            return _digest(parts)
        for kind, reference in (
            ("scene", spec.scene),
            ("sensor", spec.sensor),
            ("atmosphere", spec.atmosphere),
        ):
            if reference.path is None:
                parts.append(reference.preset)
                continue
            name = reference.path.rpartition("/")[2].removesuffix(".yaml")
            try:
                parts.append(_head(root, kind, name))
                if kind == "scene":
                    parts.append(_mesh_stamps(root, name))
            except (DocumentNotFoundError, InvalidDocumentNameError):
                parts.append([kind, "missing"])
    else:
        assert scene is not None  # noqa: S101 - checked by _one
        parts += [["scene", _head(root, "scene", scene)], _mesh_stamps(root, scene)]
    return _digest(parts)


def _digest(parts: list[object]) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


def _sun_view(zenith_deg: float, azimuth_deg: float, source: str) -> ViewSun | None:
    if not zenith_deg < 90:
        return None
    return ViewSun(zenith_deg=zenith_deg, azimuth_deg=azimuth_deg % 360, source=source)


def _run_sun(acquisition: EffectiveAcquisition) -> tuple[ViewSun | None, tuple[str, ...]]:
    angles = sun_angles(acquisition)
    if angles is None:
        return None, ("no sun: the run's time needs a place",)
    sources = acquisition.sources
    used = sources.get("time_utc") or sources.get("solar_zenith_deg", "")
    if used.startswith("run:") or sources.get("place", "").startswith("run:"):
        source = "the run's own sun (its acquisition overrides the scene's)"
    elif "time_utc" in sources:
        source = "the scene's time and place, as the run uses them"
    else:
        source = "the scene's sun angles"
    sun = _sun_view(*angles, source)
    return sun, () if sun else ("the sun is below the horizon, so there are no shadows",)


def _scene_sun(scene: SceneSpec) -> tuple[ViewSun | None, tuple[str, ...]]:
    sun = scene.sun
    if isinstance(sun, SunAngles):
        return _sun_view(sun.solar_zenith_deg, sun.solar_azimuth_deg, "the scene's sun angles"), ()
    origin = scene.origin
    if origin is None:
        return None, ("no sun: the scene gives a time but no origin",)
    found = solar_position(
        sun.time_utc,
        origin.latitude_deg,
        origin.longitude_deg,
        min(max(origin.height_m, -500), 1e5),
    )
    shown = _sun_view(
        float(found.solar_zenith_deg),
        float(found.solar_azimuth_deg),
        "computed from the scene's time and origin",
    )
    return shown, () if shown else ("the sun is below the horizon, so there are no shadows",)


def _run_terrain(root: str | os.PathLike[str], check: RunCheck) -> TerrainSurface | None:
    """The mesh a run of this scene traces: what its plan reads, for the full image. Where that
    cannot be read (the frame sees past the file, say), the checks' mesh, whose problems say so."""
    if check.terrain is None:
        return None
    # imported here: the run services load the renderer's modules
    from orss.services.run.plan import run_blur
    from orss.services.run.terrain import load_run_ground

    bundle = check.bundle
    angles = sun_angles(bundle.acquisition)
    if angles is None:
        return check.terrain
    camera = Camera.of(bundle.sensor, bundle.acquisition)
    try:
        return load_run_ground(
            bundle.expanded_scene,
            Path(root) / "documents" / _SCENE_DIR,
            camera,
            (min(angles[0], 89.9), angles[1]),
            mesh_bounds=check.mesh_bounds,
            margin_px=run_blur(bundle, camera).margin(camera.rows, camera.columns),
        ).surface
    except (OutsideTerrainError, FrameOutsideTerrainError, InvalidInstrumentParameterError):
        return check.terrain


def build_view(
    root: str | os.PathLike[str],
    *,
    scene: str | None = None,
    run: str | None = None,
    texture_px: int = DEFAULT_TEXTURE_PX,
    coarse: bool = False,
    loader: MeshLoader | None = None,
    spectra: SpectrumLookup | None = None,
) -> SceneView:
    """The view of a saved scene, or of a saved run's scene with its camera and sun.

    Raises:
        InvalidArgumentError: not exactly one of ``scene`` and ``run``.
        DocumentNotFoundError: no such document.
        SpecValidationError: the documents have errors; nothing is drawn.
        ViewTooLargeError: the scene is more than the view draws.
        MaterialLibraryBuilding: the scene needs the material library, which is being built
            in the background; ask again when :func:`material_library_warming` is false.
    """
    warm_material_library()
    revision = view_revision(root, scene=scene, run=run, texture_px=texture_px)
    loader = loader or file_mesh_loader(Path(root) / "documents" / _SCENE_DIR)

    def measured(scene: SceneSpec, *draws: Any) -> tuple[SpectrumLookup | None, str | None]:
        """The spectra to draw with, or why the configured pack was not read."""
        if spectra or not _uses_library(scene):
            return spectra, None
        if material_library_warming():
            raise MaterialLibraryBuilding
        pack, problem = configured_pack()
        return (None if pack is None else PackSpectra(pack, *draws)), problem

    if run is not None:
        check = check_project_run(root, run)
        bundle = check.bundle
        name = bundle.run.scene.path.rpartition("/")[2].removesuffix(".yaml")
        sun, notes = _run_sun(bundle.acquisition)
        lookup, pack_problem = measured(bundle.expanded_scene, *run_draws(bundle))
        return view_of(
            bundle.expanded_scene,
            name=name,
            run=run,
            revision=revision,
            mesh_bounds=check.mesh_bounds,
            scatter_ids=tuple(bundle.scene.scatter),
            table_ids=_table_ids(bundle.scene),
            camera=Camera.of(bundle.sensor, bundle.acquisition),
            sun=sun,
            geometry=check.geometry,
            loader=loader,
            spectra=lookup,
            pack_problem=pack_problem,
            texture_px=texture_px,
            coarse=coarse,
            notes=notes,
            terrain=_run_terrain(root, check),
        )
    assert scene is not None  # noqa: S101 - checked by view_revision
    text = get_document(root, "scene", scene).text
    result = check_text(text, kind="scene")
    spec = result.spec
    if not isinstance(spec, SceneSpec):
        raise SpecValidationError(result.errors)
    bounds, unreadable = read_mesh_extents(spec, Path(root) / "documents", _SCENE_DIR)
    tables, wrong = read_tables(spec, Path(root) / "documents", _SCENE_DIR)
    if wrong or (unreadable and spec.scatter):
        raise SpecValidationError([*unreadable, *wrong])
    sun, notes = _scene_sun(spec)
    expanded = expand_scatter(spec, bounds, tables)
    terrain = None
    if isinstance(expanded.ground, TerrainGround):
        terrain = load_terrain(
            expanded,
            Path(root) / "documents" / _SCENE_DIR,
            cover_m=terrain_cover(expanded, bounds),
            mesh_bounds=bounds,
        )
        notes = (
            *notes,
            "a run of fine pixels smooths the ground between the elevation posts, as this view "
            "of the scene does not: open a run to see its own ground",
        )
    lookup, pack_problem = measured(expanded)
    return view_of(
        expanded,
        name=scene,
        run=None,
        revision=revision,
        mesh_bounds=bounds,
        scatter_ids=tuple(spec.scatter),
        table_ids=_table_ids(spec),
        sun=sun,
        loader=loader,
        spectra=lookup,
        pack_problem=pack_problem,
        texture_px=texture_px,
        coarse=coarse,
        notes=notes,
        terrain=terrain,
    )
