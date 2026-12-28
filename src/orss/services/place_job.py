"""``scene.from_map``: the scene of a place and a run of it, written into a project (WP-2.10c).

The map is a file the project holds (:mod:`orss.services.place_map`), the box a
:class:`~orss.services.place_map.PlaceBox`. Built by the OpenStreetMap importer
(:mod:`orss.services.osm_scene`), the scene records the map file's hash, the box, seed and
options: the same input gives the same scene, byte for byte, on the same version of ORSS with
the same 3D models chosen from.

What is asked and answered at submit is in :mod:`orss.services.place_request`, the run and its
camera in :mod:`orss.services.place_camera`, and writing, all or nothing, in
:mod:`orss.services.place_commit`. A scene or run of the same name is left as it is unless
``replace`` is given; replacing adds a revision, so the one before can be restored.
"""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

import orss
from orss.errors import (
    JobCancelledError,
    OrssError,
    SceneEmptyError,
    SceneTooLargeError,
    SpecValidationError,
)
from orss.osm import limits as osm_limits
from orss.scene.recipes.assets import AssetLibrary
from orss.services.catalog import get_example
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner
from orss.services.models import published_assets, unfetched
from orss.services.osm_scene import BuiltScene, scene_from_extract
from orss.services.osm_scene.builder import select_features
from orss.services.place_camera import Camera, camera_for, run_document, summer_sun
from orss.services.place_commit import commit
from orss.services.place_crop import near_box
from orss.services.place_map import MAPS_FOLDER, check_box_load, extension_of, load_map
from orss.services.place_request import (
    AUTHOR,
    MESSAGE,
    SENSOR,
    PlaceParameters,
    check_free,
    head,
)
from orss.services.projects import open_project, save_document
from orss.services.recipes import (
    asset_library,
    library_directories,
    path_free,
    published_wanted,
)

__all__ = [
    "PLACE_OPERATION",
    "PlaceParameters",
    "PlaceResult",
    "make_place_scene",
    "place_job",
    "register_place_operation",
    "start_place_scene",
]

PLACE_OPERATION = "scene.from_map"
_MOST_WARNINGS = 10
_STAGES = {
    "buildings": 0.35,
    "car parks": 0.4,
    "ground and roads": 0.45,
    "parked cars": 0.5,
    "trees, hedges and lamps": 0.55,
    "checking it against the limits of a scene": 0.62,
}

type Progress = Callable[[float, str], None]


class PlaceResult(BaseModel):
    """What was made and what in it is assumed. No text of the map is in it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scene: str
    run: str
    sensor: str
    replaced: bool
    map: str = Field(description="The kept map file, under documents/scenes/maps.")
    map_sha256: str
    map_time: str | None
    bbox_deg: tuple[float, float, float, float] = Field(description="South, west, north, east.")
    width_m: float
    height_m: float
    seed: int
    camera: Camera
    models_note: str | None = Field(
        description="Which things are simple shapes or left out for want of 3D models."
    )
    objects: dict[str, int] = Field(
        description="Things in the scene by class (buildings, cars, trees, hedges, lamps)."
    )
    heights_guessed: int = Field(
        description="Buildings whose height the map does not give (neither height nor levels)."
    )
    heights_from_levels: int = Field(description="Buildings whose height is levels times 3 m.")
    buildings: int
    assumed: tuple[str, ...] = Field(description="What is assumed and left out, a few lines.")
    simplified: tuple[str, ...] = Field(
        description="Detail given up to fit the limits of a scene; empty if built in full."
    )
    credit: str
    warnings: tuple[str, ...] = Field(
        description="What saving the run and the scene warned of, the first few."
    )
    models_missing: int = Field(description="3D models still to be fetched before a run.")
    models_missing_bytes: int


def _library() -> tuple[AssetLibrary | None, str]:
    """The 3D models to choose from and what the record says of them."""
    try:
        own = bool(library_directories())
        library = asset_library()
        public = published_wanted() and published_assets() is not None
    except OrssError as exc:
        raise path_free(exc) from None
    if library is None:
        return None, "none"
    parts = [w for w, there in (("published", public), ("the user's own", own)) if there]
    return library, " and ".join(parts)


def _box_cars(built: BuiltScene) -> bool:
    """Whether any vehicle of the scene is a plain shape rather than a model."""
    return any(
        o.get("semantic_class") == "vehicle" and o["geometry"]["type"] != "mesh"
        for o in built.document["objects"].values()
        if "geometry" in o
    )


_GET_MODELS = "get them with `orss data get models`"


def _models_note(
    document: Mapping[str, Any], library: AssetLibrary | None, cars: bool
) -> str | None:
    """One sentence on what is a simple shape or missing for want of 3D models."""
    words = {"tree": "trees", "pole": "street lamps"}
    simple = sorted(
        {
            words[o["semantic_class"]]
            for o in [
                *document["objects"].values(),
                *(c for e in document.get("scatter", {}).values() for c in e["choices"]),
            ]
            if o.get("semantic_class") in words and o["geometry"]["type"] != "mesh"
        },
        reverse=True,
    )
    parts = []
    if simple:
        parts.append(f"{' and '.join(simple)} are simple shapes")
    if cars:
        parts.append("there are no cars")
    if not parts:
        return None
    why = "no 3D models are here" if library is None else "the 3D models here do not include them"
    said = " and ".join(parts)
    return f"{said[0].upper()}{said[1:]} because {why}; {_GET_MODELS}."


def _counts(document: Mapping[str, Any], strewn: Mapping[str, int]) -> dict[str, int]:
    """How many things of each class: the parts of a building or a hedge count once, and the
    copies strewn in woods and gardens about as many as expected."""
    words = {
        "building": "buildings", "vehicle": "cars", "tree": "trees", "shrub": "hedges and shrubs",
        "pole": "lamps",
    }  # fmt: skip
    found: dict[str, set[int]] = {}
    for entry in document["objects"].values():
        label = entry.get("semantic_class", "other")
        found.setdefault(words.get(label, label), set()).add(entry["instance_id"])
    counts = {key: len(ids) for key, ids in found.items()}
    for label, number in strewn.items():
        key = words.get(label, label)
        counts[key] = counts.get(key, 0) + number
    return dict(sorted(counts.items()))


def _heights(document: Mapping[str, Any]) -> tuple[int, int, int]:
    """``(buildings, heights guessed, heights from levels)``."""
    record = document["provenance"]["objects"]
    total = guessed = levels = 0
    for name, entry in document["objects"].items():
        if entry.get("semantic_class") != "building" or not name.startswith("building_"):
            continue
        assumed = record.get(name, {}).get("assumed", ())
        total += 1
        guessed += "height" in assumed
        levels += "level height" in assumed
    return total, guessed, levels


def make_place_scene(
    root: str | os.PathLike[str],
    parameters: PlaceParameters,
    *,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> PlaceResult:
    """Build the scene of a box of a kept map and write it, its run and, if the project has
    none, its sensor. See the module docstring for what is written when it fails.

    Raises:
        TargetExistsError: a scene or run of the name exists and ``replace`` is false.
        PlaceMapError, OsmError: the map file.
        SceneEmptyError: nothing is mapped in the box.
        SceneTooLargeError: more is mapped than a scene can hold; a smaller box helps.
        JobCancelledError: as ``check_cancelled`` raises it.
    """
    root = os.fspath(root)
    report: Progress = progress or (lambda fraction, stage: None)
    check = check_cancelled or (lambda: None)
    open_project(root)
    name, options = parameters.name, parameters.options
    check_free(root, name, parameters.replace)

    report(0.05, "Reading the map")
    loaded = load_map(root, parameters.map)
    check()
    report(0.2, "Looking at what is in the box")
    bbox = parameters.box.bbox()
    extract = near_box(loaded.extract, bbox)  # or the areas of a whole town are counted
    try:
        selection = select_features(
            extract, bbox, options, max_area_edges=osm_limits.MAX_BOX_AREA_EDGES
        )
    except SceneEmptyError as exc:
        raise SceneEmptyError(f"{exc}. Move the box to where the map holds data") from None
    check_box_load(selection)
    check()

    found = len(selection.features.buildings)
    report(0.35, f"Building the scene: {found} buildings, roads and ground")
    reached = 0.35

    def step(stage: str) -> None:
        nonlocal reached
        check()
        reached = max(reached, _STAGES.get(stage, reached))
        report(reached, f"Building the scene: {stage}")

    library, models = _library()
    if library is None:
        options = options.model_copy(update={"occupancy": 0.0})
    try:
        built = scene_from_extract(extract, bbox, parameters.seed, options, library, step=step)
        if _box_cars(built):  # a library without vehicle models: no cars rather than boxes
            options = options.model_copy(update={"occupancy": 0.0})
            check()
            built = scene_from_extract(extract, bbox, parameters.seed, options, library, step=step)
    except SceneTooLargeError as exc:
        width, height = parameters.box.shrunk().size_m()
        raise SceneTooLargeError(
            f"{exc}. Shrink the box to about {width:.0f} x {height:.0f} m round the same middle"
        ) from None
    except JobCancelledError:
        raise
    except OrssError as exc:
        raise path_free(exc) from None
    check()

    report(0.7, "Checking the scene")
    south, west, north, east = bbox
    latitude, longitude = (south + north) / 2, (west + east) / 2
    moment, sun = summer_sun(latitude, longitude)
    kept = f"{loaded.kept.sha256}.{extension_of(loaded.data)}"
    document = built.document
    document["sun"] = sun
    document["provenance"]["build"] = {
        "map_file": f"{MAPS_FOLDER}/{kept}",
        "map_sha256": loaded.kept.sha256,
        "bbox_deg": [south, west, north, east],
        "seed": parameters.seed,
        "options": options.model_dump(mode="json", exclude_defaults=True),
        "builder": f"orss {orss.__version__}",
        "models": models,
    }
    note = _models_note(
        document,
        library,
        cars=options.occupancy == 0 and parameters.options.occupancy > 0
        and any(a.category == "parking" for a in selection.features.areas),
    )  # fmt: skip
    if note:
        document["metadata"]["description"] += "\n" + note
    camera = camera_for(
        root, selection.features, selection.rect_m, document, parameters.sensor_altitude_m
    )
    run = run_document(name, moment, latitude, longitude, camera, parameters.seed)
    sensor = get_example("sensor", SENSOR).text
    checked = save_document(
        root, "scene", name, document, base_revision=head(root, "scene", name), author=AUTHOR,
        message=MESSAGE, dry_run=True,
    )  # fmt: skip
    if not checked.valid:
        if all(i.code == "too_large" for i in checked.issues if i.severity == "error"):
            raise SceneTooLargeError(
                "the scene of this box is larger than a document may be: use a smaller box"
            )
        raise SpecValidationError(list(checked.issues))  # type: ignore[arg-type]
    check()

    report(0.8, "Saving the scene")
    written = commit(
        root, name, document, run, sensor, loaded.data, kept, library, parameters.replace, check
    )
    report(1.0, "Done")

    buildings, guessed, levels = _heights(document)
    missing = unfetched(document, library, Path(root) / "documents" / "scenes")
    provenance = document["provenance"]
    width, height = parameters.box.size_m()
    return PlaceResult(
        scene=name,
        run=name,
        sensor=SENSOR,
        replaced=written.replaced,
        map=kept,
        map_sha256=loaded.kept.sha256,
        map_time=loaded.kept.map_time,
        bbox_deg=(south, west, north, east),
        width_m=round(width, 1),
        height_m=round(height, 1),
        seed=parameters.seed,
        camera=camera,
        models_note=note,
        objects=_counts(document, built.strewn),
        buildings=buildings,
        heights_guessed=guessed,
        heights_from_levels=levels,
        assumed=built.summary,
        simplified=built.given_up,
        credit=(
            f"{provenance['attribution']} ({provenance['licence']}, {provenance['licence_url']})"
        ),
        warnings=written.warnings[:_MOST_WARNINGS],
        models_missing=len(missing.models),
        models_missing_bytes=missing.total_bytes,
    )


# ------------------------------------------------------------------------------ the job


def place_job(parameters: PlaceParameters, context: JobContext) -> PlaceResult:
    """Run :func:`make_place_scene` for a job of a project."""
    assert context.output_dir is not None  # noqa: S101 - a project job has one
    root = context.output_dir.parent.parent
    return make_place_scene(
        root,
        parameters,
        progress=context.progress.report,
        check_cancelled=context.cancel.raise_if_cancelled,
    )


_SPEC = OperationSpec(
    name=PLACE_OPERATION,
    function="orss.services.place_job:place_job",
    parameters="orss.services.place_job:PlaceParameters",
    result="orss.services.place_job:PlaceResult",
    estimator="orss.services.place_request:estimate_place",
    admit="orss.services.place_request:admit_place",
    estimate_reads_project=True,
    cancel_grace_s=1.0,
    description=(
        "Make the scene of a place, and a run of it, from a map file of the project "
        "(documents/scenes/maps) and a box of at most 600 m a side. Uses no network."
    ),
)


def start_place_scene(
    runner: JobRunner,
    parameters: PlaceParameters,
    *,
    project: str | None = None,
    project_root: str | os.PathLike[str] | None = None,
) -> JobStatus:
    """Submit ``scene.from_map`` for a project given by slug or, in a library, by folder. A
    cancelled job ends within a few seconds, whatever it is doing."""
    return runner.submit(
        PLACE_OPERATION,
        parameters.model_dump(mode="json", exclude_unset=True),
        project=project,
        project_root=project_root,
        label="Scene of a place",
    )


def register_place_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``scene.from_map`` in ``registry``; safe to call twice."""
    if PLACE_OPERATION not in registry.names():
        registry.register(_SPEC)
