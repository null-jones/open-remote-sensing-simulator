"""``scene.from_map``: the scene of a place and a run of it, written into a project (WP-2.10c).

The map is a file the project holds (:mod:`orss.services.place_map`), the box a
:class:`~orss.services.place_map.PlaceBox`. Built by the OpenStreetMap importer
(:mod:`orss.services.osm_scene`), the scene records the map file's hash, the box, seed and
options: the same input gives the same scene, byte for byte, on the same version of ORSS with
the same 3D models chosen from.

**All or nothing.** Everything is built and checked before anything is written. The scene
document is written last: it is what makes the scene exist, so a process that is killed while
writing leaves no scene that looks finished. What was written before it is taken away again if a
step fails or the job is cancelled; a run that a killed process left without its scene does not
stand in the way of the next attempt. A scene or run of the same name is left as it is unless
``replace`` is given; replacing adds a revision, so the one before can be restored.

**The first picture.** The camera looks at the point nearest the middle of the box where
something stands, from a height at which the picture is at least 150 m across, or half the
box's longer side if that is more.
"""

import contextlib
import math
import os
import signal
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

import orss
from orss._fsutil import atomic_write
from orss.atmosphere.sun import solar_position
from orss.errors import (
    InvalidJobParametersError,
    OrssError,
    PlaceMapError,
    SceneEmptyError,
    SceneTooLargeError,
    SpecValidationError,
    TargetExistsError,
    UnsafePathError,
)
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.common import MAX_SEED
from orss.services import file_lock
from orss.services.catalog import get_example
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner
from orss.services.models import published_assets, unfetched
from orss.services.osm_scene import BuilderOptions, BuiltScene, scene_from_extract
from orss.services.osm_scene.builder import select_features
from orss.services.place_map import (
    MAPS_FOLDER,
    KeptMap,
    PlaceBox,
    box_time,
    box_work,
    check_box_load,
    extension_of,
    load_map,
    map_path,
    maps_directory,
    write_credit,
)
from orss.services.projects import (
    delete_document,
    document_history,
    get_document,
    list_documents,
    open_project,
    restore_revision,
    save_document,
    save_run_before_scene,
)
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
SENSOR = "uav_multispectral"
"""The example sensor the run uses: a drone's five-band camera."""
MIN_ACROSS_M = 150.0
"""The least ground the first picture shows along its shorter side."""
ACROSS_OF_BOX = 0.5
"""Its share of the box's longer side, where that is more."""
_CLEARANCE_M = 60.0
_AUTHOR = "scene of a place"
_MESSAGE = "Made from a map file"
_OUTPUTS = (
    "radiance", "toa_reflectance", "surface_reflectance", "abundance", "shadow_fraction",
    "height", "instance_id", "material_id", "class_mask",
)  # fmt: skip

type Progress = Callable[[float, str], None]

_Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
_MapName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]


class PlaceParameters(BaseModel):
    """Parameters of ``scene.from_map``."""

    model_config = ConfigDict(extra="forbid")

    map: _MapName = Field(
        description="A map file of the project: its name under documents/scenes/maps."
    )
    box: PlaceBox = Field(
        description="The place: its corners, or its centre with a size (300 m by default)."
    )
    seed: int = Field(default=1, ge=0, le=MAX_SEED, description="Seed of what is assumed.")
    name: _Name = Field(default="place", description="Name of the scene and of its run.")
    options: BuilderOptions = Field(
        default_factory=BuilderOptions, description="The importer's options."
    )
    replace: bool = Field(
        default=False, description="Replace a scene and run of this name (they keep their history)."
    )
    sensor_altitude_m: float | None = Field(
        default=None,
        ge=30,
        le=5000,
        description="Height of the run's camera above the ground; left out, one is chosen so that "
        "the picture is at least 150 m across.",
    )


class Camera(BaseModel):
    """What the run's camera was given."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_altitude_m: float = Field(description="Height above the ground.")
    scene_centre_offset_m: tuple[float, float] = Field(
        description="Where it looks, east and north of the middle of the box."
    )
    image_width_m: float = Field(description="Ground across the picture.")
    image_height_m: float = Field(description="Ground from its top to its bottom.")
    note: str = Field(description="The same in one sentence.")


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
    models_missing: int = Field(description="3D models still to be fetched before a run.")
    models_missing_bytes: int


def _check_free(root: str, name: str, replace: bool) -> None:
    """Refuse a scene or run name that is taken."""
    if replace:
        return
    for kind in ("scene", "run"):
        if kind == "run" and _left_over(root, name):
            continue
        if any(d.name == name for d in list_documents(root, kind).documents):
            raise TargetExistsError(
                f"name: the project has a {kind} {name!r} already, which is not overwritten; "
                "give another name, or replace: true to make a new revision of it"
            )


def _left_over(root: str, name: str) -> bool:
    """Whether the run of this name is one that a killed job wrote and no one has touched since:
    it has no scene."""
    if _head(root, "scene", name) is not None or _head(root, "run", name) is None:
        return False
    head = document_history(root, "run", name, limit=1).revisions[0]
    return head.author == _AUTHOR and head.message == _MESSAGE


def _head(root: str, kind: str, name: str) -> int | None:
    if not any(d.name == name for d in list_documents(root, kind).documents):
        return None
    return document_history(root, kind, name, limit=1).revisions[0].number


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


def _summer_sun(latitude: float, longitude: float) -> tuple[datetime, dict[str, object]]:
    """10:30 local mean solar time on 21 June, in the south 21 December, in UTC."""
    month = 6 if latitude >= 0 else 12
    local = datetime(2024, month, 21, 10, 30, tzinfo=timezone.utc)  # noqa: UP017
    moment = (local - timedelta(hours=longitude / 15)).replace(microsecond=0)
    position = solar_position(moment, latitude, longitude, 0.0)
    return moment, {
        "type": "angles",
        "solar_zenith_deg": round(float(position.solar_zenith_deg), 2),
        "solar_azimuth_deg": round(float(position.solar_azimuth_deg), 2),
    }


def _run_document(
    name: str, moment: datetime, latitude: float, longitude: float, camera: Camera, seed: int
) -> dict[str, object]:
    return {
        "kind": "run",
        "schema_version": 0,
        "metadata": {"name": "Scene of a place, drone view"},
        "scene": {"path": f"scenes/{name}.yaml"},
        "sensor": {"path": f"sensors/{SENSOR}.yaml"},
        "atmosphere": {"preset": "midlatitude_summer_clear"},
        "acquisition": {
            "time_utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "place": {
                "latitude_deg": round(latitude, 7),
                "longitude_deg": round(longitude, 7),
            },
            "view_zenith_deg": 0,
            "view_azimuth_deg": 0,
            "sensor_altitude_m": camera.sensor_altitude_m,
            "scene_centre_offset_m": list(camera.scene_centre_offset_m),
        },
        "seed": seed,
        "outputs": list(_OUTPUTS),
    }


def _framing(root: str) -> tuple[float, float]:
    """Ground width and height of the picture per metre of altitude, looking straight down,
    with the project's drone camera, or the example's if the project has none that says."""
    texts = [get_example("sensor", SENSOR).text]
    if _head(root, "sensor", SENSOR) is not None:
        texts.insert(0, get_document(root, "sensor", SENSOR).text)
    for text in texts:
        with contextlib.suppress(yaml.YAMLError, KeyError, TypeError, ValueError):
            camera = yaml.safe_load(text)["camera"]
            pitch_mm = float(camera["pixel_pitch_um"]) / 1000
            focal_mm = float(camera["focal_length_mm"])
            width = int(camera["columns"]) * pitch_mm / focal_mm
            height = int(camera["rows"]) * pitch_mm / focal_mm
            if width > 0 and height > 0:
                return width, height
    raise PlaceMapError(f"the sensor {SENSOR} of the project is not a frame camera")


def _nearest_of_ring(ring: Sequence[Sequence[float]]) -> tuple[float, float]:
    """The point of a polygon nearest the origin: the origin itself if it is inside."""
    best, inside = (math.inf, 0.0, 0.0), False
    for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = min(max(-(ax * dx + ay * dy) / length, 0.0), 1.0) if length else 0.0
        x, y = ax + t * dx, ay + t * dy
        best = min(best, (math.hypot(x, y), x, y))
        if (ay > 0) != (by > 0) and ax - ay * dx / dy > 0:
            inside = not inside
    return (0.0, 0.0) if inside else (best[1], best[2])


def _aim(document: Mapping[str, Any]) -> tuple[float, float] | None:
    """Where something stands nearest the middle, or ``None`` for bare ground."""
    found: tuple[float, float, float] | None = None
    for entry in document["objects"].values():
        geometry = entry["geometry"]
        placed = entry.get("transform", {}).get("translation_m")
        if placed is not None:  # its shape is round this point
            x, y = placed[:2]
        else:
            x, y = _nearest_of_ring(geometry["outer_m"])
        here = (math.hypot(x, y), x, y)
        if found is None or here < found:
            found = here
    return None if found is None else (round(found[1], 1), round(found[2], 1))


def _camera(
    root: str,
    document: Mapping[str, Any],
    box_side_m: float,
    altitude_m: float | None,
) -> Camera:
    width, height = _framing(root)
    aim = _aim(document)
    if altitude_m is None:
        across = max(MIN_ACROSS_M, ACROSS_OF_BOX * box_side_m)
        tops = [
            o["geometry"]["top_m"]
            for o in document["objects"].values()
            if o["geometry"]["type"] == "extruded_polygon"
        ]
        needed = max(across / min(width, height), max(tops, default=0.0) + _CLEARANCE_M)
        altitude_m = float(math.ceil(needed / 10) * 10)
    offset = aim or (0.0, 0.0)
    looks = (
        "at the middle of the box, where nothing stands"
        if aim is None
        else "at the middle of the box"
        if offset == (0.0, 0.0)
        else f"{offset[0]:g} m east and {offset[1]:g} m north of the middle of the box, at the "
        "nearest thing that stands"
    )
    return Camera(
        sensor_altitude_m=altitude_m,
        scene_centre_offset_m=offset,
        image_width_m=round(width * altitude_m, 1),
        image_height_m=round(height * altitude_m, 1),
        note=(
            f"The camera is {altitude_m:g} m up and looks {looks}; the picture covers "
            f"{width * altitude_m:.0f} x {height * altitude_m:.0f} m."
        ),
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
            for o in document["objects"].values()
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


def _counts(document: Mapping[str, Any]) -> dict[str, int]:
    """How many things of each class: the parts of a building or a hedge count once."""
    words = {
        "building": "buildings", "vehicle": "cars", "tree": "trees", "shrub": "hedges and shrubs",
        "pole": "lamps",
    }  # fmt: skip
    found: dict[str, set[int]] = {}
    for entry in document["objects"].values():
        label = entry.get("semantic_class", "other")
        found.setdefault(words.get(label, label), set()).add(entry["instance_id"])
    return {key: len(ids) for key, ids in sorted(found.items())}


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


@contextlib.contextmanager
def _uninterrupted() -> Iterator[None]:
    """Ignore a request to end while files are written: the job runner kills the process two
    seconds later, which is far longer than writing takes."""
    if threading.current_thread() is not threading.main_thread() or os.name == "nt":
        yield
        return
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


@dataclass
class _Written:
    """What a job has put into the project, so that it can be taken out again."""

    root: str
    files_before: frozenset[Path]
    documents: list[tuple[str, str, int | None]]
    """``(kind, name, revision before)`` of the documents it saved."""

    @property
    def scenes(self) -> Path:
        return Path(self.root) / "documents" / "scenes"

    def remove(self) -> None:
        for kind, name, previous in reversed(self.documents):
            with contextlib.suppress(OrssError):
                if previous is None:
                    delete_document(self.root, kind, name)
                else:
                    restore_revision(
                        self.root, kind, name, previous,
                        base_revision=_head(self.root, kind, name), author=_AUTHOR,
                        message="Restored: the new one could not be written whole",
                    )  # fmt: skip
        # model files another saved scene names are left
        texts = ""
        for path in self.scenes.glob("*.yaml"):
            with contextlib.suppress(OSError):
                texts += path.read_text(encoding="utf-8", errors="replace")
        for path in _files(self.scenes) - self.files_before:
            folder = path.parent.relative_to(self.scenes).as_posix()
            if folder.startswith("assets/") and f"{folder}/" in texts:
                continue
            with contextlib.suppress(OSError):
                path.unlink()
        for name in ("assets", MAPS_FOLDER):
            _prune(self.scenes / name)


def _files(folder: Path) -> set[Path]:
    """The model files and maps below ``folder``."""
    found: set[Path] = set()
    for name in ("assets", MAPS_FOLDER):
        for base, _, names in os.walk(folder / name):
            found.update(Path(base) / n for n in names)
    return found


def _prune(folder: Path) -> None:
    """Remove ``folder`` and those below it if they are empty."""
    for base, _, _ in sorted(os.walk(folder), reverse=True):
        with contextlib.suppress(OSError):
            Path(base).rmdir()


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
    _check_free(root, name, parameters.replace)

    report(0.05, "Reading the map")
    loaded = load_map(root, parameters.map)
    check()
    report(0.2, "Looking at what is in the box")
    bbox = parameters.box.bbox()
    try:
        selection = select_features(loaded.extract, bbox, options)
    except SceneEmptyError as exc:
        raise SceneEmptyError(f"{exc}. Move the box to where the map holds data") from None
    check_box_load(selection)
    check()

    found = len(selection.features.buildings)
    report(0.35, f"Building the scene: {found} buildings, roads and ground")
    library, models = _library()
    if library is None:
        options = options.model_copy(update={"occupancy": 0.0})
    try:
        built = scene_from_extract(loaded.extract, bbox, parameters.seed, options, library)
        if _box_cars(built):  # a library without vehicle models: no cars rather than boxes
            options = options.model_copy(update={"occupancy": 0.0})
            check()
            built = scene_from_extract(loaded.extract, bbox, parameters.seed, options, library)
    except SceneTooLargeError as exc:
        width, height = parameters.box.shrunk().size_m()
        raise SceneTooLargeError(
            f"{exc}. Shrink the box to about {width:.0f} x {height:.0f} m round the same middle"
        ) from None
    except OrssError as exc:
        raise path_free(exc) from None
    check()

    report(0.7, "Checking the scene")
    south, west, north, east = bbox
    latitude, longitude = (south + north) / 2, (west + east) / 2
    moment, sun = _summer_sun(latitude, longitude)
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
    camera = _camera(root, document, max(parameters.box.size_m()), parameters.sensor_altitude_m)
    run = _run_document(name, moment, latitude, longitude, camera, parameters.seed)
    sensor = get_example("sensor", SENSOR).text
    previous = {kind: _head(root, kind, name) for kind in ("scene", "run")}
    checked = save_document(
        root, "scene", name, document, base_revision=previous["scene"], author=_AUTHOR,
        dry_run=True,
    )  # fmt: skip
    if not checked.valid:
        if all(i.code == "too_large" for i in checked.issues if i.severity == "error"):
            raise SceneTooLargeError(
                "the scene of this box is larger than a document may be: use a smaller box"
            )
        raise SpecValidationError(list(checked.issues))  # type: ignore[arg-type]
    check()

    report(0.8, "Saving the scene")
    written = _commit(
        root, name, document, run, sensor, loaded.kept, loaded.data, kept, library,
        parameters.replace, check,
    )  # fmt: skip
    report(1.0, "Done")

    buildings, guessed, levels = _heights(document)
    missing = unfetched(document, library, Path(root) / "documents" / "scenes")
    provenance = document["provenance"]
    width, height = parameters.box.size_m()
    return PlaceResult(
        scene=name,
        run=name,
        sensor=SENSOR,
        replaced=written,
        map=kept,
        map_sha256=loaded.kept.sha256,
        map_time=loaded.kept.map_time,
        bbox_deg=(south, west, north, east),
        width_m=round(width, 1),
        height_m=round(height, 1),
        seed=parameters.seed,
        camera=camera,
        models_note=note,
        objects=_counts(document),
        buildings=buildings,
        heights_guessed=guessed,
        heights_from_levels=levels,
        assumed=built.summary,
        simplified=built.given_up,
        credit=(
            f"{provenance['attribution']} ({provenance['licence']}, {provenance['licence_url']})"
        ),
        models_missing=len(missing.models),
        models_missing_bytes=missing.total_bytes,
    )


def _commit(
    root: str,
    name: str,
    document: Mapping[str, Any],
    run: Mapping[str, object],
    sensor: str,
    kept: KeptMap,
    data: bytes,
    kept_name: str,
    library: AssetLibrary | None,
    replace: bool,
    check: Callable[[], None],
) -> bool:
    """Write everything, or nothing: whether a scene or run of the name was replaced."""
    cache = Path(root) / "cache"
    cache.mkdir(exist_ok=True)
    scenes = Path(root) / "documents" / "scenes"

    def waiting(_owner: str) -> None:
        check()

    with file_lock.held(cache / "place.lock", waiting, remove=True), _uninterrupted():
        check()
        _check_free(root, name, replace)  # another job may have taken the name meanwhile
        maps = maps_directory(root, create=True)
        for part in (scenes, scenes / "assets"):
            if part.is_symlink():
                raise UnsafePathError(f"{part.name} is a link; nothing is written")
        written = _Written(root, frozenset(_files(scenes)), [])
        previous = {kind: _head(root, kind, name) for kind in ("scene", "run")}
        leftover = _left_over(root, name)
        try:
            with contextlib.suppress(TargetExistsError):
                atomic_write(maps, kept_name, data, overwrite=False)
            write_credit(maps)
            if library is not None:
                # published models that are not here yet are left out; a run says so
                install_assets(document, library, scenes, skip_missing=True)
            check()
            if _head(root, "sensor", SENSOR) is None:
                save_document(root, "sensor", SENSOR, sensor, author=_AUTHOR, message=_MESSAGE)
                written.documents.append(("sensor", SENSOR, None))
            for kind, content in (("run", run), ("scene", document)):  # the scene last
                if kind == "run":
                    result = save_run_before_scene(
                        root, name, content, name, document, base_revision=previous[kind],
                        author=_AUTHOR, message=_MESSAGE,
                    )  # fmt: skip
                else:
                    result = save_document(
                        root, kind, name, content, base_revision=previous[kind], author=_AUTHOR,
                        message=_MESSAGE,
                    )  # fmt: skip
                if not result.valid:
                    raise SpecValidationError(list(result.issues))  # type: ignore[arg-type]
                if result.created:
                    written.documents.append((kind, name, previous[kind]))
        except BaseException:
            written.remove()
            raise
    return previous["scene"] is not None or (previous["run"] is not None and not leftover)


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


_ESTIMATE_READS_BYTES = 16 * 1024 * 1024
"""A larger map is not read at submit: its size gives the estimate."""


def estimate_place(
    parameters: PlaceParameters, root: str | None = None, inputs: object = ()
) -> CostEstimate:
    """The time of the job from what the box holds, as a range, with a warning when it may
    pass a minute. Without the map (no project, a large or unreadable file) the range is that
    of anything from an empty box to a full one of this area."""
    width, height = parameters.box.size_m()
    if root is not None:
        with contextlib.suppress(OrssError, OSError):
            if map_path(root, parameters.map).stat().st_size <= _ESTIMATE_READS_BYTES:
                extract = load_map(root, parameters.map).extract
                options = parameters.options.model_copy(update={"allow_empty": True})
                work = box_work(select_features(extract, parameters.box.bbox(), options))
                found = box_time(work, max(width, height))
                basis = (
                    "what the box holds (outline points, outlines, mapped trees), from timings "
                    "of one town. Trees planted in woods and gardens are not counted."
                )
                return CostEstimate(
                    time_s=found.low_s,
                    time_max_s=found.high_s,
                    confidence="low",
                    basis=" ".join(filter(None, [found.warning, basis])),
                )
    share = width * height / 600**2
    return CostEstimate(
        time_s=2.0,
        time_max_s=round(5.0 + 90.0 * share),
        confidence="low",
        basis="the box's area only: the map was not read",
    )


def admit_place(
    parameters: PlaceParameters, estimate: CostEstimate | None, root: str | None
) -> None:
    """Refuse at submit what the job would refuse anyway, without reading the map."""
    if root is None:
        return
    field = "map"
    try:
        map_path(root, parameters.map)
        field = "name"
        _check_free(root, parameters.name, parameters.replace)
    except (PlaceMapError, TargetExistsError) as exc:
        raise InvalidJobParametersError(str(exc), field_errors=[(field, str(exc))]) from None


_SPEC = OperationSpec(
    name=PLACE_OPERATION,
    function="orss.services.place_job:place_job",
    parameters="orss.services.place_job:PlaceParameters",
    result="orss.services.place_job:PlaceResult",
    estimator="orss.services.place_job:estimate_place",
    estimate_reads_project=True,
    admit="orss.services.place_job:admit_place",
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
        cancel_grace_s=1.0,
    )


def register_place_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``scene.from_map`` in ``registry``; safe to call twice."""
    if PLACE_OPERATION not in registry.names():
        registry.register(_SPEC)
