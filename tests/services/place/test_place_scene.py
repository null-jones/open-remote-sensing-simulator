"""WP-2.10c package 2 (tests named wp210c2): the scene of a place from a map file of a project,
built as a job. The maps are small and invented (:mod:`tests.services.place.small_map`)."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from tests.scene.recipes import fake_library
from tests.scene.recipes.fake_library import make_library
from tests.services.place.small_map import ORIGIN, Map, hamlet

from orss.errors import (
    DocumentEditedError,
    InvalidJobParametersError,
    JobCancelledError,
    OsmError,
    SceneEmptyError,
    SceneTooLargeError,
    TargetExistsError,
)
from orss.services import place_commit, place_job, place_map
from orss.services.geometry.run import check_project_run
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.material_classes import class_catalog
from orss.services.place_job import (
    PlaceParameters,
    make_place_scene,
    register_place_operation,
    start_place_scene,
)
from orss.services.place_map import PlaceBox, keep_map, summarise_place
from orss.services.projects import (
    create_project,
    document_history,
    get_document,
    list_documents,
    save_document,
)
from orss.services.projects.content import canonical_form, meaning_hash
from orss.services.specs.documents import check_text
from orss.specs.hashing import INPUT_HASH, hashed_form

BOX = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=200, height_m=200)


@pytest.fixture(autouse=True)
def _published_models(_no_asset_library: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The published models are chosen from, as for a person (none is fetched)."""
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


def kept(project: Path, data: bytes, filename: str = "area.osm") -> str:
    source = project.parent / filename
    source.write_bytes(data)
    return keep_map(project, source).name


@pytest.fixture
def town(project: Path) -> str:
    return kept(project, hamlet().xml())


def parameters(map_name: str, **changes: Any) -> PlaceParameters:
    return PlaceParameters(**{"map": map_name, "box": BOX, "seed": 3, **changes})


def state(project: Path) -> dict[str, str]:
    """Every file of the project but the job state and lock folder, with its hash."""
    return {
        path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(project.rglob("*"))
        if path.is_file()
    }


def names(project: Path) -> list[str]:
    return [
        f"{kind}:{d.name}"
        for kind in ("scene", "run", "sensor")
        for d in list_documents(project, kind).documents
    ]


def scene_of(project: Path, name: str = "place") -> dict[str, Any]:
    return yaml.safe_load(get_document(project, "scene", name).text)


# ---------------------------------------------------------------------------- the box


@pytest.mark.parametrize(
    ("values", "said"),
    [
        ({"latitude_deg": 52, "longitude_deg": 5, "width_m": 700}, "above the limit of 600 m"),
        ({"latitude_deg": 52, "longitude_deg": 5, "height_m": 601}, "above the limit of 600 m"),
        ({"south_deg": 52, "west_deg": 5, "north_deg": 52.01, "east_deg": 5.01}, "limit of 600"),
        ({"south_deg": -80, "west_deg": -170, "north_deg": 80, "east_deg": 170}, "limit of 600"),
        ({"latitude_deg": 52, "longitude_deg": 5, "width_m": 50}, "below the smallest box"),
        ({"latitude_deg": 52}, "either the four corners"),
        ({"latitude_deg": 52, "longitude_deg": 5, "south_deg": 52}, "either the four corners"),
        ({"south_deg": 52.01, "west_deg": 5, "north_deg": 52, "east_deg": 5.01}, "south_deg"),
        ({"latitude_deg": 0, "longitude_deg": 180}, "180th meridian"),
    ],
)
def test_wp210c2_ac4_a_box_that_cannot_be_built_is_refused_with_the_reason(
    values: dict[str, float], said: str
) -> None:
    with pytest.raises(ValidationError, match=said):
        PlaceBox(**values)


@pytest.mark.parametrize("latitude", [0.0, 52.0, -70.0])
def test_wp210c2_a_box_is_300_m_unless_said_and_600_m_at_most(latitude: float) -> None:
    default = PlaceBox(latitude_deg=latitude, longitude_deg=5)
    largest = PlaceBox(latitude_deg=latitude, longitude_deg=5, width_m=600, height_m=600)
    # 0.5 m: the corners are rounded to 1e-7 degree, about a centimetre
    assert default.size_m() == pytest.approx((300, 300), abs=0.5)
    assert largest.size_m() == pytest.approx((600, 600), abs=0.5)
    south, west, north, east = largest.bbox()
    again = PlaceBox(south_deg=south, west_deg=west, north_deg=north, east_deg=east)
    assert again.bbox() == largest.bbox()
    small = largest.shrunk()
    assert small.size_m() == pytest.approx((420, 420), abs=0.5)
    assert small.centre() == pytest.approx(largest.centre(), abs=1e-6)
    smallest = PlaceBox(latitude_deg=latitude, longitude_deg=5, width_m=110, height_m=110)
    assert smallest.shrunk().size_m() == pytest.approx((100, 100), abs=0.5)


# ------------------------------------------------------------------ AC1: the summary

STEPS = 40_000
"""Most Python function calls of a summary of the small map (it takes about a third of this;
building its scene takes more than ten times as many)."""


def _calls(work: Any) -> int:
    count = 0

    def profile(frame: object, event: str, arg: object) -> None:
        nonlocal count
        count += event == "call"

    before = sys.getprofile()
    sys.setprofile(profile)
    try:
        work()
    finally:
        sys.setprofile(before)
    return count


def test_wp210c2_ac1_a_summary_counts_without_building_in_under_the_stated_steps(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = state(project)
    summarise_place(project, town, BOX)  # imports and caches are not the summary's steps

    def build(*args: object, **kwargs: object) -> None:
        raise AssertionError("a summary builds no scene")

    monkeypatch.setattr("orss.services.osm_scene.builder.build_scene", build)
    monkeypatch.setattr("orss.services.osm_scene.builder._build", build)
    steps = _calls(lambda: summarise_place(project, town, BOX))
    assert steps < STEPS
    summary = summarise_place(project, town, BOX)
    assert (summary.buildings, summary.heights_guessed, summary.heights_from_levels) == (6, 4, 1)
    assert summary.counts["mapped trees"] == 4
    assert summary.counts["street lamps"] == 1
    assert summary.counts["parking areas"] == 1
    assert summary.counts["water areas"] == 1
    assert summary.counts["hedges"] == 1
    assert summary.counts["walls and fences"] == 1
    # the road is 180 m and the box 200 m; the aisle 40 m; the footway 75 m
    assert summary.road_km == pytest.approx(0.220, abs=0.002)
    assert summary.path_km == pytest.approx(0.075, abs=0.002)
    kinds = [o.kind for o in summary.outlines]
    assert kinds.count("building") == 6
    assert kinds.count("tree") == 4
    first = next(o for o in summary.outlines if o.kind == "building")
    assert len(first.points_m) == 4
    assert first.points_m[0] == pytest.approx((-70, 10), abs=0.05)
    assert summary.too_much is None
    assert state(project) == before


def test_wp210c2_ac1_the_summary_and_the_scene_count_the_same_guesses(
    project: Path, town: str
) -> None:
    summary = summarise_place(project, town, BOX)
    result = make_place_scene(project, parameters(town))
    assert (result.buildings, result.heights_guessed, result.heights_from_levels) == (
        summary.buildings,
        summary.heights_guessed,
        summary.heights_from_levels,
    )
    record = scene_of(project)["provenance"]["objects"]
    guessed = [
        n for n, e in record.items() if n.startswith("building_") and "height" in e["assumed"]
    ]
    assert len(guessed) == 4
    assert result.objects["buildings"] == 6
    assert result.objects["trees"] >= 4  # the mapped ones, and assumed ones in gardens
    assert result.objects["lamps"] == 1
    assert result.objects["cars"] > 0
    assert any("assumed" in line for line in result.assumed)
    assert "OpenStreetMap" in result.credit
    assert result.simplified == ()


# ------------------------------------------------------------- AC2: the same bytes

_SCRIPT = """
import socket, sys
from orss.services.place_job import PlaceParameters, make_place_scene
from orss.services.place_map import PlaceBox, keep_map
from orss.services.projects import create_project, get_document

def refuse(*args, **kwargs):
    raise AssertionError("the network is not used")

socket.socket.connect = refuse
socket.getaddrinfo = refuse
root, source, box = sys.argv[1], sys.argv[2], PlaceBox.model_validate_json(sys.argv[3])
create_project(root, "place")
name = keep_map(root, source).name
make_place_scene(root, PlaceParameters(map=name, box=box, seed=int(sys.argv[4])))
for kind, document in (("scene", "place"), ("run", "place")):
    sys.stdout.buffer.write(get_document(root, kind, document).text.encode())
    sys.stdout.buffer.write(b"\\0")
"""


def _in_a_process(folder: Path, box: PlaceBox, seed: int, hash_seed: str) -> list[bytes]:
    source = folder / "area.osm"
    source.write_bytes(hamlet().xml())
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(folder / "p"), str(source),
         box.model_dump_json(exclude_none=True), str(seed)],
        check=True, capture_output=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
    )  # fmt: skip
    return done.stdout.split(b"\0")[:2]


def test_wp210c2_ac2_the_same_input_gives_the_same_bytes_without_a_network(
    tmp_path: Path,
) -> None:
    south, west, north, east = BOX.bbox()
    corners = PlaceBox(south_deg=south, west_deg=west, north_deg=north, east_deg=east)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    first = _in_a_process(tmp_path / "a", BOX, 3, "1")
    second = _in_a_process(tmp_path / "b", corners, 3, "2")
    other = _in_a_process(tmp_path / "c", BOX, 4, "1")
    assert first == second
    assert len(first[0]) > 1000
    assert first[0] != other[0]


def test_wp210c2_ac2_the_scene_records_what_it_was_built_from(project: Path, town: str) -> None:
    result = make_place_scene(
        project, parameters(town, options={"occupancy": 0.25, "road_width_m": {"residential": 6}})
    )
    record = scene_of(project)["provenance"]["build"]
    data = hamlet().xml()
    assert record["map_sha256"] == hashlib.sha256(data).hexdigest() == result.map_sha256
    assert (project / "documents" / "scenes" / record["map_file"]).read_bytes() == data
    assert record["bbox_deg"] == list(BOX.bbox())
    assert record["seed"] == 3
    assert record["options"] == {"occupancy": 0.25, "road_width_m": {"residential": 6.0}}
    assert record["builder"].startswith("orss ")
    assert record["models"] == "published"
    credit = project / "documents" / "scenes" / "maps" / "ATTRIBUTION.md"
    assert "OpenStreetMap contributors" in credit.read_text(encoding="utf-8")
    assert scene_of(project)["provenance"]["attribution"].startswith("© OpenStreetMap")


def test_wp210c2_a_file_placed_by_hand_is_kept_under_its_hash(project: Path) -> None:
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "mine.osm").write_bytes(hamlet().xml())
    result = make_place_scene(project, parameters("mine.osm"))
    assert result.map == f"{result.map_sha256}.osm"
    assert (folder / result.map).read_bytes() == hamlet().xml()


# --------------------------------------------- AC3: the new fields change no hash

_BEFORE = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 100}
ground: {material: m, semantic_class: ground}
materials: {m: {reflectance: {type: constant, value: 0.5}}}
provenance:
  source: OpenStreetMap
  attribution: x
  licence: ODbL 1.0
  extract_time: '2026-01-01T00:00:00Z'
"""
#: of that document, computed before ``provenance.build`` existed
_MEANING = "482fc22411befaba21e5e11d05180ad789ece7bc75e9d97a758de7142c3b480e"
_IMAGE = "aa245830d5c03e73e2a91778bf0fa83a7dced8d079b6de46543163188d96b0ea"


def _hashes(text: str) -> tuple[str, str]:
    spec = check_text(text, kind="scene", catalog=class_catalog()).spec
    assert spec is not None
    image = json.dumps(hashed_form(spec, INPUT_HASH), sort_keys=True).encode()
    return meaning_hash(spec), hashlib.sha256(image).hexdigest()


def test_wp210c2_ac3_a_scene_without_a_build_record_keeps_its_hashes() -> None:
    assert _hashes(_BEFORE) == (_MEANING, _IMAGE)


def test_wp210c2_ac3_the_build_record_is_not_in_the_image_hash(project: Path, town: str) -> None:
    make_place_scene(project, parameters(town))
    document = scene_of(project)
    assert document["provenance"]["build"]
    with_record = _hashes(yaml.safe_dump(document))[1]
    del document["provenance"]["build"]
    assert _hashes(yaml.safe_dump(document))[1] == with_record
    for example in sorted((Path(__file__).parents[3] / "examples" / "scenes").glob("*.yaml")):
        assert "build:" not in canonical_form(
            check_text(example.read_text("utf-8"), kind="scene", catalog=class_catalog()).spec
        )


# ----------------------------------------------------------- AC4: beyond the limits


def terraces() -> Map:
    """Sixty houses in 300 x 300 m, fewer than twenty of them in the middle 210 m box."""
    town = Map()
    for i in range(10):
        for j in range(6):
            x, y = -140 + 29 * i, -135 + 48 * j
            town.box(x, y, x + 10, y + 9, building="house")
    return town


def test_wp210c2_ac4_beyond_the_limits_is_refused_and_builds_after_shrinking(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = kept(project, terraces().xml())
    box = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=300, height_m=300)
    for module in ("builder", "buildings"):
        monkeypatch.setattr(f"orss.services.osm_scene.{module}.MAX_OBJECTS", 45)
    before = state(project)
    with pytest.raises(SceneTooLargeError, match=r"Shrink the box to about 210 x 210 m"):
        make_place_scene(project, parameters(name, box=box))
    assert state(project) == before
    result = make_place_scene(project, parameters(name, box=box.shrunk()))
    assert 0 < result.buildings <= 45
    assert result.map_sha256 in name


def test_wp210c2_ac4_a_scene_that_lost_detail_says_which(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = kept(project, terraces().xml())
    box = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=300, height_m=300)
    # the sixty houses have more windows and doors than this, those of the shrunk box fewer
    monkeypatch.setattr("orss.scene.spec.models.MAX_SCENE_OPENINGS", 1200)
    full_box = make_place_scene(project, parameters(name, box=box))
    assert any("windows and doors are left out" in line for line in full_box.simplified)
    shrunk = make_place_scene(project, parameters(name, box=box.shrunk(), name="smaller"))
    assert shrunk.simplified == ()


def test_wp210c2_ac4_a_box_with_far_too_much_in_it_is_refused_before_building(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(place_map, "MAX_BOX_POSITIONS", 20)

    def build(*args: object, **kwargs: object) -> None:
        raise AssertionError("refused before building")

    monkeypatch.setattr(place_job, "scene_from_extract", build)
    with pytest.raises(SceneTooLargeError, match="use a smaller box"):
        make_place_scene(project, parameters(town))
    summary = summarise_place(project, town, BOX)
    assert summary.too_much is not None
    assert "use a smaller box" in summary.too_much


def test_wp210c2_a_box_with_nothing_mapped_is_refused_in_plain_words(
    project: Path, town: str
) -> None:
    far = PlaceBox(latitude_deg=40, longitude_deg=5)
    with pytest.raises((SceneEmptyError, OsmError)):
        make_place_scene(project, parameters(town, box=far))
    assert names(project) == []


# -------------------------------------------------- AC5: nothing is overwritten


def test_wp210c2_ac5_a_scene_of_the_name_is_not_overwritten_unless_asked(
    project: Path, town: str
) -> None:
    make_place_scene(project, parameters(town))
    before = state(project)
    with pytest.raises(TargetExistsError, match="not overwritten"):
        make_place_scene(project, parameters(town, seed=9))
    assert state(project) == before
    result = make_place_scene(project, parameters(town, seed=9, replace=True))
    assert result.replaced
    history = document_history(project, "scene", "place").revisions
    assert [r.number for r in history] == [2, 1]
    assert scene_of(project)["seed"] == 9


@pytest.mark.parametrize("kind", ["scene", "run"])
def test_wp210c2_ac5_either_name_taken_refuses(project: Path, town: str, kind: str) -> None:
    make_place_scene(project, parameters(town, name="first"))
    text = get_document(project, kind, "first").text
    save_document(project, kind, "place", text)
    before = state(project)
    with pytest.raises(TargetExistsError, match=f"a {kind} 'place' already"):
        make_place_scene(project, parameters(town))
    assert state(project) == before


def test_wp210c2_ac5_a_scene_edited_by_hand_is_not_replaced(project: Path, town: str) -> None:
    make_place_scene(project, parameters(town))
    view = project / "documents" / "scenes" / "place.yaml"
    view.write_text(view.read_text("utf-8") + "# mine\n", encoding="utf-8")
    before = state(project)
    with pytest.raises(DocumentEditedError):
        make_place_scene(project, parameters(town, seed=9, replace=True))
    assert state(project) == before


def test_wp210c2_a_sensor_of_the_name_is_used_and_not_replaced(project: Path, town: str) -> None:
    from orss.services.catalog import get_example

    mine = get_example("sensor", "uav_multispectral").text.replace(
        "altitude_m: 120", "altitude_m: 90"
    )
    save_document(project, "sensor", "uav_multispectral", mine)
    make_place_scene(project, parameters(town))
    assert get_document(project, "sensor", "uav_multispectral").text == mine


# --------------------------------------------------- AC6: the run passes check


def test_wp210c2_ac6_the_run_passes_check(project: Path, town: str) -> None:
    result = make_place_scene(project, parameters(town))
    assert result.models_missing > 0  # published models are not fetched in a test
    assert result.models_missing_bytes > 0
    check = check_project_run(project, result.run)
    # it would raise for a document that is not valid; the warnings are of spectra that are not
    # here either, and no geometry problem is found (meshes not fetched are judged by nothing)
    # the picture is smaller than the box: things outside it are out of view, and nothing else
    assert {p.code for p in check.geometry.problems} <= {"out_of_view"}
    # the canopies of woods and gardens overlap by design (WP-2.10p)
    assert {w.code.value for w in check.warnings} <= {"unverified_reference", "overlap_possible"}
    run = yaml.safe_load(get_document(project, "run", "place").text)
    # 10:30 local mean solar time on 21 June, 5 degrees east
    assert run["acquisition"]["time_utc"] == "2024-06-21T10:10:00Z"
    assert run["acquisition"]["sensor_altitude_m"] >= 120
    # cos z = sin(lat) sin(dec) + cos(lat) cos(dec) cos(22.5 deg), lat 52, dec 23.44: 33.4 deg;
    # 0.5 deg for the equation of time, which the run's clock time leaves out
    assert scene_of(project)["sun"]["solar_zenith_deg"] == pytest.approx(33.4, abs=0.5)


def test_wp210c2_south_of_the_equator_the_sun_is_that_of_december(project: Path) -> None:
    south = Map()
    south.box(-10, -10, 0, 0, building="house")
    data = re.sub(rb'lat="5([12])', rb'lat="-5\1', south.xml())
    name = kept(project, data)
    box = PlaceBox(latitude_deg=-52, longitude_deg=5, width_m=200, height_m=200)
    make_place_scene(project, parameters(name, box=box))
    run = yaml.safe_load(get_document(project, "run", "place").text)
    assert run["acquisition"]["time_utc"] == "2024-12-21T10:10:00Z"


# ------------------------------------------------------------------ library models


def test_wp210c2_cars_and_trees_are_library_models(project: Path, town: str) -> None:
    make_place_scene(project, parameters(town))
    objects = scene_of(project)["objects"].values()
    for label in ("vehicle", "tree"):
        found = [o for o in objects if o["semantic_class"] == label]
        assert found
        assert {o["geometry"]["type"] for o in found} == {"mesh"}


def test_wp210c2_without_models_there_are_no_cars_rather_than_boxes(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")
    result = make_place_scene(project, parameters(town))
    document = scene_of(project)
    assert not [o for o in document["objects"].values() if o["semantic_class"] == "vehicle"]
    assert "cars" not in result.objects
    assert document["provenance"]["build"]["models"] == "none"
    assert document["provenance"]["build"]["options"] == {"occupancy": 0.0}


def test_wp210c2_model_files_that_are_here_are_copied_beside_the_scene(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _with_models(monkeypatch, tmp_path)
    result = make_place_scene(project, parameters(town))
    meshes = list((project / "documents" / "scenes" / "assets").rglob("*.glb"))
    assert meshes
    assert scene_of(project)["provenance"]["build"]["models"] == "the user's own"
    assert result.models_missing == 0


def test_wp210c2_a_library_without_vehicles_gives_no_cars_rather_than_boxes(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(fake_library, "VEHICLES", {})
    _with_models(monkeypatch, tmp_path)
    result = make_place_scene(project, parameters(town))
    document = scene_of(project)
    assert not [o for o in document["objects"].values() if o["semantic_class"] == "vehicle"]
    assert "cars" not in result.objects
    assert document["provenance"]["build"]["options"] == {"occupancy": 0.0}


# ---------------------------------------------------- cancel and failure leave nothing


def _with_models(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(make_library(folder / "library")))
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")


def test_wp210c2_cancel_at_any_point_leaves_nothing_behind(
    project: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _with_models(monkeypatch, tmp_path)
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "mine.osm").write_bytes(hamlet().xml())
    before = state(project)
    checks = 0
    while True:
        seen = 0

        def cancel(at: int = checks) -> None:
            nonlocal seen
            seen += 1
            if seen > at:
                raise JobCancelledError("cancelled")

        try:
            make_place_scene(project, parameters("mine.osm"), check_cancelled=cancel)
            break
        except JobCancelledError:
            assert state(project) == before, f"cancelled at check {checks + 1}"
            assert names(project) == []
            assert not (project / "documents" / "scenes" / "assets").exists()
            checks += 1
    assert checks >= 6
    assert names(project) == ["scene:place", "run:place", "sensor:uav_multispectral"]


@pytest.mark.parametrize("broken", ["sensor", "scene", "run", "models"])
@pytest.mark.parametrize("replacing", [False, True])
def test_wp210c2_a_failure_while_writing_leaves_the_project_as_it_was(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    broken: str,
    replacing: bool,
) -> None:
    if replacing and broken == "sensor":
        pytest.skip("a sensor that is there is not written again")
    _with_models(monkeypatch, tmp_path)
    town = kept(project, hamlet().xml())
    if replacing:
        make_place_scene(project, parameters(town))
    before = {n: get_document(project, *n.split(":")).text for n in names(project)}
    files = {n: h for n, h in state(project).items() if not n.startswith("revisions")}
    real_save, real_install = place_commit.save_document, place_commit.install_assets

    def save(root: Any, kind: str, *args: Any, **kwargs: Any) -> Any:
        if kind == broken and not kwargs.get("dry_run"):
            raise OSError(28, "No space left on device")
        return real_save(root, kind, *args, **kwargs)

    def install(*args: Any, **kwargs: Any) -> Any:
        real_install(*args, **kwargs)
        raise OSError(28, "No space left on device")

    def save_run(*args: Any, **kwargs: Any) -> Any:
        if broken == "run":
            raise OSError(28, "No space left on device")
        return real_save_run(*args, **kwargs)

    real_save_run = place_commit.save_run_before_scene
    monkeypatch.setattr(place_commit, "save_document", save)
    monkeypatch.setattr(place_commit, "save_run_before_scene", save_run)
    if broken == "models":
        monkeypatch.setattr(place_commit, "install_assets", install)
    with pytest.raises(OSError, match="No space"):
        make_place_scene(project, parameters(town, seed=9, replace=replacing))
    after = {n: get_document(project, *n.split(":")).text for n in names(project)}
    assert after == before
    assert {n: h for n, h in state(project).items() if not n.startswith("revisions")} == files


# ---------------------------------------------------------------------- the job


@pytest.fixture
def runner(tmp_path: Path) -> Iterator[JobRunner]:
    registry = OperationRegistry()
    register_place_operation(registry)
    return JobRunner(tmp_path / "jobs", registry=registry)


def test_wp210c2_it_runs_as_a_job_with_progress_in_plain_words(
    project: Path, town: str, runner: JobRunner
) -> None:
    status = start_place_scene(runner, parameters(town), project_root=project)
    assert status.cost_estimate is not None
    assert status.cost_estimate.time_s is not None
    done = runner.wait(status.job_id, timeout_s=60)
    assert done.status.state == "succeeded", done.status.error
    assert done.status.progress.stage == "Done"
    outcome = runner.result(status.job_id)
    assert outcome.result is not None
    assert outcome.result["buildings"] == 6
    assert names(project) == ["scene:place", "run:place", "sensor:uav_multispectral"]
    log = json.dumps(outcome.model_dump(mode="json"))
    assert str(project) not in log


def test_wp210c2_a_cancelled_job_leaves_nothing_behind(project: Path, runner: JobRunner) -> None:
    town = Map()
    for i in range(28):
        for j in range(28):
            x, y = -280 + 20 * i, -280 + 20 * j
            town.box(x, y, x + 9, y + 9, building="house")
    name = kept(project, town.xml())
    box = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=600, height_m=600)
    before = state(project)
    status = start_place_scene(runner, parameters(name, box=box), project_root=project)
    started = time.monotonic()
    while "Building" not in runner.status(status.job_id).progress.stage:
        assert time.monotonic() - started < 120
        time.sleep(0.05)
    runner.cancel(status.job_id)
    asked = time.monotonic()
    done = runner.wait(status.job_id, timeout_s=60)
    assert done.status.state == "cancelled"
    # one second of grace, two for SIGTERM; the rest is for a busy computer
    assert time.monotonic() - asked < 20
    assert names(project) == []
    now = state(project)
    assert {k: v for k, v in now.items() if not k.startswith("outputs/")} == before


def test_wp210c2_a_submit_is_refused_at_once_for_a_bad_box_name_or_map(
    project: Path, town: str, runner: JobRunner
) -> None:
    with pytest.raises(InvalidJobParametersError, match="above the limit of 600 m"):
        runner.submit(
            "scene.from_map",
            {"map": town, "box": {"latitude_deg": 52, "longitude_deg": 5, "width_m": 900}},
            project_root=project,
        )
    for bad in ("../area.osm", "/etc/passwd", "a b"):
        with pytest.raises(InvalidJobParametersError, match="map"):
            runner.submit("scene.from_map", {"map": bad, "box": {}}, project_root=project)
    with pytest.raises(InvalidJobParametersError, match="has no map file"):
        start_place_scene(runner, parameters("other.osm"), project_root=project)
    make_place_scene(project, parameters(town))
    with pytest.raises(InvalidJobParametersError, match="not overwritten"):
        start_place_scene(runner, parameters(town), project_root=project)
    assert runner.list_jobs().jobs == ()


def test_wp210c2_the_operation_is_among_those_orss_offers() -> None:
    from orss.services.operations import register_user_operations

    registry = OperationRegistry()
    register_user_operations(registry)
    assert "scene.from_map" in registry.names()
