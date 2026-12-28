"""WP-2.10c2 after review: what a submit does, the readers' work limits, undoing a write that
did not finish, and where the first picture looks."""

import contextlib
import json
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from tests.osm.test_pbf import data_block, num, pbf, raw, zig
from tests.services.place.small_map import ORIGIN, Map, hamlet

from orss import _fsutil, services
from orss.errors import (
    InvalidJobParametersError,
    JobCancelledError,
    OsmLimitError,
    SpecValidationError,
    TargetExistsError,
)
from orss.osm import limits, parse_osm
from orss.services import place_commit, place_map
from orss.services.geometry.run import check_project_run
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.place_job import (
    PlaceParameters,
    PlaceResult,
    make_place_scene,
    register_place_operation,
)
from orss.services.place_map import PlaceBox, keep_map, summarise_place
from orss.services.projects import (
    create_project,
    get_document,
    journal,
    list_documents,
    open_project,
    save_document,
    verify_project,
)
from orss.services.projects.documents import save_run_before_scene


@pytest.fixture(autouse=True)
def _published_models(_no_asset_library: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


def box(side_m: float = 200) -> PlaceBox:
    return PlaceBox(
        latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=side_m, height_m=side_m
    )


def kept(project: Path, data: bytes) -> str:
    source = project.parent / "area.osm"
    source.write_bytes(data)
    return keep_map(project, source).name


def parameters(project: Path, town: Map, side_m: float = 200, **more: Any) -> PlaceParameters:
    return PlaceParameters(map=kept(project, town.xml()), box=box(side_m), seed=3, **more)


def documents(project: Path) -> dict[str, str]:
    return {
        f"{kind}:{d.name}": get_document(project, kind, d.name).text
        for kind in ("scene", "run", "sensor")
        for d in list_documents(project, kind).documents
    }


# --------------------------------------------------------------- submit reads nothing


def test_wp210c2_a_submit_never_parses_the_map(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = parameters(project, hamlet())

    def parsed(*args: object, **kwargs: object) -> None:
        raise AssertionError("the submit parsed the map")

    monkeypatch.setattr(place_map, "parse_osm", parsed)
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    estimate = runner.estimate("scene.from_map", given, project_root=project)
    status = runner.submit("scene.from_map", given, project_root=project)
    runner.cancel(status.job_id)
    assert estimate is not None
    assert status.cost_estimate is not None


def test_wp210c2_a_submit_refuses_a_map_that_is_not_a_plain_file_or_is_too_large(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = parameters(project, hamlet())
    folder = project / "documents" / "scenes" / "maps"
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    odd = ["folder.osm"]
    (folder / "folder.osm").mkdir()
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "pipe.osm")
        (folder / "link.osm").symlink_to(folder / given.map)
        odd += ["pipe.osm", "link.osm"]
    for name in odd:
        with pytest.raises(InvalidJobParametersError, match="has no map file"):
            runner.submit(
                "scene.from_map", {"map": name, "box": {"latitude_deg": 52, "longitude_deg": 5}},
                project_root=project,
            )  # fmt: skip
    monkeypatch.setattr(limits, "MAX_FILE_BYTES", 100)
    with pytest.raises(InvalidJobParametersError, match="larger than"):
        runner.submit("scene.from_map", given, project_root=project)


# ------------------------------------------------------------------ the readers' work


def _node(extra: bytes = b"") -> bytes:
    return raw(1, num(1, zig(1)) + num(8, zig(520000000)) + num(9, zig(50000000)) + extra)


@pytest.mark.parametrize(
    "block",
    [
        data_block([], _node()) + b"\xf8\x01\x00" * 200,
        data_block([], _node()) + b"\xfb\x01" * 100 + b"\xfc\x01" * 0,
        data_block([], _node(num(1, zig(1)) * 200)),
        data_block([], _node()) + num(17, 100) * 200,
        data_block([], _node() + raw(9, b"") * 200),
    ],
    ids=["unknown", "group", "id-again", "scale-again", "in-a-group"],
)
def test_wp210c2_fields_that_carry_nothing_are_bounded(
    block: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    if block.endswith(b"\xfb\x01"):
        block = data_block([], _node()) + (b"\xfb\x01" + b"\xfc\x01") * 100
    monkeypatch.setattr(limits, "MAX_PBF_UNUSED_FIELDS", 50)
    with pytest.raises(OsmLimitError, match="MAX_PBF_UNUSED_FIELDS"):
        parse_osm(pbf(block))


def test_wp210c2_primitive_groups_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "MAX_PBF_GROUPS", 20)
    with pytest.raises(OsmLimitError, match="MAX_PBF_GROUPS"):
        parse_osm(pbf(data_block([], _node()) + raw(2, b"") * 30))


def test_wp210c2_a_small_file_that_asks_for_ten_million_fields_is_refused_in_seconds() -> None:
    block = data_block([], _node()) + b"\xf8\x01\x00" * 3_000_000
    data = pbf(block, block, block)
    assert len(data) < 40_000
    started = time.process_time()
    with pytest.raises(OsmLimitError, match="MAX_PBF_UNUSED_FIELDS"):
        parse_osm(data)
    # about 2 s; 10 s is the bound asked for, on a busy computer
    assert time.process_time() - started < 10


def _nested() -> bytes:
    """A multipolygon with an outline and three holes."""
    town = Map()
    ways = [town.box(-50, -50, 50, 50)]
    ways += [town.box(x, 0, x + 10, 10) for x in (-30, 0, 30)]
    members = "".join(
        f'<member type="way" ref="{w}" role="{"outer" if not k else "inner"}"/>'
        for k, w in enumerate(ways)
    )
    tag = '<tag k="type" v="multipolygon"/><tag k="natural" v="water"/>'
    return town.xml().replace(
        b"</osm>", f'<relation id="900">{members}{tag}</relation></osm>'.encode()
    )


@pytest.mark.parametrize(
    ("limit", "value", "said"),
    [
        ("MAX_RINGS_PER_AREA", 3, "MAX_RINGS_PER_AREA"),
        ("MAX_RING_POINTS", 3, "MAX_RING_POINTS"),
        ("CORNER_WORK", 10_000_000, "segment pair tests"),
        ("MAX_BOX_AREA_EDGES", 10, "MAX_BOX_AREA_EDGES"),
    ],
)
def test_wp210c2_the_work_of_the_areas_of_a_box_is_bounded(
    project: Path, monkeypatch: pytest.MonkeyPatch, limit: str, value: int, said: str
) -> None:
    given = PlaceParameters(map=kept(project, _nested()), box=box())
    monkeypatch.setattr(limits, limit, value)
    with pytest.raises(OsmLimitError, match=said):
        make_place_scene(project, given)
    assert documents(project) == {}


# ------------------------------------------------------- a write that did not finish


class _Killed(BaseException):
    pass


def _killed_at(project: Path, given: PlaceParameters, at: int) -> int:
    """Make the scene as a process that dies before its ``at``-th write: nothing is undone by
    it. The number of writes made."""
    count = 0
    real = _fsutil._commit

    def commit(*args: Any, **kwargs: Any) -> None:
        nonlocal count
        count += 1
        if count == at:
            raise _Killed
        real(*args, **kwargs)

    dead = SimpleNamespace(
        locked=journal.locked,
        start=journal.start,
        made=journal.made,
        finish=journal.finish,
        undo=lambda root: (),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(place_commit, "journal", dead)
        patch.setattr(_fsutil, "_commit", commit)
        with contextlib.suppress(_Killed):
            make_place_scene(project, given)
    return count


@pytest.mark.parametrize("replacing", [False, True])
def test_wp210c2_a_kill_at_any_write_is_undone_when_the_project_is_opened(
    tmp_path: Path, replacing: bool
) -> None:
    at = 0
    while True:
        at += 1
        project = tmp_path / str(at) / "project"
        project.parent.mkdir()
        create_project(project, "place")
        given = parameters(project, hamlet())
        if replacing:
            make_place_scene(project, given)
            given = given.model_copy(update={"seed": 4, "replace": True})
        before = documents(project)
        if _killed_at(project, given, at) < at:
            break
        open_project(project)
        assert documents(project) == before, f"killed before write {at}"
        assert verify_project(project).ok
        assert not (project / "cache" / "unfinished-write.json").exists()
        make_place_scene(project, given)
    assert at > 6  # the sensor, run and scene with their records, and the map


@pytest.mark.parametrize("how", ["verify", "check", "again"])
def test_wp210c2_a_killed_replace_is_undone_by_check_and_by_the_next_attempt(
    project: Path, how: str
) -> None:
    given = parameters(project, hamlet())
    make_place_scene(project, given)
    before = documents(project)
    other = given.model_copy(update={"seed": 4, "replace": True, "box": box(150)})
    scene_write = 1
    while documents(project)["run:place"] == before["run:place"]:  # the new run is in
        _killed_at(project, other, scene_write)
        scene_write += 1
    assert documents(project)["scene:place"] == before["scene:place"]
    if how == "verify":
        verify_project(project)
    elif how == "check":
        check_project_run(project, "place")
    else:
        with pytest.raises(TargetExistsError):
            make_place_scene(project, given)
    assert documents(project) == before


def test_wp210c2_nothing_is_undone_while_a_writer_holds_the_lock(project: Path) -> None:
    given = parameters(project, hamlet())
    _kill_after_run(project, given)
    with journal.locked(project, lambda: None):
        open_project(project)
        assert "run:place" in documents(project)
    open_project(project)
    assert documents(project) == {}


def _kill_after_run(project: Path, given: PlaceParameters) -> None:
    at = 0
    while "run:place" not in documents(project):
        at += 1
        _killed_at(project, given, at)


def test_wp210c2_what_a_person_saved_after_a_kill_is_not_undone(project: Path) -> None:
    given = parameters(project, hamlet())
    _kill_after_run(project, given)
    # the run as the job left it, then changed by hand
    head = documents(project)["run:place"]
    (project / "documents" / "scenes" / "place.yaml").write_text("x")
    with journal.locked(project, lambda: None):
        dead_scene = "place"
        record = (project / "cache" / "unfinished-write.json").read_bytes()
        assert dead_scene.encode() in record
        sensor = get_document(project, "sensor", "uav_multispectral")
        save_document(
            project, "sensor", "uav_multispectral", sensor.text + "# mine\n",
            base_revision=sensor.revision.number,
        )  # fmt: skip
    open_project(project)
    assert documents(project)["sensor:uav_multispectral"].endswith("# mine\n")
    assert "run:place" not in documents(project), head


def test_wp210c2_a_run_that_is_not_where_its_scene_is_is_said(project: Path) -> None:
    make_place_scene(project, parameters(project, hamlet()))
    assert not [w for w in check_project_run(project, "place").warnings if "origin" in w.message]
    run = get_document(project, "run", "place")
    data = yaml.safe_load(run.text)
    data["acquisition"]["place"]["latitude_deg"] += 0.005  # 556 m north
    save_document(project, "run", "place", data, base_revision=run.revision.number)
    (said,) = [w for w in check_project_run(project, "place").warnings if "origin" in w.message]
    assert said.code == "conflicting_fields"
    assert "556 m" in said.message


# ------------------------------------------------------------- the lock and signals


def test_wp210c2_a_second_job_waits_for_the_first_and_looks_at_the_name_again(
    project: Path,
) -> None:
    other = project.parent / "other"
    create_project(other, "other")
    make_place_scene(other, parameters(other, hamlet()))
    scene = get_document(other, "scene", "place").text
    given = parameters(project, hamlet())
    saving = threading.Event()
    failed: list[BaseException] = []

    def job() -> None:
        try:
            make_place_scene(
                project,
                given,
                progress=lambda f, stage: saving.set() if stage == "Saving the scene" else None,
            )
        except BaseException as exc:
            failed.append(exc)

    with journal.locked(project, lambda: None):  # the other job is writing
        worker = threading.Thread(target=job)
        worker.start()
        assert saving.wait(60)
        worker.join(1.0)
        assert worker.is_alive()
        assert documents(project) == {}
        save_document(project, "scene", "place", scene)
    worker.join(60)
    assert [type(e) for e in failed] == [TargetExistsError]
    assert list(documents(project)) == ["scene:place"]


@pytest.mark.skipif(os.name == "nt", reason="there is no SIGTERM to hold off")
def test_wp210c2_a_request_to_end_is_held_off_while_the_project_is_written(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = parameters(project, hamlet())
    received: list[int] = []
    before = signal.signal(signal.SIGTERM, lambda number, frame: received.append(number))
    real = place_commit.keep_bytes

    def keep(*args: Any) -> bool:
        os.kill(os.getpid(), signal.SIGTERM)
        return real(*args)

    monkeypatch.setattr(place_commit, "keep_bytes", keep)
    try:
        make_place_scene(project, given)
    finally:
        after = signal.signal(signal.SIGTERM, before)
    assert received == []
    assert after is not signal.SIG_IGN  # the handler that was there is back


def test_wp210c2_a_failed_job_removes_only_the_files_it_wrote_itself(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = parameters(project, hamlet())
    maps = project / "documents" / "scenes" / "maps"
    theirs = [maps / "theirs.osm", project / "documents" / "scenes" / "assets" / "x" / "y.glb"]
    real = place_commit.save_document

    def save(root: Any, kind: str, *args: Any, **kwargs: Any) -> Any:
        if kind == "scene" and not kwargs.get("dry_run"):
            for path in theirs:  # someone else puts files in meanwhile
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"theirs")
            raise OSError(28, "No space left on device")
        return real(root, kind, *args, **kwargs)

    monkeypatch.setattr(place_commit, "save_document", save)
    with pytest.raises(OSError, match="No space"):
        make_place_scene(project, given)
    assert all(path.read_bytes() == b"theirs" for path in theirs)


# ------------------------------------------------------------------------ the kept map


def test_wp210c2_a_damaged_kept_map_is_put_right(project: Path) -> None:
    name = kept(project, hamlet().xml())
    path = project / "documents" / "scenes" / "maps" / name
    path.write_bytes(b"damaged")
    assert kept(project, hamlet().xml()) == name
    assert path.read_bytes() == hamlet().xml()
    path.write_bytes(b"damaged")
    (path.parent / "mine.osm").write_bytes(hamlet().xml())
    make_place_scene(project, PlaceParameters(map="mine.osm", box=box()))
    assert path.read_bytes() == hamlet().xml()


def test_wp210c2_each_writer_of_a_map_writes_the_credit(project: Path) -> None:
    maps = project / "documents" / "scenes" / "maps"
    kept(project, hamlet().xml())
    assert "OpenStreetMap" in (maps / "ATTRIBUTION.md").read_text(encoding="utf-8")
    other = project.parent / "other"
    create_project(other, "other")
    folder = other / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "mine.osm").write_bytes(hamlet().xml())
    make_place_scene(other, PlaceParameters(map="mine.osm", box=box()))
    assert "OpenStreetMap" in (folder / "ATTRIBUTION.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------- what is reported


def test_wp210c2_trees_left_out_for_the_limit_are_said_to_be_simplified(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    town = hamlet()
    town.box(-95, -95, -55, -65, natural="wood")
    monkeypatch.setattr("orss.services.osm_scene.planting.MAX_OBJECTS", 30)
    result = make_place_scene(project, parameters(project, town))
    (said,) = result.simplified
    assert "assumed tree(s) and shrub(s) left out" in said
    assert said in result.assumed


def test_wp210c2_what_saving_warns_of_is_passed_on(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = parameters(project, hamlet())
    real = place_commit.save_document

    def save(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        warning = SimpleNamespace(path="/seed", message="look at this", code="approximated")
        return result.model_copy(update={"warnings": (warning,)})

    monkeypatch.setattr(place_commit, "save_document", save)
    result = make_place_scene(project, given)
    assert "scene: /seed: look at this" in result.warnings


def test_wp210c2_the_summary_measures_roads_inside_the_box(project: Path) -> None:
    town = Map()
    town.way([(x, 0.0) for x in range(-500, 501, 20)], highway="residential")
    town.box(0, 10, 10, 20, building="house")
    summary = summarise_place(project, kept(project, town.xml()), box())
    assert summary.road_km == pytest.approx(0.2, abs=0.021)  # within one segment of 20 m


# ----------------------------------------------------------------- the first picture


def _held(result: PlaceResult, x: float, y: float) -> bool:
    east, north = result.camera.scene_centre_offset_m
    return (
        abs(x - east) <= result.camera.image_width_m / 2
        and abs(y - north) <= result.camera.image_height_m / 2
    )


def test_wp210c2_a_road_and_water_at_the_edge_are_in_the_picture(project: Path) -> None:
    town = Map()
    town.way([(-300, 285), (300, 285)], highway="residential")
    town.box(-300, 200, 300, 270, natural="water")
    result = make_place_scene(project, parameters(project, town, 600))
    assert _held(result, result.camera.scene_centre_offset_m[0], 270)


def test_wp210c2_a_building_in_a_corner_comes_before_a_road(project: Path) -> None:
    town = Map()
    town.way([(-300, -285), (300, -285)], highway="residential")
    town.box(-295, 287, -285, 297, building="house")
    result = make_place_scene(project, parameters(project, town, 600))
    assert _held(result, -290, 292)


def test_wp210c2_many_houses_come_before_one_tree_near_the_middle(project: Path) -> None:
    town = Map()
    town.node(3, 4, natural="tree")
    for i in range(4):
        for j in range(12):
            x, y = -290 + 18 * i, -280 + 45 * j
            town.box(x, y, x + 10, y + 10, building="house")
    result = make_place_scene(project, parameters(project, town, 600))
    assert result.camera.scene_centre_offset_m[0] < 0
    assert sum(_held(result, -285, -275 + 45 * j) for j in range(12)) >= 5


def test_wp210c2_assumed_trees_and_grass_do_not_count(project: Path) -> None:
    town = Map()
    town.box(-290, -290, 0, 290, natural="wood")
    town.box(250, 250, 260, 260, building="house")
    result = make_place_scene(project, parameters(project, town, 600))
    assert _held(result, 255, 255)


def test_wp210c2_a_tall_building_raises_the_camera(project: Path) -> None:
    town = Map()
    town.box(-5, -5, 5, 5, building="yes", height="300")
    result = make_place_scene(project, parameters(project, town))
    assert result.camera.sensor_altitude_m == 360.0


# ----------------------------------------------------- the run saved before its scene


def test_wp210c2_the_run_before_its_scene_is_not_for_interfaces(project: Path) -> None:
    assert not hasattr(services, "save_run_before_scene")
    assert "save_run_before_scene" not in services.projects.__all__
    other = project.parent / "other"
    create_project(other, "other")
    make_place_scene(other, parameters(other, hamlet()))
    run = yaml.safe_load(get_document(other, "run", "place").text)
    scene = yaml.safe_load(get_document(other, "scene", "place").text)
    sensor = get_document(other, "sensor", "uav_multispectral").text
    save_document(project, "sensor", "uav_multispectral", sensor)
    with pytest.raises(SpecValidationError):
        save_run_before_scene(project, "place", run, "place", scene | {"seed": -1})
    elsewhere = save_run_before_scene(project, "place", run, "another", scene)
    assert not elsewhere.valid  # the run names scenes/place.yaml, which is not coming
    assert list(documents(project)) == ["sensor:uav_multispectral"]
    assert save_run_before_scene(project, "place", run, "place", scene).valid


def test_wp210c2_warnings_of_one_sort_are_said_once(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # every material of the scene names library spectra, and the pack named cannot be read
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(project / "none.npz"))
    result = make_place_scene(project, parameters(project, hamlet()))
    (said,) = [w for w in result.warnings if w.startswith("scene: ")]
    assert "spectrum ids cannot be checked" in said
    assert "more)" in said
    assert not any("there is no file" in w for w in result.warnings)
    assert json.loads(result.model_dump_json())["warnings"] == list(result.warnings)
    # without a pack named, the starter pack's ids settle them all: nothing to warn of
    monkeypatch.delenv("ORSS_MATERIAL_PACK")
    settled = make_place_scene(project, parameters(project, hamlet(), name="second"))
    assert not any("cannot be checked" in w for w in settled.warnings)


def test_wp210c2_progress_moves_and_cancel_is_heard_while_the_scene_is_built(
    project: Path,
) -> None:
    given = parameters(project, hamlet())
    seen: list[tuple[float, str]] = []
    make_place_scene(project, given, progress=lambda f, stage: seen.append((f, stage)))
    built = [f for f, stage in seen if stage.startswith("Building the scene")]
    assert len(set(built)) >= 5
    assert [f for f, _ in seen] == sorted(f for f, _ in seen)
    stages: list[str] = []

    def cancel() -> None:
        if stages and stages[-1] == "Building the scene: parked cars":
            raise JobCancelledError("cancelled")

    with pytest.raises(JobCancelledError):
        make_place_scene(
            project,
            given.model_copy(update={"name": "second"}),
            progress=lambda f, stage: stages.append(stage),
            check_cancelled=cancel,
        )
    assert stages[-1] == "Building the scene: parked cars"


def _hall(houses: int) -> Map:
    """A hall with fifteen sheds beyond it, and ``houses`` too far west to share a picture
    with them."""
    town = Map()
    town.box(20, -290, 270, 290, building="industrial", height="8")
    for j in range(15):
        town.box(285, -30 + 4 * j, 295, -27 + 4 * j, building="shed")
    for k in range(houses):
        x, y = -295 + 30 * (k % 2), -80 + 30 * (k // 2)
        town.box(x, y, x + 10, y + 10, building="house")
    return town


def test_wp210c2_a_hall_that_fills_the_picture_gives_way_to_the_houses(project: Path) -> None:
    # the hall's picture holds 16 buildings, the houses' 10: half of 16 or more
    result = make_place_scene(project, parameters(project, _hall(10), 600))
    assert result.camera.scene_centre_offset_m[0] < 0
    assert _held(result, -290, -75)


def test_wp210c2_a_hall_with_little_else_is_still_looked_at(project: Path) -> None:
    # two houses are less than half of the 16 in the hall's picture
    result = make_place_scene(project, parameters(project, _hall(2), 600))
    assert result.camera.scene_centre_offset_m[0] > 0
    assert _held(result, 290, 0)


def test_wp210c2_the_area_of_a_building_inside_a_picture() -> None:
    from orss.services.place_camera import _clipped_m2

    triangle = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]
    assert _clipped_m2(triangle, -1, -1, 11, 11) == pytest.approx(50.0)
    assert _clipped_m2(triangle, 0, 0, 5, 5) == pytest.approx(25.0)
    assert _clipped_m2(triangle, 20, 20, 30, 30) == 0.0
