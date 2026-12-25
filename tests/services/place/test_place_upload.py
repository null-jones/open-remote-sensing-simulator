"""WP-2.10c7a (tests named wp210c7a): a map file sent in pieces, its plan and a box of it."""

import math
import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.services.place.small_map import FRAME_ORIGINS, Map, hamlet

from orss.errors import (
    OsmError,
    OsmLimitError,
    PlaceMapError,
    UploadNotFoundError,
    UploadRefusedError,
    UploadStateError,
)
from orss.geo.frames import LocalFrame
from orss.osm import limits as osm_limits
from orss.services import place_plan
from orss.services.place_job import PlaceParameters, make_place_scene
from orss.services.place_map import KeptMap, LoadedMap, keep_data
from orss.services.place_plan import BoxRequest, MapReader
from orss.services.place_upload import MapUploads
from orss.services.projects import create_project, get_document

PIECE = 1000


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


@pytest.fixture
def uploads() -> Iterator[MapUploads]:
    made = MapUploads(piece_bytes=PIECE)
    yield made
    made.close()


def files(project: Path) -> set[str]:
    return {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}


def pieces(data: bytes) -> list[bytes]:
    return [data[at : at + PIECE] for at in range(0, len(data), PIECE)]


def send(uploads: MapUploads, project: Path, data: bytes) -> str:
    upload = uploads.start(project, len(data)).upload_id
    for index, piece in enumerate(pieces(data)):
        uploads.add(project, upload, index, piece)
    return upload


def test_wp210c7a_criterion4_pieces_in_order_make_the_kept_map(
    project: Path, uploads: MapUploads
) -> None:
    data = hamlet().xml()
    assert len(pieces(data)) > 3
    kept = uploads.finish(project, send(uploads, project, data))
    assert (project / "documents/scenes/maps" / kept.name).read_bytes() == data
    assert uploads.open_count() == 0


def test_wp210c7a_criterion4_a_piece_out_of_order_or_twice_is_refused_and_the_upload_goes_on(
    project: Path, uploads: MapUploads
) -> None:
    data = hamlet().xml()
    first, second, *rest = pieces(data)
    upload = uploads.start(project, len(data)).upload_id
    with pytest.raises(UploadStateError, match="piece 1 was sent, piece 0 is wanted"):
        uploads.add(project, upload, 1, second)
    uploads.add(project, upload, 0, first)
    with pytest.raises(UploadStateError, match="piece 1 is wanted"):
        uploads.add(project, upload, 0, first)
    for index, piece in enumerate([second, *rest], start=1):
        uploads.add(project, upload, index, piece)
    assert uploads.finish(project, upload).size_bytes == len(data)


@pytest.mark.parametrize("wrong", ["longer", "shorter", "past the end"])
def test_wp210c7a_criterion4_more_or_less_than_said_removes_the_upload(
    project: Path, uploads: MapUploads, wrong: str
) -> None:
    before = files(project)
    upload = uploads.start(project, PIECE + 10).upload_id
    uploads.add(project, upload, 0, b"a" * PIECE)
    if wrong == "past the end":
        uploads.add(project, upload, 1, b"a" * 10)
        with pytest.raises(UploadRefusedError):
            uploads.add(project, upload, 2, b"a")
    else:
        with pytest.raises(UploadRefusedError, match="not the 10"):
            uploads.add(project, upload, 1, b"a" * (11 if wrong == "longer" else 9))
    assert uploads.open_count() == 0
    assert files(project) == before
    with pytest.raises(UploadNotFoundError):
        uploads.finish(project, upload)


def test_wp210c7a_criterion4_missing_pieces_refuse_the_finish(
    project: Path, uploads: MapUploads
) -> None:
    before = files(project)
    data = hamlet().xml()
    upload = uploads.start(project, len(data)).upload_id
    uploads.add(project, upload, 0, data[:PIECE])
    with pytest.raises(UploadRefusedError, match="arrived"):
        uploads.finish(project, upload)
    assert files(project) == before
    assert uploads.open_count() == 0


def test_wp210c7a_criterion4_two_uploads_at_once_and_no_more_than_the_limit(
    project: Path, uploads: MapUploads
) -> None:
    one, two = hamlet().xml(), hamlet()
    two.box(70, 40, 80, 50, building="house")
    other = two.xml()
    a = uploads.start(project, len(one)).upload_id
    b = uploads.start(project, len(other)).upload_id
    uploads.start(project, 5)
    with pytest.raises(UploadStateError, match="being sent"):
        uploads.start(project, 5)
    for index in range(max(len(pieces(one)), len(pieces(other)))):
        for upload, data in ((a, one), (b, other)):
            if index < len(pieces(data)):
                uploads.add(project, upload, index, pieces(data)[index])
    assert uploads.finish(project, b).size_bytes == len(other)
    assert uploads.finish(project, a).size_bytes == len(one)


def test_wp210c7a_criterion4_stop_and_silence_leave_nothing(project: Path) -> None:
    before = files(project)
    uploads = MapUploads(piece_bytes=PIECE, idle_s=0.05)
    stopped = uploads.start(project, 5000).upload_id
    uploads.add(project, stopped, 0, b"a" * PIECE)
    uploads.cancel(project, stopped)
    uploads.cancel(project, stopped)
    left = uploads.start(project, 5000).upload_id
    uploads.add(project, left, 0, b"a" * PIECE)
    deadline = time.monotonic() + 10
    while uploads.open_count() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert uploads.open_count() == 0
    # even while one is under way there is no file with a name (on a system that can do that)
    uploads.start(project, 5000)
    assert files(project) == before
    uploads.close()


def test_wp210c7a_criterion4_an_upload_belongs_to_its_project(
    project: Path, uploads: MapUploads, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    create_project(other, "other")
    upload = uploads.start(project, 5).upload_id
    with pytest.raises(UploadNotFoundError):
        uploads.add(other, upload, 0, b"12345")
    uploads.cancel(other, upload)
    assert uploads.open_count() == 1
    for trick in ("../x", "/etc/passwd", "a" * 10_000, "\0"):
        with pytest.raises(UploadNotFoundError):
            uploads.add(project, trick, 0, b"")


@pytest.mark.parametrize(
    ("data", "error", "said"),
    [
        (b"\x89PNG\r\n\x1a\n" + b"0" * 100, OsmError, "the file"),
        (b'<osm version="0.6"></osm>', PlaceMapError, "nothing is mapped"),
    ],
    ids=["a picture", "an empty map"],
)
def test_wp210c7a_criterion3_a_file_that_is_no_map_is_refused_with_the_readers_reason(
    project: Path, uploads: MapUploads, data: bytes, error: type[Exception], said: str
) -> None:
    before = files(project)
    upload = send(uploads, project, data)
    with pytest.raises(error, match=said):
        uploads.finish(project, upload)
    assert files(project) == before


def test_wp210c7a_criterion3_too_large_is_said_before_anything_is_sent(
    project: Path, uploads: MapUploads
) -> None:
    with pytest.raises(UploadRefusedError, match="300 MB, more than the 256 MB"):
        uploads.start(project, 300 * 2**20)
    with pytest.raises(UploadRefusedError, match="empty"):
        uploads.start(project, 0)
    uploads.start(project, osm_limits.MAX_FILE_BYTES)


@pytest.mark.parametrize("origin", FRAME_ORIGINS, ids=["equator", "52N", "70N"])
def test_wp210c7a_criterion5_the_box_on_the_plan_is_the_box_built(
    project: Path, origin: tuple[float, float]
) -> None:
    """A house mapped at known metres of the place: where the plan draws it, seen from the box
    chosen on the plan, is where it stands in the scene, within 0.5 m."""
    town = Map(origin)
    town.way([(-200, -150), (200, -150)], highway="residential")
    town.way([(-200, 150), (200, 150)], highway="residential")
    house = (37.0, 22.0, 49.0, 31.0)
    town.box(*house, building="house", height="7")
    kept = keep_data(project, town.xml(), "a map")
    reader = MapReader()
    plan = reader.plan(project, kept.name)
    (drawn,) = [o.points_m for o in plan.outlines if o.kind == "building"]
    # the plan is in metres round the middle of the data, which is the origin of the made map
    assert min(x for x, _ in drawn) == pytest.approx(house[0], abs=0.5)
    assert max(y for _, y in drawn) == pytest.approx(house[3], abs=0.5)
    chosen = BoxRequest(east_m=60, north_m=-40, width_m=220, height_m=180)
    found = reader.box(project, kept.name, chosen)
    assert (found.box.width_m, found.box.height_m) == (220, 180)
    latitude, longitude = found.box.centre()
    east, north = LocalFrame(*origin).to_local(latitude, longitude)
    assert (float(east), float(north)) == pytest.approx((60, -40), abs=0.5)

    make_place_scene(project, PlaceParameters(map=kept.name, box=found.box))
    scene = get_document(project, "scene", "place").data
    built = [
        entry["geometry"]
        for name, entry in scene["objects"].items()
        if entry.get("semantic_class") == "building" and name.startswith("building_")
    ]
    corners = [p for geometry in built for p in geometry.get("outer_m", ())]
    assert corners
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    seen = (
        min(x for x, _ in drawn) - chosen.east_m,
        min(y for _, y in drawn) - chosen.north_m,
        max(x for x, _ in drawn) - chosen.east_m,
        max(y for _, y in drawn) - chosen.north_m,
    )
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx(seen, abs=0.5)


def test_wp210c7a_criterion3_a_box_that_cannot_be_is_refused_in_words(project: Path) -> None:
    kept = keep_data(project, hamlet().xml(), "a map")
    reader = MapReader()
    with pytest.raises(PlaceMapError, match=r"^box: 700 x 300 m is above the limit"):
        reader.box(project, kept.name, BoxRequest(width_m=700))
    far = reader.box(project, kept.name, BoxRequest(east_m=5000, width_m=100, height_m=100))
    assert far.empty
    assert far.buildings == 0


def test_wp210c7a_criterion6_a_5_mb_map_is_summarised_within_a_second(project: Path) -> None:
    town = Map()
    for row in range(150):
        for column in range(100):
            x, y = column * 12.0 - 600, row * 12.0 - 900
            town.box(x, y, x + 8, y + 8, building="house", name=f"number {row} {column}" * 4)
    data = town.xml()
    assert 5_000_000 < len(data) < 8_000_000
    kept = keep_data(project, data, "a map")
    reader = MapReader()
    plan = reader.plan(project, kept.name)
    assert len(plan.outlines) == 5_000
    assert plan.outlines_cut
    reader.box(project, kept.name, BoxRequest(width_m=600, height_m=600))  # the first reading
    taken = []
    for east in (10, 20, 30):
        started = time.perf_counter()
        found = reader.box(project, kept.name, BoxRequest(east_m=east, width_m=600, height_m=600))
        taken.append(time.perf_counter() - started)
    assert found.buildings > 2_000
    assert min(taken) < 1.0, taken


def test_wp210c7a_criterion4_after_a_restart_the_upload_is_gone_and_nothing_is_left(
    project: Path,
) -> None:
    before = files(project)
    first = MapUploads(piece_bytes=PIECE)
    upload = first.start(project, 5000).upload_id
    first.add(project, upload, 0, b"a" * PIECE)
    restarted = MapUploads(piece_bytes=PIECE)
    with pytest.raises(UploadNotFoundError, match="start again"):
        restarted.add(project, upload, 1, b"a" * PIECE)
    with pytest.raises(UploadNotFoundError):
        restarted.finish(project, upload)
    assert files(project) == before
    first.close()


def test_wp210c7a_criterion4_abandoned_uploads_count_until_they_are_cleared(
    project: Path,
) -> None:
    uploads = MapUploads(piece_bytes=PIECE, idle_s=0.5)
    for _ in range(uploads.max_uploads):
        uploads.start(project, 5000)
    with pytest.raises(UploadStateError, match="being sent"):
        uploads.start(project, 5000)
    deadline = time.monotonic() + 10
    while uploads.open_count() and time.monotonic() < deadline:
        time.sleep(0.01)
    uploads.start(project, 5000)
    assert uploads.open_count() == 1
    uploads.close()


def test_wp210c7a_criterion4_one_byte_over_the_limit_is_refused(
    project: Path, uploads: MapUploads
) -> None:
    with pytest.raises(UploadRefusedError, match="256 MB"):
        uploads.start(project, osm_limits.MAX_FILE_BYTES + 1)
    assert uploads.open_count() == 0
    uploads.cancel(project, uploads.start(project, osm_limits.MAX_FILE_BYTES).upload_id)


def street_map() -> Map:
    """Two named streets and a lane, over 3 km, so that the plan has an overview."""
    town = Map()
    town.way([(-4000, 0), (-3999, 0), (4000, 0)], highway="primary", name="Long Street")
    town.way([(0, -1200), (0, 1200)], highway="residential", name="Side Road")
    town.way([(100, 100), (200, 100)], highway="service")
    town.box(20, 20, 30, 30, building="house")
    return town


def test_wp210c7a_criterion6_streets_and_the_overview_of_a_large_map(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = MapReader()
    data = street_map().xml()
    kept = reader.keep(project, data, "the file")
    # read when it was kept: not parsed again
    monkeypatch.setattr(place_plan, "load_map", None)
    assert [s.name for s in reader.streets(project, kept.name).streets] == [
        "Long Street",
        "Side Road",
    ]
    near = reader.plan(project, kept.name)
    assert not near.overview
    assert {o.kind for o in near.outlines} == {"road", "building"}
    assert {o.name for o in near.outlines} == {"Long Street", "Side Road", None}
    far = reader.plan(project, kept.name, span_m=12000)
    assert far.overview
    assert far.window_m[2] - far.window_m[0] >= 3000
    # water and the larger streets only; points closer than the drawing can show are dropped
    assert {o.kind for o in far.outlines} == {"road"}
    assert sorted(o.name for o in far.outlines if o.name) == ["Long Street"]
    assert len(far.outlines[0].points_m) == 2


def test_wp210c7a_criterion6_a_refused_map_is_not_read_again(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = keep_data(project, hamlet().xml(), "the file")
    reads: list[str] = []
    real = place_plan.load_map

    def counted(root: Path, name: str) -> LoadedMap:
        reads.append(name)
        return real(root, name)

    monkeypatch.setattr(place_plan, "load_map", counted)
    monkeypatch.setattr(osm_limits, "MAX_FEATURE_POSITIONS", 5)
    reader = MapReader()
    for ask in (reader.plan, reader.streets, reader.plan):
        with pytest.raises(OsmLimitError, match="MAX_FEATURE_POSITIONS"):
            ask(project, kept.name)
    assert reads == [kept.name]


def test_wp210c7a_criterion4_reading_stops_at_the_limit_of_elements(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What bounds the memory of a small crafted file is counted as it is parsed.
    assert osm_limits.MAX_ELEMENTS <= 1_000_000
    assert osm_limits.MAX_REFERENCES <= 2_000_000
    assert osm_limits.MAX_TOTAL_TAGS <= 1_500_000
    assert osm_limits.MAX_TOTAL_TEXT_CHARS <= 8 * 2**20
    monkeypatch.setattr(osm_limits, "MAX_ELEMENTS", 3)
    with pytest.raises(OsmLimitError, match="MAX_ELEMENTS"):
        keep_data(project, hamlet().xml(), "the file")
    assert not list((project / "documents").rglob("*.osm"))


def test_wp210c7a_criterion1_the_job_counts_only_what_the_box_can_see(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    town = Map()
    town.box(-5, -5, 5, 5, building="house")
    town.way(
        [(3000 + 100 * math.cos(a / 50), 100 * math.sin(a / 50)) for a in range(314)],
        closed=True,
        natural="water",
    )
    kept = keep_data(project, town.xml(), "a map")
    reader = MapReader()
    plan = reader.plan(project, kept.name)
    at = BoxRequest(east_m=plan.start_east_m, north_m=plan.start_north_m)
    found = reader.box(project, kept.name, at)
    assert found.buildings == 1
    monkeypatch.setattr(osm_limits, "MAX_BOX_AREA_EDGES", 100)
    make_place_scene(project, PlaceParameters(map=kept.name, box=found.box))
    assert get_document(project, "scene", "place").data["objects"]


def test_wp210c7a_criterion2_a_street_is_where_the_map_has_it(project: Path) -> None:
    town = Map()
    town.way([(-10, 40), (0, 40), (10, 40)], highway="residential", name="High Street")
    town.way([(-200, -40), (200, -40)], highway="service")
    kept = keep_data(project, town.xml(), "a map")
    (street,) = MapReader().streets(project, kept.name).streets
    assert (street.east_m, street.north_m) == pytest.approx((0, 40), abs=0.5)


def test_wp210c7a_criterion5_the_summary_counts_the_box_it_was_asked_about(project: Path) -> None:
    town = Map()
    town.box(-5, -5, 5, 5, building="house")
    town.box(153, 0, 160, 8, building="house")  # 3 m beyond the box
    town.box(-160, 0, -153, 8, building="house")
    kept = keep_data(project, town.xml(), "a map")
    assert MapReader().box(project, kept.name, BoxRequest()).buildings == 1


def test_wp210c7a_criterion6_another_map_gives_another_plan(project: Path) -> None:
    reader = MapReader()
    first = keep_data(project, hamlet().xml(), "a map")
    second = keep_data(project, street_map().xml(), "a map")
    assert len(reader.plan(project, first.name).outlines) > 10
    assert len(reader.plan(project, second.name).outlines) < 10
    assert len(reader.plan(project, first.name).outlines) > 10


def test_wp210c7a_criterion4_a_file_that_is_all_there_waits_for_its_turn(project: Path) -> None:
    data = hamlet().xml()
    waiting = MapUploads(piece_bytes=PIECE, idle_s=0.05, complete_s=60)
    try:
        upload = send(waiting, project, data)
        time.sleep(0.3)  # behind another map, far longer than a silent upload may be
        assert waiting.finish(project, upload).size_bytes == len(data)
    finally:
        waiting.close()


def test_wp210c7a_criterion4_stop_while_reading_takes_the_file_away(
    project: Path, uploads: MapUploads
) -> None:
    data = hamlet().xml()

    def stopped(root: str | os.PathLike[str], given: bytes, shown: str) -> KeptMap:
        uploads.cancel(project, upload)
        return keep_data(root, given, shown)

    upload = send(uploads, project, data)
    with pytest.raises(UploadNotFoundError):
        uploads.finish(project, upload, stopped)
    assert not list((project / "documents").rglob("*.osm"))
    # a file the project had already is not taken from it
    keep_data(project, data, "a map")
    upload = send(uploads, project, data)
    with pytest.raises(UploadNotFoundError):
        uploads.finish(project, upload, stopped)
    assert len(list((project / "documents").rglob("*.osm"))) == 1


def test_wp210c7a_criterion7_the_time_to_build_has_the_reading_of_the_map_in_it(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = keep_data(project, hamlet().xml(), "a map")
    quick = MapReader().box(project, kept.name, BoxRequest()).time
    ticks = iter((0.0, 20.0))
    monkeypatch.setattr(place_plan, "perf_counter", lambda: next(ticks))
    slow = MapReader().box(project, kept.name, BoxRequest()).time
    assert slow.low_s - quick.low_s == pytest.approx(20, abs=2)
    assert slow.high_s - quick.high_s == pytest.approx(60, abs=2)


@pytest.mark.parametrize(
    ("houses_at", "start"),
    [(((600.0, 600.0), (620.0, 600.0), (600.0, 620.0)), True), (((0.0, 0.0),), False)],
    ids=["a village off the middle", "at the middle"],
)
def test_wp210c7a_criterion1_the_box_starts_where_the_most_buildings_are(
    project: Path, houses_at: tuple[tuple[float, float], ...], start: bool
) -> None:
    town = Map()
    for x, y in houses_at:
        town.box(x, y, x + 10, y + 10, building="house")
    for y in (-700, 700):  # so that the middle of the data is where the map was drawn from
        town.way([(-700, y), (700, y)], highway="residential")
    kept = keep_data(project, town.xml(), "a map")
    reader = MapReader()
    plan = reader.plan(project, kept.name)
    box = BoxRequest(east_m=plan.start_east_m, north_m=plan.start_north_m)
    assert reader.box(project, kept.name, box).buildings == len(houses_at)
    assert ((plan.start_east_m, plan.start_north_m) != (0, 0)) is start
