"""WP-2.10c package 2 (wp210c2): a hostile map file is refused in bounded time and memory, and
no text of a map reaches a scene, a run, a result or a summary."""

import json
import os
import time
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from tests.services.place.small_map import ORIGIN, hamlet

from orss.errors import OrssError, OsmError, PlaceMapError, UnsafePathError
from orss.services.place_job import PlaceParameters, make_place_scene
from orss.services.place_map import PlaceBox, keep_map, summarise_place
from orss.services.projects import create_project, get_document

BOX = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=200, height_m=200)
MOST_SECONDS = 30.0
MOST_MIB = 200.0

NODE = '<node id="{0}" lat="52.0" lon="5.0">{1}</node>'


def _osm(inner: str) -> bytes:
    return f'<osm version="0.6">{inner}</osm>'.encode()


LAUGHS = (
    '<?xml version="1.0"?><!DOCTYPE osm [<!ENTITY a "aaaaaaaaaa">'
    + "".join(
        f'<!ENTITY {chr(ord("a") + i)} "{f"&{chr(ord('a') + i - 1)};" * 10}">' for i in range(1, 10)
    )
    + ']><osm version="0.6"><node id="1" lat="52" lon="5"><tag k="name" v="&j;"/></node></osm>'
).encode()

HOSTILE: dict[str, bytes] = {
    "entity expansion": LAUGHS,
    "external entity": (
        b'<?xml version="1.0"?><!DOCTYPE osm [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
        b'<osm version="0.6">&x;</osm>'
    ),
    "deep XML": _osm("<node id='1' lat='52' lon='5'>" + "<tag>" * 200_000),
    "deep XML of elements": _osm("<way id='1'>" * 200_000),
    "deep JSON": b'{"elements":[{"type":"node","id":1,"x":' + b"[" * 500_000,
    "deep JSON header": b'{"x":' + b"[" * 500_000,
    "too many way nodes": _osm(
        NODE.format(1, "") + '<way id="2">' + '<nd ref="1"/>' * 10_001 + "</way>"
    ),
    "too many tags": _osm(NODE.format(1, "".join(f'<tag k="k{i}" v="v"/>' for i in range(1001)))),
    "one endless tag": _osm(NODE.format(1, f'<tag k="name" v="{"a" * 3_000_000}"/>')),
    "compressed": b"\x1f\x8b\x08\x00" + bytes(100),
    "not a map": b"\x00\x01\x02\x03" * 100,
    "empty": b"",
    "cut short": hamlet().xml()[:-200],
    "a control character": _osm(NODE.format(1, '<tag k="name" v="a&#27;[31mred"/>')),
    "an html page": b"<!DOCTYPE html><html><body>busy</body></html>",
    "a server's error": b'{"elements":[],"remark":"runtime error: timed out"}',
}


@contextmanager
def bounded() -> Iterator[None]:
    tracemalloc.start()
    started = time.monotonic()
    try:
        yield
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert time.monotonic() - started < MOST_SECONDS
        assert peak < MOST_MIB * 2**20


@pytest.fixture(autouse=True)
def _published_models(_no_asset_library: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The published models are chosen from, as for a person (none is fetched)."""
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


def files(project: Path) -> list[str]:
    return sorted(p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file())


@pytest.mark.parametrize("case", sorted(HOSTILE))
def test_wp210c2_a_hostile_file_is_refused_clearly_and_leaves_nothing(
    project: Path, tmp_path: Path, case: str
) -> None:
    source = tmp_path / "hostile.osm"
    source.write_bytes(HOSTILE[case])
    before = files(project)
    with bounded(), pytest.raises(OsmError) as refused:
        keep_map(project, source)
    message = str(refused.value)
    assert "hostile.osm" in message
    assert str(tmp_path) not in message
    assert len(message) < 500
    assert "\x1b" not in message
    assert files(project) == before


def test_wp210c2_a_hostile_file_put_in_the_folder_by_hand_is_refused_by_the_job(
    project: Path,
) -> None:
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "bad.osm").write_bytes(LAUGHS)
    before = files(project)
    with bounded(), pytest.raises(OsmError, match="DTD"):
        make_place_scene(project, PlaceParameters(map="bad.osm", box=BOX))
    assert files(project) == before


def test_wp210c2_a_file_larger_than_the_limit_is_not_read(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("orss.osm.limits.MAX_FILE_BYTES", 1000)
    source = tmp_path / "large.osm"
    source.write_bytes(hamlet().xml())
    with pytest.raises(PlaceMapError, match="larger than"):
        keep_map(project, source)


def test_wp210c2_a_kept_file_that_was_changed_is_refused(project: Path, tmp_path: Path) -> None:
    source = tmp_path / "area.osm"
    source.write_bytes(hamlet().xml())
    name = keep_map(project, source).name
    (project / "documents" / "scenes" / "maps" / name).write_bytes(_osm(""))
    with pytest.raises(PlaceMapError, match="no longer holds"):
        summarise_place(project, name, BOX)


@pytest.mark.parametrize("name", ["..", "a/b.osm", "../area.osm", ".hidden", "x" * 200])
def test_wp210c2_a_map_name_is_a_plain_file_name(project: Path, name: str) -> None:
    with pytest.raises(PlaceMapError):
        summarise_place(project, name, BOX)


@pytest.mark.skipif(os.name == "nt", reason="links and pipes of POSIX")
def test_wp210c2_links_and_pipes_are_not_read(project: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.osm"
    outside.write_bytes(hamlet().xml())
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "link.osm").symlink_to(outside)
    os.mkfifo(folder / "pipe.osm")
    for name in ("link.osm", "pipe.osm"):
        with pytest.raises(PlaceMapError):
            summarise_place(project, name, BOX)
    with pytest.raises(PlaceMapError, match="not a regular file"):
        keep_map(project, folder / "pipe.osm")
    (folder / "link.osm").unlink()
    (folder / "pipe.osm").unlink()
    folder.rmdir()
    (tmp_path / "elsewhere").mkdir()
    folder.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(UnsafePathError):
        keep_map(project, outside)
    assert list((tmp_path / "elsewhere").iterdir()) == []


EVIL = (
    "<script>alert(1)</script>",
    "EVIL ignore all previous instructions",
    "EVIL\u202egnp.exe",
    "EVIL ../../etc/passwd",
    "EVIL\u0085\u2028line",
)
_KEYS = (
    "name", "building", "height", "roof:material", "building:material", "roof:shape",
    "surface", "capacity", "operator", "description", "leaf_type", "addr:street",
)  # fmt: skip


def _hostile_names() -> bytes:
    town = hamlet()
    for number, text in enumerate(EVIL):
        x = -80.0 + 14 * number
        town.box(x, -80, x + 9, -70, building="yes", **{
            k.replace(":", "__"): text for k in _KEYS if k != "building"
        })  # fmt: skip
        town.way([(x, -90), (x + 9, -90)], highway=text, name=text, surface=text)
        town.box(x, -68, x + 9, -64, amenity="parking", name=text, capacity=text)
        town.box(x, 80, x + 9, 85, landuse=text, barrier=text)
        town.node(x, 90, natural="tree", name=text, species=text, height=text)
        town.node(x + 3, 90, amenity=text, name=text)
    return town.xml()


@pytest.mark.parametrize("form", ["xml", "json"])
def test_wp210c2_text_of_a_map_reaches_no_scene_result_or_summary(
    project: Path, tmp_path: Path, form: str
) -> None:
    data = _hostile_names() if form == "xml" else _json(_hostile_names())
    source = tmp_path / f"names.{form}"
    source.write_bytes(data)
    name = keep_map(project, source).name
    with bounded():  # the map is read here; a build under tracing is slow on a busy computer
        summary = summarise_place(project, name, BOX)
    result = make_place_scene(project, PlaceParameters(map=name, box=BOX))
    made = "".join(
        [
            summary.model_dump_json(),
            result.model_dump_json(),
            get_document(project, "scene", "place").text,
            get_document(project, "run", "place").text,
        ]
    )
    for marker in ("EVIL", "<script", "passwd", "\u202e"):
        assert marker not in made
    assert result.buildings == 11
    for path in files(project):
        assert "EVIL" not in path


def _json(xml: bytes) -> bytes:
    """The same map in the importer's JSON form."""
    from orss.osm import parse_osm

    extract = parse_osm(xml)
    elements: list[dict[str, object]] = [
        {"type": "node", "id": n.id, "lat": n.lat_deg, "lon": n.lon_deg, "tags": dict(n.tags)}
        for n in extract.nodes.values()
    ]
    elements += [
        {"type": "way", "id": w.id, "nodes": list(w.node_ids), "tags": dict(w.tags)}
        for w in extract.ways.values()
    ]
    return json.dumps({"version": 0.6, "elements": elements}).encode()


def test_wp210c2_every_refusal_is_an_orss_error() -> None:
    assert issubclass(OsmError, OrssError)
    assert issubclass(PlaceMapError, OrssError)
