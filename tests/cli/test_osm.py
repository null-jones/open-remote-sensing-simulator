"""WP-2.13i: ``orss scene new osm``, a scene from an OpenStreetMap extract in one command."""

import json
import shutil
from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import make_library
from typer.testing import CliRunner, Result

from orss.cli.main import app
from orss.osm import read_osm
from orss.scene.recipes.assets import AssetLibrary
from orss.services.osm_scene import scene_from_extract
from orss.services.specs.documents import check_file

HAMLET = Path(__file__).parents[1] / "fixtures" / "hamlet.osm"
BBOX = "44.9993,-30.0012,45.0007,-29.9988"


@pytest.fixture(autouse=True)
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    shutil.copy(HAMLET, "area.osm")
    return tmp_path


def osm(*arguments: str) -> Result:
    return CliRunner().invoke(app, ["scene", "new", "osm", *arguments])


@pytest.mark.parametrize("name", ["scene.yaml", "scene.yml", "scene.json"])
def test_it_writes_the_scene_of_the_service_and_says_what_was_assumed(name: str) -> None:
    result = osm("area.osm", "--bbox", BBOX, "--seed", "7", "-o", name, "-v")
    assert result.exit_code == 0, result.output
    expected = scene_from_extract(
        read_osm("area.osm"), (44.9993, -30.0012, 45.0007, -29.9988), seed=7
    )
    found = check_file(Path(name), "scene")
    assert found.ok, found.errors
    if name.endswith(".json"):
        assert json.loads(Path(name).read_text("utf-8")) == json.loads(
            json.dumps(expected.document)
        )
    assert result.stdout.startswith("315 objects from 8 ways\n")
    for line in expected.report:
        assert line in result.stdout
    assert "Credit © OpenStreetMap contributors (ODbL 1.0, https://opendatacommons.org/" in (
        result.stdout
    )
    assert result.stderr == f"wrote {name}\n"
    written = Path(name).read_text("utf-8")
    assert "© OpenStreetMap contributors" in written
    assert "ODbL 1.0" in written


def test_an_existing_file_is_replaced_only_when_told() -> None:
    Path("scene.yaml").write_text("mine", encoding="utf-8")
    result = osm("area.osm", "--bbox", BBOX, "--out", "scene.yaml")
    assert result.exit_code == 1
    assert result.stderr == (
        "error: out: scene.yaml exists; give --overwrite to replace it, or another name\n"
    )
    assert Path("scene.yaml").read_text("utf-8") == "mine"
    assert osm("area.osm", "--bbox", BBOX, "-o", "scene.yaml", "--overwrite").exit_code == 0
    assert Path("scene.yaml").read_text("utf-8").startswith("kind: scene")


def test_the_extract_is_never_overwritten() -> None:
    Path("area.json").write_text("{}", encoding="utf-8")
    result = osm("area.json", "--bbox", BBOX, "-o", "area.json", "--overwrite")
    assert result.exit_code == 1
    assert result.stderr == "error: out: is the extract itself\n"
    assert Path("area.json").read_text("utf-8") == "{}"


@pytest.mark.parametrize(
    ("mistake", "arguments", "code", "message"),
    [
        (
            "bbox of another place",
            ["area.osm", "--bbox", "1,1,1.001,1.001"],
            1,
            "error: bbox lies outside the extract; the extract's data covers "
            "44.99951,-30.00114,45.00063,-29.99886 (south,west,north,east). Check the box, "
            "or give --allow-empty for bare ground",
        ),
        (
            "latitude and longitude swapped",
            ["area.osm", "--bbox", "-30.0012,44.9993,-29.9988,45.0007"],
            1,
            "error: bbox lies outside the extract;",
        ),
        (
            "south above north",
            ["area.osm", "--bbox", "45.0007,-30.0012,44.9993,-29.9988"],
            1,
            "error: bbox south must be below north, both from -90 to 90\n",
        ),
        (
            "three numbers",
            ["area.osm", "--bbox", "44.9993,-30.0012,45.0007"],
            1,
            "error: bbox takes four numbers, south,west,north,east, in degrees, separated by "
            "commas; got '44.9993,-30.0012,45.0007'\n",
        ),
        (
            "spaces in place of commas",
            ["area.osm", "--bbox", "44.9993 -30.0012 45.0007 -29.9988"],
            1,
            "error: bbox takes four numbers",
        ),
        (
            "a negative seed",
            ["area.osm", "--bbox", BBOX, "--seed", "-1"],
            1,
            "error: seed must be a whole number from 0 to",
        ),
        ("no such file", ["nowhere.osm", "--bbox", BBOX], 2, "'nowhere.osm': cannot be read:"),
        ("a folder", [".", "--bbox", BBOX], 2, "not a regular file"),
        ("not an extract", ["junk.osm", "--bbox", BBOX], 1, "junk.osm"),
        (
            "an extract with nothing in it",
            ["empty.osm", "--bbox", BBOX],
            1,
            "error: bbox holds nothing of the extract; the extract holds no nodes.",
        ),
    ],
)
def test_mistakes_say_what_is_wrong_and_write_nothing(
    mistake: str, arguments: list[str], code: int, message: str
) -> None:
    Path("junk.osm").write_text("hello", encoding="utf-8")
    Path("empty.osm").write_text('<osm version="0.6"></osm>', encoding="utf-8")
    result = osm(*arguments, "-o", "scene.yaml")
    assert result.exit_code == code, (mistake, result.output)
    assert message in result.stderr, (mistake, result.stderr)
    assert result.stdout == ""
    assert not Path("scene.yaml").exists()


def test_bare_ground_only_when_asked_for() -> None:
    nowhere = "45.01,-30.0012,45.011,-29.9988"  # a kilometre north of the hamlet
    assert osm("area.osm", "--bbox", nowhere, "-o", "s.yaml").exit_code == 1
    result = osm("area.osm", "--bbox", nowhere, "-o", "s.yaml", "--allow-empty")
    assert result.exit_code == 0, result.output
    assert "bare ground only" in result.stdout
    assert check_file(Path("s.yaml"), "scene").ok


def test_the_output_suffix_and_a_folder_that_cannot_be_written() -> None:
    result = osm("area.osm", "--bbox", BBOX, "-o", "scene.txt")
    assert result.exit_code == 1
    assert result.stderr == "error: out: must end in .yaml, .yml, .json\n"
    Path("a_file").write_text("", encoding="utf-8")
    result = osm("area.osm", "--bbox", BBOX, "-o", "a_file/scene.yaml")
    assert result.exit_code == 2
    named = Path("a_file/scene.yaml")
    assert result.stderr == f"error: cannot write {named}: a_file is a file, not a folder\n"


def test_a_scene_too_large_for_a_document_is_not_written(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("orss.services.osm_file.MAX_DOCUMENT_BYTES", 1000)
    result = osm("area.osm", "--bbox", BBOX, "-o", "scene.yaml")
    assert result.exit_code == 1
    assert "write a .json file (smaller) or use a smaller bbox" in result.stderr
    assert not Path("scene.yaml").exists()


def test_the_report_is_short_unless_all_of_it_is_asked_for() -> None:
    whole = osm("area.osm", "--bbox", BBOX, "-o", "a.yaml", "--verbose").stdout.splitlines()
    short = osm("area.osm", "--bbox", BBOX, "-o", "b.yaml").stdout.splitlines()
    assert len(short) <= 11 < len(whole)
    assert short[0] == whole[0]
    assert short[1].startswith("the bbox reaches past the extract's data")
    assert short[2].startswith("assumed for buildings: ")
    assert short[-1] == whole[-1]
    assert short[-1].startswith("Credit ")
    assert short[-2] == f"-v lists all {len(whole) - 2} lines"


def test_the_short_report_says_how_much_is_not_drawn() -> None:
    trees = "".join(
        f'<node id="{9000 + i}" lat="45.0" lon="-30.0"><tag k="natural" v="tree"/></node>'
        for i in range(30)
    )
    text = Path("area.osm").read_text("utf-8")
    Path("area.osm").write_text(text.replace("</osm>", trees + "</osm>"), "utf-8")
    short = osm("area.osm", "--bbox", BBOX, "-o", "a.yaml").stdout.splitlines()
    # they stand on the road: none is drawn
    assert "not drawn: 30 mapped things (30 trees)" in short
    assert len(short) <= 11


def test_an_asset_library_gives_the_scene_of_python_with_the_same_library(here: Path) -> None:
    root = make_library(here / "library")
    result = osm("area.osm", "--bbox", BBOX, "--seed", "7", "-o", "out/scene.json", "--assets",
                 str(root))  # fmt: skip
    assert result.exit_code == 0, result.output
    bbox = (44.9993, -30.0012, 45.0007, -29.9988)
    expected = scene_from_extract(
        read_osm("area.osm"), bbox, seed=7, library=AssetLibrary.open([root])
    )
    written = json.loads(Path("out/scene.json").read_text("utf-8"))
    assert written == json.loads(json.dumps(expected.document))
    meshes = {
        o["geometry"]["path"]
        for o in written["objects"].values()
        if o["geometry"]["type"] == "mesh"
    }
    assert meshes
    assert all(Path("out", path).is_file() for path in meshes)
    assert check_file(Path("out/scene.json"), "scene").ok


def test_buildings_plain_writes_the_scene_without_roofs_and_facades() -> None:
    """WP-2.10e: ``--buildings plain``; another word is refused with what would do."""
    result = osm("area.osm", "--bbox", BBOX, "--buildings", "plain", "-o", "plain.json")
    assert result.exit_code == 0, result.output
    objects = json.loads(Path("plain.json").read_text("utf-8"))["objects"].values()
    assert not any({"roof", "facade"} & set(o["geometry"]) for o in objects)
    refused = osm("area.osm", "--bbox", BBOX, "--buildings", "grand", "-o", "no.json")
    assert refused.exit_code != 0
    assert "detailed" in refused.output
    assert "plain" in refused.output
