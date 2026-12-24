"""WP-2.10c2: what the first picture of a place shows, what is said about missing models, a map
in the PBF form, and a process that is killed while it writes."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from tests.scene.recipes.fake_library import make_library
from tests.services.place.small_map import ORIGIN, Map, hamlet, pbf_of

from orss.errors import TargetExistsError
from orss.services.geometry.run import check_project_run
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.place_job import (
    PlaceParameters,
    PlaceResult,
    make_place_scene,
    register_place_operation,
    start_place_scene,
)
from orss.services.place_map import PlaceBox, keep_map
from orss.services.projects import create_project, get_document, list_documents, save_document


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


def parameters(project: Path, town: Map, side_m: float = 200, **more: object) -> PlaceParameters:
    source = project.parent / "area.osm"
    source.write_bytes(town.xml())
    return PlaceParameters(map=keep_map(project, source).name, box=box(side_m), **more)


def document(project: Path, kind: str, name: str = "place") -> dict:
    return yaml.safe_load(get_document(project, kind, name).text)


def far_house() -> Map:
    """One house north-east of the middle and nothing else: its near corner is at (80, 85)."""
    town = Map()
    town.box(80, 85, 90, 95, building="house", height="6")
    return town


# ------------------------------------------------------------------------------ the camera


@pytest.mark.parametrize(("side", "altitude"), [(200, 230.0), (300, 230.0), (600, 460.0)])
def test_wp210c2_the_picture_holds_the_one_mapped_house_and_shows_150_m_or_more(
    project: Path, side: int, altitude: float
) -> None:
    result = make_place_scene(project, parameters(project, far_house(), side))
    acquisition = document(project, "run")["acquisition"]
    camera = result.camera
    east, north = acquisition["scene_centre_offset_m"]
    assert abs(85 - east) <= camera.image_width_m / 2
    assert abs(90 - north) <= camera.image_height_m / 2
    assert acquisition["sensor_altitude_m"] == altitude
    assert camera.sensor_altitude_m == altitude
    assert list(camera.scene_centre_offset_m) == [east, north]
    assert camera.image_height_m >= max(150, side / 2)
    assert f"{altitude:g} m up" in camera.note
    assert "-" not in camera.note
    problems = {p.code for p in check_project_run(project, "place").geometry.problems}
    assert problems <= {"out_of_view"}


def test_wp210c2_nearest_the_middle_where_pictures_hold_the_same(project: Path) -> None:
    town = Map()
    town.box(-5, -5, 5, 5, building="house", height="6")
    result = make_place_scene(project, parameters(project, town, 600))
    assert result.camera.scene_centre_offset_m == (0.0, 0.0)
    assert "looks at the middle of the box" in result.camera.note


def test_wp210c2_a_height_that_is_set_is_kept(project: Path) -> None:
    result = make_place_scene(project, parameters(project, far_house(), sensor_altitude_m=120))
    assert document(project, "run")["acquisition"]["sensor_altitude_m"] == 120
    assert result.camera.image_width_m == pytest.approx(104.7, abs=0.1)


def test_wp210c2_the_projects_own_drone_camera_sets_the_height(project: Path) -> None:
    make_place_scene(project, parameters(project, far_house()))
    sensor = get_document(project, "sensor", "uav_multispectral")
    longer = sensor.text.replace("focal_length_mm: 5.5", "focal_length_mm: 11")
    assert longer != sensor.text
    save_document(
        project, "sensor", "uav_multispectral", longer, base_revision=sensor.revision.number
    )
    result = make_place_scene(project, parameters(project, far_house(), replace=True))
    assert result.camera.sensor_altitude_m == 460.0


# ---------------------------------------------------------------------- no 3D models


def test_wp210c2_what_is_simple_for_want_of_models_is_said_once(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")
    result = make_place_scene(project, parameters(project, hamlet()))
    said = (
        "Trees and street lamps are simple shapes and there are no cars because no 3D models "
        "are here; get them with `orss data get models`."
    )
    assert result.models_note == said
    assert document(project, "scene")["metadata"]["description"].count(said) == 1


def test_wp210c2_with_models_for_all_there_is_no_such_sentence(
    project: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(make_library(tmp_path / "library")))
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")
    town = far_house()
    town.node(0, 0, natural="tree")
    result = make_place_scene(project, parameters(project, town))
    assert result.models_note is None


# ------------------------------------------------------------------------------- PBF


def test_wp210c2_a_pbf_map_runs_through_the_job(project: Path, tmp_path: Path) -> None:
    source = tmp_path / "area.osm.pbf"
    source.write_bytes(pbf_of(hamlet()))
    kept = keep_map(project, source)
    assert kept.name.endswith(".osm.pbf")
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    status = start_place_scene(
        runner, PlaceParameters(map=kept.name, box=box()), project_root=project
    )
    done = runner.wait(status.job_id, timeout_s=60)
    assert done.status.state == "succeeded", done.status.error
    result = PlaceResult.model_validate(runner.result(status.job_id).result)
    assert result.buildings == 6
    assert result.objects["buildings"] == 6


# --------------------------------------------------------------------------- killed

_KILLED = """
import os, signal, sys
from orss.services import place_commit, place_job
from orss.services.place_map import PlaceBox

root, name, box, at, replace = sys.argv[1:]
count = 0

def counted(real):
    def save(*args, **kwargs):
        global count
        if not kwargs.get("dry_run"):
            count += 1
            if count == int(at):
                os.kill(os.getpid(), signal.SIGKILL)
        return real(*args, **kwargs)
    return save

place_commit.save_document = counted(place_commit.save_document)
place_commit.save_run_before_scene = counted(place_commit.save_run_before_scene)
place_job.make_place_scene(root, place_job.PlaceParameters(
    map=name, box=PlaceBox.model_validate_json(box), replace=replace == "yes"))
"""


def _killed(project: Path, given: PlaceParameters, at: int, replace: bool = False) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _KILLED, str(project), given.map,
         given.box.model_dump_json(exclude_none=True), str(at), "yes" if replace else "no"],
        capture_output=True,
        timeout=120,
    )  # fmt: skip
    assert done.returncode != 0
    assert done.returncode < 0 or sys.platform == "win32", done.stderr.decode()


def names(project: Path, kind: str) -> list[str]:
    return [d.name for d in list_documents(project, kind).documents]


@pytest.mark.skipif(sys.platform == "win32", reason="there is no SIGKILL")
@pytest.mark.parametrize("at", [1, 2, 3], ids=["before-sensor", "before-run", "before-scene"])
def test_wp210c2_a_kill_between_the_writes_leaves_no_scene_and_can_be_tried_again(
    project: Path, at: int
) -> None:
    given = parameters(project, hamlet())
    _killed(project, given, at)
    assert names(project, "scene") == []
    assert names(project, "run") == (["place"] if at == 3 else [])
    result = make_place_scene(project, given)
    assert not result.replaced
    assert names(project, "scene") == ["place"] == names(project, "run")


@pytest.mark.skipif(sys.platform == "win32", reason="there is no SIGKILL")
def test_wp210c2_a_kill_while_replacing_leaves_the_old_scene(project: Path) -> None:
    given = parameters(project, hamlet())
    make_place_scene(project, given)
    before = get_document(project, "scene", "place").text
    _killed(project, given.model_copy(update={"seed": 2}), 2, replace=True)
    assert get_document(project, "scene", "place").text == before


def test_wp210c2_ac5_a_run_without_a_scene_that_a_person_edited_is_not_overwritten(
    project: Path,
) -> None:
    given = parameters(project, hamlet())
    make_place_scene(project, given)
    run = get_document(project, "run", "place")
    save_document(project, "run", "place", run.text + "# mine\n", base_revision=run.revision.number)
    (project / "documents" / "scenes" / "place.yaml").unlink()
    with pytest.raises(TargetExistsError):
        make_place_scene(project, given)
