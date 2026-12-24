"""WP-2.10c2: the time said before a place is built."""

import json
import math
import re
from pathlib import Path

import pytest
from tests.services.place.small_map import ORIGIN, hamlet

from orss.services import place_map
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.place_job import PlaceParameters, register_place_operation, start_place_scene
from orss.services.place_map import PlaceBox, box_time, keep_map, summarise_place
from orss.services.place_request import estimate_place
from orss.services.projects import create_project


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


def kept(project: Path, data: bytes) -> str:
    source = project.parent / "area.osm"
    source.write_bytes(data)
    return keep_map(project, source).name


def box(side_m: float = 200) -> PlaceBox:
    return PlaceBox(
        latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1], width_m=side_m, height_m=side_m
    )


@pytest.mark.parametrize(
    ("work", "measured_s"), [(3.6, 5.5), (6.4, 12.0), (14.8, 34.0), (6.7, 5.6)]
)
def test_wp210c2_the_range_holds_the_timings_it_was_fitted_on(
    work: float, measured_s: float
) -> None:
    found = box_time(work, 600.0**2)
    assert found.low_s < measured_s < found.high_s


@pytest.mark.parametrize(("work", "low_s", "high_s"), [(1.0, 1, 9), (10.0, 8, 47), (30.0, 35, 180)])
def test_wp210c2_the_range_follows_the_fit(work: float, low_s: float, high_s: float) -> None:
    # middle = max(1.05 * work**1.3, 2), low = 0.4 * middle, high = 2 * middle + 5, whole seconds
    found = box_time(work, 600.0**2)
    assert (found.low_s, found.high_s) == (low_s, high_s)


@pytest.mark.parametrize(("width", "height"), [(600.0, 600.0), (600.0, 150.0), (130.0, 600.0)])
def test_wp210c2_past_a_minute_a_box_that_takes_under_30_s_is_named(
    width: float, height: float
) -> None:
    assert box_time(6.4, width * height).warning is None
    found = box_time(30.0, width * height)
    assert found.high_s > 60
    side = int(re.search(r"about (\d+) x", found.warning).group(1))  # type: ignore[union-attr, arg-type]
    # quick work w: 2 * 1.05 * w**1.3 + 5 = 30, so w = 6.72; the same things per square metre
    quick = (12.5 / 1.05) ** (1 / 1.3)
    expected = max(math.sqrt(width * height * quick / 30.0), 100.0)
    assert expected - 10 < side <= expected
    assert f"up to {found.high_s:.0f} s" in found.warning  # type: ignore[operator]


@pytest.mark.parametrize(("side", "warned"), [(200, False), (600, True)])
def test_wp210c2_the_submit_states_a_time_by_area_and_size_of_file(
    project: Path, side: int, warned: bool
) -> None:
    name = kept(project, hamlet().xml())
    found = estimate_place(PlaceParameters(map=name, box=box(side)), str(project))
    # 10 + 90 * area / 600 m squared, a file of a few kilobytes adds nothing
    assert found.time_max_s == round(10 + 90 * (side / 600) ** 2)
    assert found.time_s == 1.0
    assert ("A box of about" in found.basis) is warned
    if warned:
        named = int(re.search(r"about (\d+) x", found.basis).group(1))  # type: ignore[union-attr]
        smaller = estimate_place(PlaceParameters(map=name, box=box(named)), str(project))
        assert smaller.time_max_s is not None
        assert smaller.time_max_s <= 30


def test_wp210c2_a_large_map_file_lengthens_the_estimate(project: Path) -> None:
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "big.osm").write_bytes(b" " * 14_000_000)
    found = estimate_place(PlaceParameters(map="big.osm", box=box()), str(project))
    # 14 MB of XML at 7 MB/s is 2 s, twice that at the upper end
    assert found.time_s == 3.0
    assert found.time_max_s == 24.0


def test_wp210c2_the_summary_says_when_building_may_be_slow(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(place_map, "_TIME_S", 1000.0)  # so that the hamlet is "slow"
    name = kept(project, hamlet().xml())
    said = summarise_place(project, name, box()).time
    assert said.warning is not None
    assert said.high_s > 60


def test_wp210c2_every_route_gives_a_cancelled_job_one_second(
    project: Path, tmp_path: Path
) -> None:
    name = kept(project, hamlet().xml())
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    given = PlaceParameters(map=name, box=box())
    for status in (
        start_place_scene(runner, given, project_root=project),
        runner.submit("scene.from_map", given, project_root=project),
    ):
        runner.cancel(status.job_id)
        record = next((tmp_path / "jobs").rglob(f"{status.job_id}/job.json"), None)
        record = record or next(project.rglob(f"{status.job_id}/job.json"))
        assert json.loads(record.read_text())["cancel_grace_s"] == 1.0


def test_wp210c2_the_submit_counts_the_size_of_the_file(project: Path, tmp_path: Path) -> None:
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "big.osm").write_bytes(b" " * 14_000_000)
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    given = PlaceParameters(map="big.osm", box=box())
    before = runner.estimate("scene.from_map", given, project_root=project)
    status = runner.submit("scene.from_map", given, project_root=project)
    runner.cancel(status.job_id)
    for found in (before, status.cost_estimate):
        assert found is not None
        assert found.time_max_s == 24.0
