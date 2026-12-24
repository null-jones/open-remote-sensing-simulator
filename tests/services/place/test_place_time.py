"""WP-2.10c2: the time said before a place is built."""

import re
from pathlib import Path

import pytest
from tests.services.place.small_map import ORIGIN, hamlet

from orss.services import place_map
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.place_job import (
    PlaceParameters,
    estimate_place,
    register_place_operation,
    start_place_scene,
)
from orss.services.place_map import PlaceBox, box_time, keep_map, summarise_place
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


@pytest.mark.parametrize(("work", "measured_s"), [(3.6, 5.5), (6.4, 12.0), (14.8, 34.0)])
def test_wp210c2_the_range_holds_the_three_timings_it_was_fitted_on(
    work: float, measured_s: float
) -> None:
    found = box_time(work, 600)
    assert found.low_s < measured_s < found.high_s


def test_wp210c2_past_a_minute_a_box_that_takes_under_30_s_is_named() -> None:
    assert box_time(6.4, 600).warning is None
    found = box_time(30.0, 600)
    assert found.high_s > 60
    side = int(re.search(r"about (\d+) x", found.warning).group(1))  # type: ignore[union-attr, arg-type]
    assert 100 <= side < 600
    # the same things per square metre in that box take under 30 s even at the upper end
    assert box_time(30.0 * (side / 600) ** 2, side).high_s <= 30
    assert f"up to {found.high_s:.0f} s" in found.warning  # type: ignore[operator]


def test_wp210c2_the_summary_and_the_submit_say_the_same_range(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(place_map, "_TIME_S", 1000.0)  # so that the hamlet is "slow"
    name = kept(project, hamlet().xml())
    said = summarise_place(project, name, box()).time
    registry = OperationRegistry()
    register_place_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    given = PlaceParameters(map=name, box=box())
    before = runner.estimate("scene.from_map", given, project_root=project)
    status = start_place_scene(runner, given, project_root=project)
    runner.cancel(status.job_id)
    for estimate in (before, status.cost_estimate):
        assert estimate is not None
        assert (estimate.time_s, estimate.time_max_s) == (said.low_s, said.high_s)
        assert said.warning is not None
        assert estimate.basis.startswith(said.warning)


@pytest.mark.parametrize("data", [b"not a map", b"<osm><node", b""])
def test_wp210c2_a_map_that_cannot_be_read_does_not_break_the_estimate(
    project: Path, data: bytes
) -> None:
    folder = project / "documents" / "scenes" / "maps"
    folder.mkdir(parents=True)
    (folder / "bad.osm").write_bytes(data)
    found = estimate_place(PlaceParameters(map="bad.osm", box=box()), str(project))
    assert found.time_s is not None
    assert found.time_max_s is not None
    assert found.time_s < found.time_max_s
    assert "was not read" in found.basis


def test_wp210c2_the_new_estimator_flag_keeps_other_operations_as_they_were() -> None:
    from orss.services.jobs.models import OperationSpec

    assert (
        OperationSpec(
            name="a", function="a:b", parameters="a:b", result="a:b"
        ).estimate_reads_project
        is False
    )
