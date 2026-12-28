"""Run summaries, layout warnings, the plan image and what an edit would do, through the client."""

import base64
import io
from typing import Any

import anyio
from mcp_types import CallToolResult, ImageContent
from PIL import Image

from mcp import Client
from orss.mcp import content
from orss.mcp.server import build_server
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace

from .conftest import Reply
from .test_tools import Call, project

__all__ = ["project"]

MAX_PLAN_BYTES = 200_000


def _move(object_id: str, up_m: float, east_m: float = -15, north_m: float = 12) -> list[Any]:
    path = f"/objects/{object_id}/transform/translation_m"
    return [{"op": "replace", "path": path, "value": [east_m, north_m, up_m]}]


def _layout(run: dict[str, Any]) -> list[str]:
    return [i["code"] for i in run.get("issues", []) if i["document"] == "layout"]


def _patch(project: Call, kind: str, patch: Any, **more: Any) -> Reply:
    return project("patch_document", project="demo", kind=kind, name="main", patch=patch, **more)


def test_a_clean_scene_has_a_summary_and_no_layout_warnings(project: Call) -> None:
    checked = project("check_documents", project="demo").data
    run = checked["runs"][0]
    assert _layout(run) == []
    summary = run["summary"]
    # 120 m up, 3.45 um pixels, 8 mm lens... the full example sensor: H * p / f.
    assert summary["gsd_nadir_m"] > 0
    assert summary["objects"] == {"total": 5, "in_view": 5, "partly": 0, "out": 0}
    east = summary["footprint_m"]["east"]
    assert east[1] == -east[0] > 0
    assert summary["camera"]["position_m"] == [0.0, 0.0, 120.0]
    # The sun is at azimuth 220, zenith 50: shadows fall to 40, tan(50 deg) = 1.19 per metre.
    assert summary["shadows"]["towards_azimuth_deg"] == 40.0
    assert abs(summary["shadows"]["length_m_per_m_height"] - 1.192) < 0.002
    assert "occlusion" in checked["scope"]


def test_a_buried_object_is_a_warning_and_the_dry_run_says_so_first(project: Call) -> None:
    tried = _patch(project, "scene", _move("office", -1), dry_run=True).data
    assert not tried["saved"]
    (gained,) = tried["runs_new_problems"]
    assert gained["runs"] == ["main"]
    assert [p["code"] for p in gained["problems"]] == ["partly_below_ground"]
    assert "runs_would_break" not in tried
    assert _layout(project("check_documents", project="demo").data["runs"][0]) == []

    saved = _patch(project, "scene", _move("office", -1)).data
    assert saved["saved"]
    assert saved["runs_new_problems"] == tried["runs_new_problems"]
    checked = project("check_documents", project="demo").data
    assert checked["valid"]
    assert _layout(checked["runs"][0]) == ["partly_below_ground"]

    # Nothing new: the same problem is not reported again.
    again = _patch(project, "scene", {"metadata": {"name": "other"}}).data
    assert "runs_new_problems" not in again


def test_a_camera_below_a_roof(project: Call) -> None:
    tried = _patch(project, "sensor", {"platform": {"altitude_m": 3}}, dry_run=True).data
    codes = [p["code"] for p in tried["runs_new_problems"][0]["problems"]]
    assert "object_above_camera" in codes


def test_dry_runs_say_which_runs_would_break(project: Call) -> None:
    narrow = {"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.1, 0.2]}
    patch = {"materials": {"grass": {"reflectance": narrow}}}
    tried = _patch(project, "scene", patch, dry_run=True).data
    (broken,) = tried["runs_would_break"]
    assert broken["run"] == "main"
    assert broken["issues"][0]["code"] == "spectrum_outside_grid"
    assert "was_already_invalid" not in broken
    assert project("check_documents", project="demo").data["valid"]

    assert _patch(project, "scene", patch).data["runs_now_invalid"]
    later = _patch(project, "scene", {"metadata": {"name": "x"}}, dry_run=True).data
    assert later["runs_would_break"][0]["was_already_invalid"]


def test_a_dry_run_write_reports_the_same(project: Call) -> None:
    text = content.example("scene", "full").replace("[-15, 12, 3]", "[-15, 12, -1]")
    tried = project(
        "write_document",
        project="demo",
        kind="scene",
        name="main",
        content=text,
        base_revision=1,
        dry_run=True,
    ).data
    assert tried["runs_new_problems"][0]["problems"][0]["code"] == "partly_below_ground"
    new_run = project(
        "write_document",
        project="demo",
        kind="run",
        name="second",
        content=content.example("run", "full"),
        dry_run=True,
    ).data
    assert new_run["valid"]
    assert new_run["runs_checked"] == ["second"]
    assert "runs_would_break" not in new_run


def test_a_second_run_does_not_repeat_the_warnings(project: Call) -> None:
    project(
        "write_document",
        project="demo",
        kind="run",
        name="other",
        content=content.example("run", "full"),
    )
    saved = _patch(project, "scene", _move("office", -1)).data
    assert saved["runs_new_problems"][0]["runs"] == ["main", "other"]
    runs = project("check_documents", project="demo").data["runs"]
    repeated = [i for i in runs[1]["issues"] if i["document"] == "layout"]
    assert repeated[0]["same_as_run"] == runs[0]["run"]
    assert "message" not in repeated[0]


def test_view_plan_returns_a_small_png(
    project: Call, workspace: Workspace, runner: JobRunner
) -> None:
    server = build_server(workspace, runner)

    async def go() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool("view_plan", {"project": "demo", "run": "main"})

    result = anyio.run(go)
    assert not result.is_error
    (image,) = [b for b in result.content if isinstance(b, ImageContent)]
    assert image.mime_type == "image/png"
    data = base64.b64decode(image.data)
    assert len(data) <= MAX_PLAN_BYTES
    picture = Image.open(io.BytesIO(data))
    assert picture.format == "PNG"
    assert picture.size == (1140, 800)
    assert "stored data" in result.content[1].text  # type: ignore[union-attr]


def test_view_plan_of_a_broken_run_says_why(project: Call) -> None:
    narrow = {"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.1, 0.2]}
    _patch(project, "scene", {"materials": {"grass": {"reflectance": narrow}}})
    reply = project("view_plan", project="demo", run="main")
    assert reply.is_error
    assert reply.data["error"]["issues"][0]["code"] == "spectrum_outside_grid"
    assert project("view_plan", project="demo", run="nope").is_error


def test_estimate_run_gives_preview_and_full_seconds(project: Call) -> None:
    times = project("estimate_run", project="demo", run="main").data
    assert 0 < times["preview"]["low_s"] <= times["full"]["low_s"] < times["full"]["high_s"]
    assert project("estimate_run", project="demo", run="nope").is_error


def test_sun_path_gives_hourly_angles_and_the_day_edges(project: Call) -> None:
    path = project("sun_path", date="2024-06-21", latitude_deg=51.5, longitude_deg=0.0).data
    assert len(path["points"]) == 25
    assert path["sunrise_utc"] < "05:00" < "19:00" < path["sunset_utc"]
    assert project("sun_path", date="2024-06-21", latitude_deg=99, longitude_deg=0).is_error


def test_a_run_too_large_only_at_full_quality_says_so_per_quality(project: Call) -> None:
    """WP-1.17a."""
    bands = {"type": "regular", "start_nm": 450, "stop_nm": 850, "step_nm": 10, "fwhm_nm": 12}
    camera = {"type": "gsd", "gsd_m": 0.3, "swath_m": 4915.2}
    _patch(
        project,
        "sensor",
        [
            {"op": "replace", "path": "/bands", "value": bands},
            {"op": "replace", "path": "/camera", "value": camera},
        ],
    )
    checked = project("check_documents", project="demo").data
    assert checked["valid"]
    qualities = checked["runs"][0]["qualities"]
    assert qualities["preview"] == {"can_run": True}
    assert not qualities["full"]["can_run"]
    assert "for one layer" in qualities["full"]["reason"]


def test_wp217h_check_documents_refuses_a_sun_too_low_for_the_atmosphere(project: Call) -> None:
    low = {"sun": {"type": "angles", "solar_zenith_deg": 75, "solar_azimuth_deg": 220}}
    _patch(project, "scene", low)
    run = project("check_documents", project="demo").data["runs"][0]
    assert not run["valid"]
    assert any("zenith angles up to 70 degrees" in i["message"] for i in run["issues"])


def test_wp218b_a_scene_of_a_few_pixels_is_said_by_the_check(project: Call) -> None:
    assert "framing" not in project("check_documents", project="demo").data["runs"][0]
    camera = {"type": "gsd", "gsd_m": 10.0, "swath_m": 2560.0}
    _patch(project, "sensor", [{"op": "replace", "path": "/camera", "value": camera}])
    said = project("check_documents", project="demo").data["runs"][0]["framing"]
    assert said.startswith("Scene is small: about ")
    assert "of 256 x 256 pixels" in said
    assert "acquisition.image_size_px: [32, 32] crops to it" in said
    _patch(project, "run", {"acquisition": {"image_size_px": [32, 32]}})
    assert "framing" not in project("check_documents", project="demo").data["runs"][0]
