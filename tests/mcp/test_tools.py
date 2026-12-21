"""Tool behaviour through a real MCP client session (in process)."""

from collections.abc import Callable
from typing import Any, get_args

import pytest

from orss.mcp import content, tools
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace
from orss.services.specs.documents import check_text
from orss.services.specs.preset_catalog import list_presets

from .conftest import Reply

Call = Callable[..., Reply]


@pytest.mark.parametrize("kind", get_args(content.DocumentKind))
@pytest.mark.parametrize("size", get_args(content.ExampleSize))
def test_every_example_is_valid_without_warnings(kind: Any, size: Any) -> None:
    checked = check_text(content.example(kind, size), kind=kind)
    assert checked.ok
    assert checked.issues == ()


@pytest.fixture
def project(call: Call) -> Call:
    """A project 'demo' holding the full examples under the name 'main'."""
    assert call("create_project", project="demo", name="Demo").data["created"]
    for kind in ("scene", "sensor", "atmosphere", "run"):
        saved = call(
            "write_document",
            project="demo",
            kind=kind,
            name="main",
            content=content.example(kind, "full"),
        )
        assert saved.data["saved"], saved.data
    return call


def test_the_full_examples_make_a_run_that_checks_clean(project: Call) -> None:
    checked = project("check_documents", project="demo")
    assert checked.data["valid"]
    assert checked.data["runs"][0]["uses"]["scene"] == "scenes/main.yaml r1"


def test_guide_and_project_listing(project: Call) -> None:
    guide = project("get_guide")
    assert guide.data == {"projects": ["demo"]}
    assert "check_documents(project)" in guide.blocks[0]
    listed = project("open_project")
    assert listed.data["projects"] == [{"project": "demo", "name": "Demo"}]
    opened = project("open_project", project="demo", limit=3)
    assert opened.data["documents_total"] == 4
    assert len(opened.data["documents"]) == 3
    rest = project("open_project", project="demo", limit=3, cursor=opened.data["next_cursor"])
    assert [d["kind"] for d in rest.data["documents"]] == ["run"]


def test_invalid_content_is_a_result_with_paths_and_saves_nothing(project: Call) -> None:
    reply = project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch={"objects": {"car_1": {"material": "nope"}}, "sun": {"solar_zenith_deg": 120}},
    )
    assert not reply.is_error
    assert not reply.data["valid"]
    assert not reply.data["saved"]
    assert "changed" not in reply.data
    paths = {issue["path"]: issue["message"] for issue in reply.data["issues"]}
    assert "'asphalt'" in paths["/objects/car_1/material"]
    assert "less than 90" in paths["/sun/solar_zenith_deg"]
    assert project("get_document", project="demo", kind="scene", name="main").data["revision"] == 1


def test_an_edit_that_breaks_a_saved_run_is_noticed_and_repaired(project: Call) -> None:
    edited = project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch=[
            {
                "op": "replace",
                "path": "/materials/grass/reflectance",
                "value": {"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.1, 0.2]},
            }
        ],
    )
    assert edited.data["saved"]
    assert edited.data["project_runs"] == ["main"]
    broken = project("check_documents", project="demo", run="main")
    assert not broken.data["valid"]
    assert {i["code"] for i in broken.data["issues"]} == {"spectrum_outside_grid"}
    assert not project("check_documents", project="demo").data["valid"]

    restored = project(
        "restore_revision",
        project="demo",
        kind="scene",
        name="main",
        revision=1,
        base_revision=2,
    )
    assert restored.data["revision"] == 3
    assert restored.data["project_runs"] == ["main"]
    assert project("check_documents", project="demo").data["valid"]


def test_a_stale_base_revision_hints_the_number_to_use(project: Call) -> None:
    project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch={"metadata": {"name": "x"}},
    )
    reply = project(
        "write_document",
        project="demo",
        kind="scene",
        name="main",
        content=content.example("scene", "full"),
        base_revision=1,
    )
    assert reply.is_error
    assert reply.data["error"]["code"] == "revision_conflict"
    assert reply.data["error"]["message"].endswith("base_revision=2.")
    assert reply.data["error"]["details"]["current_number"] == 2


def test_dry_run_and_text_return(project: Call) -> None:
    reply = project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch='[{"op":"replace","path":"/sun/solar_zenith_deg","value":30}]',
        dry_run=True,
        return_text=True,
    )
    assert reply.data["valid"]
    assert not reply.data["saved"]
    assert "solar_zenith_deg: 30.0" in reply.blocks[0]
    assert "project_runs" not in reply.data


def test_a_long_document_is_paged(project: Call) -> None:
    whole = project("get_document", project="demo", kind="scene", name="main").blocks[0]
    pieces: list[str] = []
    offset: int | None = 0
    while offset is not None:
        page = project(
            "get_document", project="demo", kind="scene", name="main", offset=offset, max_chars=300
        )
        pieces.extend(page.blocks)
        offset = page.data.get("next_offset")
    assert "".join(pieces) == whole
    assert len(pieces) > 1


def test_history_and_diff(project: Call) -> None:
    project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch={"sun": {"solar_zenith_deg": 30}},
        message="higher sun",
    )
    history = project("get_history", project="demo", kind="scene", name="main", limit=1)
    assert history.data["total"] == 2
    assert history.data["revisions"][0]["message"] == "higher sun"
    assert history.data["revisions"][0]["author"] == "mcp"
    diff = project("get_history", project="demo", kind="scene", name="main", compare_from=1)
    assert "+  solar_zenith_deg: 30.0" in diff.blocks[0]


def test_check_one_document_on_its_own(call: Call) -> None:
    good = call("check_documents", content=content.example("scene", "minimal"))
    assert good.data == {"valid": True}
    bad = call("check_documents", content={"kind": "scene", "schema_version": 0})
    assert not bad.data["valid"]
    assert "/sun" in {i["path"] for i in bad.data["issues"]}


@pytest.mark.parametrize(
    "arguments",
    [{}, {"run": "main"}, {"project": "demo", "content": "kind: scene"}],
)
def test_check_needs_one_clear_target(project: Call, arguments: dict[str, str]) -> None:
    reply = project("check_documents", **arguments)
    assert reply.is_error
    assert reply.data["error"]["code"] == "invalid_arguments"


def test_check_of_a_project_without_runs_says_so(call: Call) -> None:
    call("create_project", project="empty", name="Empty")
    assert call("check_documents", project="empty").data["error"]["code"] == "no_runs"


def test_schemas_and_presets(call: Call) -> None:
    examples = call("get_schema", kind="sensor")
    assert examples.blocks == [
        content.example("sensor", "minimal"),
        content.example("sensor", "full"),
    ]
    schema = call("get_schema", kind="scene", detail="json_schema")
    assert "objects" in schema.data["properties"]
    listed = call("describe_preset")
    assert "sentinel2a_msi" in listed.data["sensor_presets"]
    assert "none" in listed.data["atmosphere_presets"]
    sensor = call("describe_preset", preset="sentinel2a_msi")
    assert sensor.data["band_count"] == 13
    assert len(sensor.data["bands"]) == 13
    big = call("describe_preset", preset="generic_vnir_swir_10nm")
    assert big.data["band_count"] == 211
    assert "bands" not in big.data
    air = call("describe_preset", preset="us_standard_clear")
    assert air.data["kind"] == "atmosphere"
    assert air.data["model"]["type"] == "standard_profile"
    assert "kind: sensor" in call("describe_preset", preset="landsat8_oli", full=True).blocks[0]
    unknown = call("describe_preset", preset="bad")
    assert unknown.is_error
    assert "sentinel2a_msi" in unknown.data["error"]["issues"][0]["message"]


def test_service_errors_keep_their_shared_form(project: Call) -> None:
    missing = project("open_project", project="nothing")
    assert missing.is_error
    assert missing.data["error"]["code"] == "project_not_found"
    assert "'demo'" in missing.data["error"]["message"]
    path = project(
        "patch_document",
        project="demo",
        kind="scene",
        name="main",
        patch=[{"op": "remove", "path": "/objects/car_9"}],
    )
    assert path.data["error"]["code"] == "patch_path"
    assert "office" in path.data["error"]["details"]["existing"]


@pytest.mark.parametrize("slug", ["../outside", "/etc", "a/b", "..", "A", "x" * 65])
def test_a_path_is_never_accepted_as_a_project(call: Call, workspace: Workspace, slug: str) -> None:
    for tool, extra in (
        ("open_project", {}),
        ("create_project", {"name": "n"}),
        ("list_jobs", {}),
        ("get_document", {"kind": "scene", "name": "main"}),
    ):
        reply = call(tool, project=slug, **extra)
        assert reply.is_error, (tool, reply.data)
        assert str(workspace.path) not in str(reply.data)
    assert call("open_project").data["projects"] == []


def test_no_result_names_the_workspace_path(project: Call, workspace: Workspace) -> None:
    root = str(workspace.path("demo").parent)
    for reply in (
        project("open_project", project="demo"),
        project("get_document", project="demo", kind="scene", name="nothing"),
        project("check_documents", project="demo"),
        project("list_jobs"),
    ):
        assert root not in str(reply.data) + "".join(reply.blocks)


def test_bad_arguments_name_the_field_and_the_accepted_ones(call: Call) -> None:
    reply = call("write_document", project="demo", kind="scene", name="main", content="", bogus=1)
    error = reply.data["error"]
    assert error["code"] == "invalid_arguments"
    assert error["field_errors"][0]["path"] == "bogus"
    assert "base_revision" in error["valid"]
    assert call("nonsense").data["error"]["code"] == "unknown_tool"


def test_oversized_arguments_are_refused(call: Call, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("orss.mcp.server.MAX_REQUEST_BYTES", 100)
    reply = call("check_documents", content="x" * 200)
    assert reply.data["error"]["code"] == "too_large"


def test_an_internal_fault_is_not_blamed_on_the_caller(
    call: Call, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise ValueError("secret detail /server/path")

    monkeypatch.setattr(tools, "check_text", boom)
    reply = call("check_documents", content="kind: scene")
    assert reply.is_error
    assert reply.data["error"]["code"] == "internal_error"
    assert "secret" not in str(reply.data)
    assert "secret detail" in caplog.text


def test_jobs_are_listed_watched_and_cancelled(project: Call, runner: JobRunner) -> None:
    done = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}, project="demo")
    watched = project("watch_job", job_id=done.job_id, wait_s=30)
    assert watched.data["state"] == "succeeded"
    assert watched.data["result"]["steps_completed"] == 1
    long = runner.submit("test.sleep_count", {"steps": 10_000}, project="demo", label="long")
    try:
        listed = project("list_jobs", project="demo", limit=1)
        assert listed.data["jobs"][0]["label"] == "long"
        assert listed.data["next_cursor"]
        running = project("watch_job", job_id=long.job_id)
        assert running.data["state"] in ("queued", "starting", "running")
        short = project("watch_job", job_id=long.job_id, wait_s=0.1)
        assert short.data["timed_out"]
        cancelled = project("cancel_job", job_id=long.job_id)
        assert cancelled.data["job_id"] == long.job_id
    finally:
        runner.cancel(long.job_id)
        ended = runner.wait(long.job_id, 60)
    assert ended.status.state == "cancelled"
    only = project("list_jobs", states=["cancelled"])
    assert [job["job_id"] for job in only.data["jobs"]] == [long.job_id]
    assert project("watch_job", job_id="job-000000000000").data["error"]["code"] == "unknown_job"


@pytest.mark.parametrize("preset", list_presets("sensor"))
def test_the_full_scene_works_with_every_sensor_preset(project: Call, preset: str) -> None:
    saved = project(
        "write_document",
        project="demo",
        kind="run",
        name="preset",
        content={
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"preset": preset},
            "atmosphere": {"preset": "us_standard_clear"},
            "seed": 1,
        },
    )
    assert saved.data["saved"], saved.data
