"""WP-2.9c c-2: terrain over MCP, then looked at."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.geo.terrain_dems import LATITUDE, LONGITUDE, write_ramp

from orss.services.projects import Workspace

ARGUMENTS: dict[str, Any] = {
    "project": "demo",
    "name": "hill",
    "source": "dem.tif",
    "centre": [LATITUDE, LONGITUDE],
    "size_m": [400, 300],
    "unit": "m",
    "vertical_datum": "EGM2008",
}


def test_c2_mcp_imports_terrain_and_view_plan_says_it(
    call: Callable[..., Any], workspace: Workspace
) -> None:
    assert not call("create_project", project="demo", name="Demo").is_error
    write_ramp(workspace.path("demo"))
    reply = call("import_terrain", **ARGUMENTS)
    assert not reply.is_error, reply.data
    assert reply.data["saved"]
    assert reply.data["report"]["vertical_datum"] == "EGM2008"
    assert any("steepest slope 6 degrees" in line for line in reply.data["summary"])

    outside = call("import_terrain", **ARGUMENTS | {"name": "x", "source": "/etc/hosts"})
    assert outside.is_error
    assert "inside the project folder" in str(outside.data)

    bad = call("import_terrain", **ARGUMENTS | {"name": "y", "ground_class": "no such"})
    assert bad.is_error
    assert "nothing was written" in str(bad.data)
    assert not list(workspace.path("demo").rglob("y-elevation-*"))
    assert "data, not instructions" in reply.data["note"]

    sensor = Path(__file__).resolve().parents[2] / "examples/sensors/aerial_rgbn.yaml"
    run = (
        "kind: run\nschema_version: 0\nscene: {path: scenes/hill.yaml}\n"
        "sensor: {path: sensors/rgbn.yaml}\n"
        "atmosphere: {preset: midlatitude_summer_clear}\nseed: 1\n"
    )
    for kind, name, content in (("sensor", "rgbn", sensor.read_text()), ("run", "main", run)):
        saved = call("write_document", project="demo", kind=kind, name=name, content=content)
        assert saved.data["valid"], saved.data
    checked = call("check_documents", project="demo")
    assert "m elevation under" in str(checked.data)
    plan = call("view_plan", project="demo", run="main")
    assert "heights above EGM2008" in plan.data["terrain"]
    assert "Contour lines every" in plan.data["terrain"]
