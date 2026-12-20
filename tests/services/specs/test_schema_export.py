"""JSON Schema export (WP-1.2 AC8)."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.services.specs.documents import SPEC_MODELS
from orss.services.specs.schema_export import (
    JSON_SCHEMA_DIALECT,
    export_json_schemas,
    json_schema,
    render_json_schemas,
    stale_json_schemas,
)

REPO = Path(__file__).resolve().parents[3]
COMMITTED = REPO / "schemas"


def walk(node: object) -> list[dict[str, Any]]:
    """Every JSON object in a schema."""
    found: list[dict[str, Any]] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            found.append(item)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def test_committed_schemas_are_current() -> None:
    """WP-1.2 AC8: committed schemas/ match the models; run `orss schema export` if not."""
    assert stale_json_schemas(COMMITTED) == []
    assert sorted(p.name for p in COMMITTED.glob("*.json")) == sorted(render_json_schemas())


def test_export_is_deterministic(tmp_path: Path) -> None:
    """WP-1.2 AC8: two exports are byte-for-byte identical."""
    first = {p.name: p.read_bytes() for p in export_json_schemas(tmp_path / "a")}
    second = {p.name: p.read_bytes() for p in export_json_schemas(tmp_path / "b")}
    assert first == second
    assert set(first) == {
        "scene.schema.json",
        "sensor.schema.json",
        "atmosphere.schema.json",
        "run.schema.json",
    }
    assert all(text.endswith(b"\n") for text in first.values())


def test_stale_detection(tmp_path: Path) -> None:
    """WP-1.2 AC8: a missing or edited schema file is reported as stale."""
    export_json_schemas(tmp_path)
    assert stale_json_schemas(tmp_path) == []
    (tmp_path / "run.schema.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "scene.schema.json").unlink()
    assert stale_json_schemas(tmp_path) == ["scene.schema.json", "run.schema.json"]


@pytest.mark.parametrize("kind", list(SPEC_MODELS))
def test_schema_is_form_ready(kind: str) -> None:
    """WP-1.2 AC8: titles, descriptions, enums or consts, bounds and defaults are present."""
    schema = json_schema(kind)
    assert schema["$schema"] == JSON_SCHEMA_DIALECT
    assert schema["$id"].endswith(f"/{kind}.schema.json")
    assert schema["additionalProperties"] is False
    assert schema["required"][:2] == ["kind", "schema_version"]
    assert schema["properties"]["kind"]["const"] == kind
    objects = walk(schema)
    # Every property of every model has a title and a description.
    for model in [schema, *schema.get("$defs", {}).values()]:
        assert model.get("title"), model
        for name, prop in model.get("properties", {}).items():
            assert prop.get("title"), (model["title"], name)
            assert prop.get("description"), (model["title"], name)
    assert any("default" in o for o in objects) or kind == "atmosphere"
    assert any("minimum" in o or "exclusiveMinimum" in o for o in objects)
    assert any("maximum" in o or "exclusiveMaximum" in o for o in objects) or kind == "atmosphere"


def test_specific_schema_content() -> None:
    """WP-1.2 AC8: unions carry a discriminator, enums list their values, bounds are exact."""
    scene = json_schema("scene")
    sun = scene["properties"]["sun"]
    assert sun["discriminator"]["propertyName"] == "type"
    assert set(sun["discriminator"]["mapping"]) == {"angles", "time"}
    angles = scene["$defs"]["SunAngles"]["properties"]
    assert (angles["solar_zenith_deg"]["minimum"], angles["solar_zenith_deg"]["maximum"]) == (0, 90)
    assert angles["solar_azimuth_deg"]["exclusiveMaximum"] == 360
    assert "clockwise from north" in angles["solar_azimuth_deg"]["description"]
    assert scene["properties"]["materials"]["propertyNames"]["pattern"] == "^[a-z][a-z0-9_-]{0,63}$"
    atmosphere = json_schema("atmosphere")
    profile = atmosphere["$defs"]["StandardProfileAtmosphere"]["properties"]["profile"]
    assert "midlatitude_summer" in profile["enum"]
    assert (
        atmosphere["$defs"]["StandardProfileAtmosphere"]["properties"]["aod_550nm"]["default"]
        == 0.1
    )
    run = json_schema("run")
    assert run["properties"]["outputs"]["default"] == ["radiance"]
    sensor = json_schema("sensor")
    assert sensor["$defs"]["Detector"]["properties"]["bit_depth"]["default"] == 12


def test_schema_accepts_examples_shape() -> None:
    """WP-1.2 AC8: schemas are plain JSON (no Python objects) and round-trip through json."""
    for text in render_json_schemas().values():
        assert json.loads(text) == json.loads(json.dumps(json.loads(text)))


# --------------------------------------------------------------------------- CLI


def test_cli_schema_export(tmp_path: Path) -> None:
    """WP-1.2 AC8: `orss schema export` writes the schemas; --check reports staleness."""
    runner = CliRunner()
    app = build_app()
    out = tmp_path / "schemas"
    result = runner.invoke(app, ["schema", "export", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == sorted(render_json_schemas())
    assert "wrote" in result.output
    result = runner.invoke(app, ["schema", "export", "--out", str(out), "--check"])
    assert result.exit_code == 0
    assert "up to date" in result.output
    (out / "sensor.schema.json").write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["schema", "export", "--out", str(out), "--check"])
    assert result.exit_code == 1
    assert "sensor.schema.json" in result.output
    assert (out / "sensor.schema.json").read_text("utf-8") == "{}"  # --check writes nothing


def test_cli_schema_help() -> None:
    """WP-1.2 AC8: `orss schema` lists the export command."""
    result = CliRunner().invoke(build_app(), ["schema"])
    assert "export" in result.output
