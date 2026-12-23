"""JSON Schema export (WP-1.2 AC8)."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.errors import SchemaExportError
from orss.services.specs.documents import SPEC_MODELS
from orss.services.specs.schema_export import (
    JSON_SCHEMA_DIALECT,
    check_json_schemas,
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
    assert check_json_schemas(COMMITTED).ok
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
        "dataset.schema.json",
        "material_pack_build_request.schema.json",
    }
    assert all(text.endswith(b"\n") for text in first.values())


def test_stale_and_extra_detection(tmp_path: Path) -> None:
    """WP-1.2 AC8: missing, edited and extra schema files are reported."""
    export_json_schemas(tmp_path)
    assert check_json_schemas(tmp_path).ok
    (tmp_path / "run.schema.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "scene.schema.json").unlink()
    (tmp_path / "old.schema.json").write_text("{}", encoding="utf-8")
    result = check_json_schemas(tmp_path)
    assert result.stale == ("scene.schema.json", "run.schema.json")
    assert result.extra == ("old.schema.json",)
    assert stale_json_schemas(tmp_path) == ["scene.schema.json", "run.schema.json"]
    assert check_json_schemas(tmp_path / "missing").stale == tuple(render_json_schemas())


def test_export_failures_are_clean(tmp_path: Path) -> None:
    """WP-1.2 AC8: a file as --out, a directory named like a schema and symlinks are refused."""
    file_out = tmp_path / "file"
    file_out.write_text("x", encoding="utf-8")
    with pytest.raises(SchemaExportError, match="not a directory"):
        export_json_schemas(file_out)
    with pytest.raises(SchemaExportError, match="not a directory"):
        check_json_schemas(file_out)
    out = tmp_path / "out"
    (out / "scene.schema.json").mkdir(parents=True)
    with pytest.raises(SchemaExportError, match="not a regular file"):
        export_json_schemas(out)
    planted = tmp_path / "planted"
    planted.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (planted / "sensor.schema.json").symlink_to(victim)
    with pytest.raises(SchemaExportError, match="symbolic link"):
        export_json_schemas(planted)
    assert victim.read_text("utf-8") == "keep"
    link_dir = tmp_path / "linkdir"
    link_dir.symlink_to(tmp_path / "out", target_is_directory=True)
    with pytest.raises(SchemaExportError, match="symbolic link"):
        export_json_schemas(link_dir)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions as non-root",
)
def test_read_only_directory(tmp_path: Path) -> None:
    """WP-1.2 AC8: an unwritable directory is a clean error and leaves no temporary files."""
    out = tmp_path / "ro"
    out.mkdir()
    out.chmod(0o500)
    try:
        with pytest.raises(SchemaExportError, match="cannot write"):
            export_json_schemas(out)
        with pytest.raises(SchemaExportError, match="cannot create"):
            export_json_schemas(out / "sub")
    finally:
        out.chmod(0o700)
    assert list(out.iterdir()) == []


def test_export_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2 AC8: a failure while writing leaves the previous file intact and no temporary file."""
    export_json_schemas(tmp_path)
    before = (tmp_path / "scene.schema.json").read_bytes()

    def broken_replace(self: Path, target: Path) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", broken_replace)
    with pytest.raises(SchemaExportError, match="No space left"):
        export_json_schemas(tmp_path)
    assert (tmp_path / "scene.schema.json").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(render_json_schemas())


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
    assert (
        angles["solar_zenith_deg"]["minimum"],
        angles["solar_zenith_deg"]["exclusiveMaximum"],
    ) == (0, 90)
    assert angles["solar_azimuth_deg"]["exclusiveMaximum"] == 360
    assert "clockwise from north" in angles["solar_azimuth_deg"]["description"]
    assert scene["properties"]["materials"]["propertyNames"]["pattern"] == "^[a-z][a-z0-9_-]{0,63}$"
    assert scene["properties"]["objects"]["propertyNames"]["pattern"] == "^[a-z][a-z0-9_-]{0,63}$"
    assert scene["then"] == {"required": ["origin"]}
    assert scene["$defs"]["Material"]["properties"]["brdf"]["title"] == "BRDF"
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


def test_cli_schema_export_errors(tmp_path: Path) -> None:
    """WP-1.2 AC8: unusable output directories give one-line errors and exit code 2."""
    runner = CliRunner()
    file_out = tmp_path / "file"
    file_out.write_text("x", encoding="utf-8")
    result = runner.invoke(build_app(), ["schema", "export", "--out", str(file_out)])
    assert result.exit_code == 2
    assert "error:" in result.output
    assert "Traceback" not in result.output
    out = tmp_path / "out"
    runner.invoke(build_app(), ["schema", "export", "--out", str(out)])
    (out / "extra.schema.json").write_text("{}", encoding="utf-8")
    result = runner.invoke(build_app(), ["schema", "export", "--out", str(out), "--check"])
    assert result.exit_code == 1
    assert "extra.schema.json" in result.output


def test_cli_schema_help() -> None:
    """WP-1.2 AC8: `orss schema` lists the export command."""
    result = CliRunner().invoke(build_app(), ["schema"])
    assert "export" in result.output


@pytest.mark.parametrize(
    ("args", "allowed"),
    [(["--version"], set()), (["doctor", "--json"], {"pydantic", "pydantic_core"})],
)
def test_other_commands_do_not_load_the_spec_models(args: list[str], allowed: set[str]) -> None:
    """WP-1.2: `orss --version` and `orss doctor` import no spec module (typer itself imports
    pydantic when running a command, so pydantic is allowed for doctor only)."""
    import os
    import subprocess
    import sys

    code = (
        "import sys\nfrom orss.cli.main import main\n"
        f"sys.argv = ['orss', *{args!r}]\n"
        "try:\n    main()\nexcept SystemExit:\n    pass\n"
        "loaded = {m for m in sys.modules if m.startswith(('orss.specs', 'orss.services.specs'))}\n"
        "roots = ('pydantic', 'pydantic_core', 'yaml')\n"
        "loaded |= {m.split('.')[0] for m in sys.modules if m.split('.')[0] in roots}\n"
        "print('LOADED=' + ','.join(sorted(loaded)), file=sys.stderr)\n"
    )
    # the environment is given in full: a child that only inherits it loses, on Windows, the
    # variables set to nothing that switch the data search off
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ),
    )
    line = next(x for x in out.stderr.splitlines() if x.startswith("LOADED="))
    loaded = set(filter(None, line.removeprefix("LOADED=").split(",")))
    assert loaded <= allowed


def test_build_request_schema_is_exported_with_the_others(tmp_path: Path) -> None:
    """WP-1.11 item 3: ``orss schema export`` writes the material-pack BuildRequest schema as
    ``material_pack_build_request.schema.json`` (the ``$id`` is the same pattern as the spec
    schemas), identical to ``build_request_json_schema()``, with a title on every property and
    ``additionalProperties`` false; the committed file is current."""
    from orss.materials.request import BuildRequest, build_request_json_schema

    name = "material_pack_build_request.schema.json"
    schema = json_schema("material_pack_build_request")
    assert schema == build_request_json_schema()
    assert schema["$schema"] == JSON_SCHEMA_DIALECT
    assert schema["$id"].startswith("https://github.com/null-jones/")
    assert schema["$id"].endswith("/schemas/" + name)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"]["const"] == "1.0.0"
    assert set(schema["properties"]) == set(BuildRequest.model_fields)
    for model in [schema, *schema["$defs"].values()]:
        assert model["additionalProperties"] is False
        for prop_name, prop in model["properties"].items():
            assert prop.get("title"), prop_name
    # Units in the titles come from the same function as the spec schemas.
    ranges = schema["$defs"]["ProcessingRequest"]["properties"]["required_ranges_nm"]
    assert ranges["title"].endswith("(nm)")
    runner = CliRunner()
    out = tmp_path / "s"
    result = runner.invoke(build_app(), ["schema", "export", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert f"wrote {out / name}" in result.output
    assert json.loads((out / name).read_text(encoding="utf-8")) == schema
    assert (COMMITTED / name).read_bytes() == (out / name).read_bytes()
    assert (
        runner.invoke(build_app(), ["schema", "export", "--check", "--out", str(out)]).exit_code
        == 0
    )
    (out / name).write_text("{}\n", encoding="utf-8")
    stale = runner.invoke(build_app(), ["schema", "export", "--check", "--out", str(out)])
    assert stale.exit_code == 1
    assert name in stale.output
