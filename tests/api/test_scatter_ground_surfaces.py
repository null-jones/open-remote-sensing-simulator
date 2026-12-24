"""WP-2.11c criteria 5 (the same problems everywhere, and the example) and 4 (hashes)."""

import json
import re
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
import yaml
from typer.testing import CliRunner

from mcp import Client
from orss.cli.main import app as cli
from orss.mcp import content
from orss.mcp.server import build_server
from orss.scene.scatter import expand_scatter
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace
from orss.services.specs.documents import check_text
from orss.specs.hashing import INPUT_HASH, hashed_form

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "specs.md"


def park() -> str:
    """The example of the guide."""
    text = GUIDE.read_text("utf-8")
    return text.split("<!-- file: park.yaml -->\n```yaml\n", 1)[1].split("```", 1)[0]


BROKEN = {
    "unknown layer": ("on: [lawn]", "on: [meadow]"),
    "faint layer": (
        "masks: [{type: inside_areas, lines:",
        "coverage: 0.4\n        masks: [{type: inside_areas, lines:",
    ),
    "too full": ("density_per_ha: 150", "count: 9000"),
}
Found = list[tuple[str, str, str]]
RUN = """\
kind: run
schema_version: 0
scene: {path: park.yaml}
sensor: {preset: sentinel2a_msi}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
"""


def plain_on(text: str) -> str:
    """The text with ``on`` keys quoted: YAML 1.1, which PyYAML reads, takes them for true."""
    return re.sub(r"(?<![a-z_])on:", "'on':", text)


def over_http(client: httpx.Client, project: str, text: str) -> Found:
    response = client.put(
        f"/projects/{project}/documents/scene/park", json={"content": text, "base_revision": None}
    )
    assert response.status_code == 422, response.text
    return [(i["path"], i["code"], i["message"]) for i in response.json()["issues"]]


def over_mcp(tmp_path: Path, text: str) -> Found:
    workspace = Workspace(tmp_path / "mcp", create=True)
    server = build_server(
        workspace, JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())
    )

    async def go() -> dict[str, Any]:
        async with Client(server) as client:
            await client.call_tool("create_project", {"project": "demo", "name": "Demo"})
            reply = await client.call_tool(
                "write_document",
                {"project": "demo", "kind": "scene", "name": "park", "content": text},
            )
            block = next(b for b in reply.content if b.type == "text")
            return json.loads(block.text)  # type: ignore[no-any-return]

    data = anyio.run(go)
    assert not data["saved"]
    return [(i["path"], i["code"], i["message"]) for i in data["issues"]]


@pytest.mark.parametrize("case", BROKEN)
def test_wp_2_11c_5_check_http_and_mcp_report_the_same_problems(
    case: str, client: httpx.Client, project: str, tmp_path: Path
) -> None:
    old, new = BROKEN[case]
    assert park().count(old) == 1
    text = park().replace(old, new)
    (tmp_path / "park.yaml").write_text(text, "utf-8")
    (tmp_path / "run.yaml").write_text(RUN, "utf-8")

    result = CliRunner().invoke(cli, ["check", str(tmp_path / "run.yaml")])
    assert result.exit_code == 1, result.output
    printed = re.findall(r"- scene:(\S+) \(line \d+\): error: (.*) \[(\w+)\]", result.output)
    checked = [(path, code, message) for path, message, code in printed]
    assert checked, result.output
    assert checked[0][0].startswith("/scatter/trees")
    assert over_http(client, project, text) == checked
    assert over_mcp(tmp_path, text) == checked


def test_wp_2_11c_5_the_guide_and_the_mcp_text_show_the_same_example() -> None:
    """The guide's example itself runs in tests/test_guides.py."""
    note = content.EXAMPLE_NOTES["scene"]
    shown = note.split("anyway): ", 1)[1]
    shown = shown[: re.search(r"\}\}\.", shown).end() - 1]  # type: ignore[union-attr]
    entry = yaml.safe_load(plain_on(shown))["scatter"]["trees"]
    assert entry == yaml.safe_load(plain_on(park()))["scatter"]["trees"]
    result = check_text(park())
    assert result.ok
    assert result.issues == ()


def test_wp_2_11c_4_the_new_fields_are_left_out_of_hashes_when_unset() -> None:
    with_them = check_text(park()).spec
    without = check_text(park().replace("    on: [lawn]\n    not_on: [paths]\n", "")).spec
    assert with_them is not None
    assert without is not None
    old = hashed_form(without, INPUT_HASH)["scatter"]["trees"]
    assert not {"on", "not_on"} & set(old)
    new = hashed_form(with_them, INPUT_HASH)["scatter"]["trees"]
    assert {k: new[k] for k in ("on", "not_on")} == {"on": ["lawn"], "not_on": ["paths"]}
    assert expand_scatter(without).objects != expand_scatter(with_them).objects
