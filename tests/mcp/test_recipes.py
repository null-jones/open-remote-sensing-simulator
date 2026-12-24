"""The new_scene tool."""

from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import make_library

from orss.services.recipes import recipe_document


def test_new_scene_returns_the_document(call: Any) -> None:
    reply = call("new_scene", recipe="car_park", parameters={"bays": 8}, max_chars=1000)
    whole = recipe_document("car_park", {"bays": 8}).text
    assert reply.data["total_chars"] == len(whole)
    assert reply.data["next_offset"] == 1000
    assert whole[:1000] in reply.blocks[0]


def test_new_scene_saves_into_a_project(call: Any) -> None:
    assert call("create_project", project="demo", name="Demo").data["created"]
    tried = call("new_scene", recipe="lawn", project="demo", dry_run=True)
    assert tried.data["valid"]
    assert not tried.data["saved"]
    saved = call("new_scene", recipe="lawn", project="demo")
    assert saved.data["saved"]
    assert saved.data["revision"] == 1
    refused = call("new_scene", recipe="lawn", parameters={"colour": 1})
    assert "colour" in str(refused.data) + str(refused.blocks)


def test_new_scene_uses_the_servers_library_only_to_save(
    call: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = make_library(tmp_path / "lib")
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(library))
    returned = call("new_scene", recipe="car_park", parameters={"bays": 8}, max_chars=100_000)
    text = returned.blocks[0]
    assert "type: mesh" not in text
    assert "No asset library was used" in text
    call("create_project", project="demo", name="Demo")
    assert call("new_scene", recipe="car_park", project="demo").data["saved"]
    project = next(p for p in tmp_path.rglob("assets") if "documents" in p.parts)
    assert list(project.rglob("*.glb"))


def test_a_broken_library_shows_no_path_and_breaks_only_saving(
    call: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(tmp_path / "secret_place" / "lib"))
    assert call("new_scene", recipe="lawn").data["total_chars"] > 0
    call("create_project", project="demo", name="Demo")
    refused = call("new_scene", recipe="lawn", project="demo")
    said = str(refused.data) + str(refused.blocks)
    assert "asset library" in said
    assert "secret_place" not in said


def test_new_scene_writes_a_pool(call: Any) -> None:
    """WP-8.3a: the example of water through MCP, from the shared recipe."""
    reply = call("new_scene", recipe="pool", max_chars=100_000)
    assert recipe_document("pool", {}).text in reply.blocks[0]
    call("create_project", project="demo", name="Demo")
    assert call("new_scene", recipe="pool", project="demo").data["saved"]
