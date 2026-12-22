"""The new_scene tool."""

from typing import Any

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
