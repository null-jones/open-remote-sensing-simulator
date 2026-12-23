"""WP-2.13i: an unknown material class over MCP, in a saved scene and in a recipe."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"


def test_an_unknown_class_is_refused_with_its_path(
    call: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    assert not call("create_project", project="survey", name="Survey").is_error
    text = (EXAMPLES / "scenes" / "flat_site.yaml").read_text("utf-8")
    text = text.replace("{type: constant, value: 0.05}", "{type: class, class: roof.clay_tiles}")
    reply = call("write_document", project="survey", kind="scene", name="s", content=text)
    found = str(reply.data)
    assert "/materials/grey_05/reflectance/class" in found
    assert "did you mean 'roof.clay_tile'" in found
    assert "taxonomy.yaml" in found


def test_a_recipe_refuses_an_unknown_class_by_parameter(call: Callable[..., Any]) -> None:
    reply = call(
        "new_scene",
        recipe="car_park",
        parameters={"spectra": "measured", "classes": {"concrete": "pavement.concrete_agd"}},
    )
    assert reply.is_error
    assert "classes.concrete" in str(reply.data)
    assert "did you mean 'pavement.concrete_aged'" in str(reply.data)
