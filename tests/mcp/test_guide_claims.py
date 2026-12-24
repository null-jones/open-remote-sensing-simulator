"""WP-2.17e, point 1: what the guide for language models claims is what the code knows.

Each test reads a list from the code and looks for it in the guide, so that a new recipe, tool,
preset or limit cannot be added without the guide saying so.
"""

import re
from typing import get_args

import yaml
from typer.main import get_command

from orss.atmosphere.spec.models import AerosolType, ProfileName
from orss.cli.main import app
from orss.mcp.content import GUIDE
from orss.mcp.tools import MAX_WAIT_S, TOOLS, NewScene
from orss.scene.spec.models import MESH_EXTENSIONS
from orss.scene.spec.surfaces import Layer
from orss.scene.spec.water import WATER_PRESETS, WaterContent
from orss.services.catalog import list_all_presets
from orss.services.dataset_jobs import CONFIRM_ABOVE_S, CONFIRM_DISK_SHARE
from orss.services.recipes import RECIPES
from orss.services.specs.documents import check_data

FLAT = " ".join(GUIDE.split())


def _has(word: str) -> bool:
    return re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", FLAT) is not None


def test_every_recipe_is_named_in_the_workflow() -> None:
    workflow = GUIDE[GUIDE.index("## Workflow") : GUIDE.index("## Presets")]
    assert set(get_args(NewScene.model_fields["recipe"].annotation)) == set(RECIPES)
    assert "new_scene" in workflow
    assert [r for r in RECIPES if r not in workflow] == []


def test_every_tool_is_named_and_no_other() -> None:
    names = {tool.name for tool in TOOLS}
    assert [n for n in sorted(names - {"get_guide"}) if not _has(n)] == []
    looks_like_tool = set(
        re.findall(
            r"\b(?:get|new|list|open|create|write|patch|check|view|estimate|start|watch|cancel|"
            r"fetch|plan|restore|resolve|describe|sun)_[a-z_]+\b",
            FLAT,
        )
    )
    fields = {"get_schema", "plan_dataset", "resolve_file_edit"}
    fields |= {n for n in looks_like_tool if n.endswith("_deg")}  # view_zenith_deg
    assert looks_like_tool - names - fields == set()


def test_every_preset_profile_and_aerosol_is_named() -> None:
    wanted = [p.id for p in list_all_presets()]
    wanted += list(get_args(ProfileName)) + list(get_args(AerosolType))
    assert [w for w in wanted if not _has(w)] == []


def test_layers_mesh_files_and_build_limits_are_the_codes() -> None:
    (union, _) = get_args(Layer)
    for layer in get_args(union):
        (kind,) = get_args(layer.model_fields["type"].annotation)
        assert _has(kind), kind
    assert [e for e in MESH_EXTENSIONS if e not in FLAT] == []
    assert f"{CONFIRM_ABOVE_S // 3600} hours" in FLAT
    assert CONFIRM_DISK_SHARE == 0.5
    assert "half the free disk" in FLAT
    assert f"waits up to {MAX_WAIT_S:.0f} s" in FLAT


def test_water_terrain_maps_and_layered_surfaces_are_described_as_they_are() -> None:
    assert "cannot be rendered" not in FLAT
    assert "type: terrain" in FLAT
    assert "water: preset: cyanobacteria_bloom outline: {areas:" in FLAT
    assert "type: mesh" in FLAT
    osm = get_command(app).commands["scene"].commands["new"].commands["osm"]  # type: ignore[attr-defined]
    for option in ("--bbox", "--out"):
        assert any(option in p.opts for p in osm.params)
        assert option in FLAT
    assert "orss scene new osm" in FLAT


def test_wp217i_every_water_preset_and_content_is_named_and_no_water_is_denied() -> None:
    water = GUIDE[GUIDE.index("## Water") : GUIDE.index("## Terrain")]
    for word in (*WATER_PRESETS, *WaterContent.model_fields):
        if word != "minerals_backscatter_fraction":  # a detail for get_schema
            assert re.search(rf"(?<![a-z0-9_]){word}(?![a-z0-9_])", water), word
    assert "Secchi depth" in water
    assert "no turbidity, algae" not in FLAT


def test_wp217i_there_is_one_way_to_terrain() -> None:
    headings = [line for line in GUIDE.splitlines() if line.startswith("## ")]
    assert [h for h in headings if "errain" in h] == ["## Terrain"]
    assert "SHA-256" not in GUIDE[GUIDE.index("## Terrain") :]


def test_wp217i_every_document_example_of_the_guide_is_valid() -> None:
    examples = re.findall(r"^```yaml\n(.*?)^```$", GUIDE, re.S | re.M)
    assert examples
    for text in examples:
        data = yaml.safe_load(text)
        result = check_data(data, data["kind"])
        assert result.ok, result.issues
