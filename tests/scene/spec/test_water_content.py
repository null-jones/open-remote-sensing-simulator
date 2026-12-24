"""WP-8.5a: ``water.content``, ``salinity`` and the presets of a scene document."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
import yaml

from orss.render.water_column import pure_water
from orss.render.water_document import constituents, document_optics, optics_note
from orss.scene.recipes.pool import pool
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.water import PRESET_CONTENT, WATER_PRESETS, WaterBody
from orss.services.recipes import recipe_document
from orss.services.specs.documents import check_text
from orss.specs.codes import IssueCode
from orss.specs.hashing import INPUT_HASH, LAYER_IDENTITY, hashed_form

#: the hash of the pool recipe's scene before this package (commit 0c465965)
OLD_POOL = "13cc5fb55414498d5a6639e5d83c5f3d5c267cb9abfa087edc147f21be3bef40"


def water(**fields: Any) -> WaterBody:
    return WaterBody.model_validate({"bottom": {"depth": 2}, **fields})


def issues(fields: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "m"},
        "materials": {"m": {"reflectance": 0.3}},
        "water": {"bottom": {"depth": 2}, **fields},
    }
    found = check_text(yaml.safe_dump(document), kind="scene").issues
    return [(i.severity.value, i.code.value, i.path, i.message) for i in found]


@pytest.mark.parametrize("form", [INPUT_HASH, LAYER_IDENTITY])
def test_old_documents_keep_their_hashes(form: int) -> None:
    scene = SceneSpec.model_validate(pool())
    text = json.dumps(hashed_form(scene, form), sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == OLD_POOL


def test_pure_water_of_a_document_is_the_renderers_own() -> None:
    assert document_optics(water()) is pure_water()
    assert document_optics(water(salinity="sea")) is pure_water("sea")
    assert document_optics(water(content={"minerals_mg_l": 0})) is pure_water()
    assert "no turbidity" in optics_note(water())


@pytest.mark.parametrize("preset", WATER_PRESETS)
def test_a_preset_fills_what_is_left_out(preset: str) -> None:
    made = water(preset=preset)
    stands_for = PRESET_CONTENT[preset]
    assert made.salinity == stands_for.get("salinity", "fresh")
    written = None if made.content is None else made.content.model_dump(exclude_defaults=True)
    assert written == stands_for.get("content")
    # written out in full and read again, it is the same water
    assert WaterBody.model_validate(made.model_dump(mode="json")) == made


def test_a_preset_never_overrides_a_stated_value() -> None:
    made = water(
        preset="cyanobacteria_bloom",
        salinity="sea",
        content={"minerals_mg_l": 0, "cyanobacteria": {"phycocyanin_mg_m3": 40}},
    )
    found = constituents(made)
    assert made.salinity == "sea"
    assert found.minerals_mg_l == 0
    assert found.phycocyanin_mg_m3 == 40
    # and what was not stated is the preset's
    assert found.cyanobacteria_chlorophyll_mg_m3 == 100
    assert found.dissolved_440_per_m == 1


@pytest.mark.parametrize(
    ("fields", "path", "says"),
    [
        ({"content": {"minerals_mg_l": -1}}, "/water/content/minerals_mg_l", "0"),
        ({"content": {"minerals_mg_l": 2000}}, "/water/content/minerals_mg_l", "1000"),
        ({"content": {"chlorophyll_mg_m3": 1e4}}, "/water/content/chlorophyll_mg_m3", "1000"),
        (
            {"content": {"cyanobacteria": {"phycocyanin_mg_m3": -1}}},
            "/water/content/cyanobacteria/phycocyanin_mg_m3",
            "0",
        ),
        ({"content": {"minerals_g_m3": 1}}, "/water/content/minerals_g_m3", "minerals_mg_l"),
        ({"preset": "bloom_lake"}, "/water/preset", "cyanobacteria_bloom"),
        ({"minerals_mg_l": 3}, "/water/minerals_mg_l", "water.content"),
        ({"salinity": "brackish"}, "/water/salinity", "sea"),
    ],
)
def test_errors_name_the_field_and_what_is_valid(
    fields: dict[str, Any], path: str, says: str
) -> None:
    found = [(p, m) for severity, _, p, m in issues(fields) if severity == "error"]
    assert [p for p, _ in found] == [path], found
    assert says in found[0][1], found[0][1]


@pytest.mark.parametrize(
    ("content", "path"),
    [
        ({"chlorophyll_mg_m3": 60}, "/water/content/chlorophyll_mg_m3"),
        ({"minerals_mg_l": 300}, "/water/content/minerals_mg_l"),
        (
            {"cyanobacteria": {"chlorophyll_mg_m3": 900}},
            "/water/content/cyanobacteria/chlorophyll_mg_m3",
        ),
        ({"dissolved_440_per_m": 30}, "/water/content/dissolved_440_per_m"),
    ],
)
def test_beyond_the_fits_is_warned_of(content: dict[str, Any], path: str) -> None:
    found = issues({"content": content})
    assert [(s, c, p) for s, c, p, _ in found] == [("warning", IssueCode.APPROXIMATED.value, path)]


def test_within_the_fits_is_not_warned_of() -> None:
    assert issues({"preset": "green_lake"}) == []


def test_the_pool_takes_every_preset_and_is_pure_by_default() -> None:
    assert pool() == pool(water="pure_water")
    for preset in WATER_PRESETS:
        scene = SceneSpec.model_validate(recipe_document("pool", {"water": preset}).document)
        assert scene.water is not None
        assert scene.water.preset == preset
