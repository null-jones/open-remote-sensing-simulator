"""WP-8.5a: ``water.content``, ``salinity`` and the presets of a scene document."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from orss.render.water_clarity import water_clarity
from orss.render.water_column import pure_water
from orss.render.water_document import constituents, document_optics, optics_note
from orss.scene.recipes.pool import pool
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.water import PRESET_CONTENT, WATER_PRESETS, WaterBody
from orss.services.recipes import recipe_document
from orss.services.run.water import clarity_sentence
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
    document = pool()
    # since WP-8.9a the pool has walls, and its recipe's description no longer says it has none
    said = document["metadata"]["description"]
    assert "with no particles or waves." in said
    document["metadata"]["description"] = said.replace(
        "with no particles or waves.", "with no particles, waves or walls."
    )
    scene = SceneSpec.model_validate(document)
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


@pytest.mark.parametrize("fraction", [0.005, 0.03])
def test_the_documents_backscattering_fraction_reaches_the_optics(fraction: float) -> None:
    made = water(content={"minerals_mg_l": 10, "minerals_backscatter_fraction": fraction})
    particles = document_optics(made).scatterers[-1]
    # backward part at 555 nm: the fraction of 0.5 m^2/g times 10 g/m^3
    b = np.interp(555.0, document_optics(made).wavelength_nm, particles.b_per_m)
    bb = particles.phase.backscatter_fraction() * b  # type: ignore[union-attr]
    assert bb == pytest.approx(fraction * 5.0, rel=1e-3, abs=0)


@pytest.mark.parametrize("name", ["content", "salinity"])
def test_null_beside_a_preset_counts_as_left_out(name: str) -> None:
    for preset in ("coastal", "green_lake"):
        assert water(preset=preset, **{name: None}) == water(preset=preset)


def test_null_cyanobacteria_are_none() -> None:
    made = water(preset="cyanobacteria_bloom", content={"cyanobacteria": None})
    assert constituents(made).cyanobacteria_chlorophyll_mg_m3 == 0


@pytest.mark.parametrize(
    ("name", "says"),
    [("turbid_river", "preset: river_mouth"), ("clear_lake", "clear_sea with salinity: fresh")],
)
def test_a_name_of_the_design_says_which_preset_is_nearest(name: str, says: str) -> None:
    ((_, _, path, message),) = [i for i in issues({"preset": name}) if i[0] == "error"]
    assert path == "/water/preset"
    assert says in message


@pytest.mark.parametrize(
    ("cyano", "warned"),
    [
        ({"phycocyanin_mg_m3": 20}, True),
        ({"chlorophyll_mg_m3": 2, "phycocyanin_mg_m3": 20}, True),
        ({"chlorophyll_mg_m3": 10, "phycocyanin_mg_m3": 20}, False),
    ],
)
def test_phycocyanin_without_its_chlorophyll_is_warned_of(
    cyano: dict[str, float], warned: bool
) -> None:
    found = [p for _, _, p, _ in issues({"content": {"cyanobacteria": cyano}})]
    assert found == (["/water/content/cyanobacteria/phycocyanin_mg_m3"] if warned else [])


def test_the_guides_table_of_presets_is_the_programs() -> None:
    guide = Path(__file__).parents[3] / "docs" / "guides" / "water.md"
    rows = {
        cells[1].strip("` "): [c.strip() for c in cells[2:9]]
        for cells in (line.split("|") for line in guide.read_text("utf-8").splitlines())
        if len(cells) > 9 and cells[1].strip().startswith("`")
    }
    for preset in WATER_PRESETS:
        found = constituents(water(preset=preset))
        clarity = water_clarity(document_optics(water(preset=preset)), 30.0)
        salinity, *amounts, secchi, kd = rows[preset]
        assert salinity == water(preset=preset).salinity
        assert [float(a or 0) for a in amounts] == [
            found.minerals_mg_l,
            found.chlorophyll_mg_m3,
            found.cyanobacteria_chlorophyll_mg_m3,
            found.dissolved_440_per_m,
        ], preset
        # to the two figures the guide prints
        if clarity.secchi_m >= 50:
            assert secchi == "over 50"
        else:
            assert float(secchi) == pytest.approx(clarity.secchi_m, rel=0.05, abs=0), preset
        assert float(kd) == pytest.approx(clarity.kd_490_per_m, rel=0.05, abs=0), preset


def test_the_sentence_says_over_50_m_and_depends_on_the_sun() -> None:
    assert "Secchi depth over 50 m" in clarity_sentence(water(), 30.0)
    bog = water(preset="bog_lake")
    assert clarity_sentence(bog, 0.0) != clarity_sentence(bog, 70.0)
