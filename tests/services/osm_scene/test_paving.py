"""WP-2.10q: which surface each road and area of a map scene is drawn with."""

import json
from collections import Counter

import numpy as np
import pytest
from pydantic import ValidationError

from orss.render.water_constituents import Constituents, constituent_optics
from orss.scene.spec.water import PRESET_CONTENT
from orss.services.osm_scene import BuilderOptions, paving
from orss.services.osm_scene.materials import DRAWN, WAVELENGTHS_NM

from .test_rules import Map, built, layers

SHIPPED_PALE = ("slum:G001_sw", "slum:G005_sw")
"""White and red new granite: the pale stones of the pack's granite class."""


def _materials(scene: object) -> dict[str, dict[str, object]]:
    return scene.document["materials"]  # type: ignore[attr-defined,no-any-return]


def _streets(n: int, **tags: str) -> Map:
    made = Map()
    for i in range(n):
        y = -90 + i * 180 / n
        made.way([(-90, y), (90, y)], highway="residential", **tags)
    return made


@pytest.mark.parametrize("family", sorted(paving.FAMILIES))
def test_shares_of_a_family_sum_to_one(family: str) -> None:
    assert sum(v.share for v in paving.FAMILIES[family].values()) == pytest.approx(1, abs=1e-9)


def test_no_pale_stone_is_among_the_defaults() -> None:
    assert not set(paving.SPECTRA.values()) & set(SHIPPED_PALE)
    scene = built(_streets(12, surface="sett"))
    used = {i for m in _materials(scene).values() for i in _ids(m)}
    assert not used & set(SHIPPED_PALE)


def _ids(material: dict[str, object]) -> list[str]:
    return list(material.get("reflectance", {}).get("spectrum_ids", []))  # type: ignore[union-attr]


def test_each_road_draws_its_own_surface_and_in_the_stated_shares() -> None:
    drawn = Counter(paving.draw(5, "asphalt", f"way/{i}") for i in range(20000))
    for name, variant in paving.FAMILIES["asphalt"].items():
        share = drawn[name] / 20000
        error = (variant.share * (1 - variant.share) / 20000) ** 0.5
        assert abs(share - variant.share) < 5 * error, name
    scene = built(_streets(20))
    found = {n for n in _materials(scene) if n in paving.FAMILIES["asphalt"]}
    assert len(found) > 2


def test_the_same_seed_gives_the_same_scene_and_a_street_keeps_its_surface() -> None:
    first, again = built(_streets(8)), built(_streets(8))
    assert json.dumps(first.document) == json.dumps(again.document)
    named = Map()
    named.way([(-90, 0), (0, 0)], highway="residential", name="Lange Straat")
    named.way([(0, 0), (90, 0)], highway="residential", name="Lange Straat")
    roads = [x for x in layers(built(named)) if x["name"].startswith("road_asphalt")]
    assert len(roads) == 1


def test_the_report_states_that_the_surfaces_were_drawn() -> None:
    assert any("drawn from measured spectra by age" in line for line in built(_streets(3)).report)


def test_a_person_can_name_a_surface() -> None:
    options = BuilderOptions(wear=0, materials={"asphalt": "slum:A002_sw"})
    scene = built(_streets(8), options)
    assert _ids(_materials(scene)["asphalt"]) == ["slum:A002_sw"]
    assert not set(_materials(scene)) & set(paving.FAMILIES["asphalt"])
    by_class = built(_streets(2), BuilderOptions(materials={"asphalt": "pavement.concrete"}))
    assert _materials(by_class)["asphalt"]["reflectance"] == {
        "type": "class", "class": "pavement.concrete", "draw": "per_scene",
    }  # fmt: skip


def test_an_unknown_surface_name_is_refused_with_the_valid_ones() -> None:
    with pytest.raises(ValidationError, match="asphalt, concrete"):
        BuilderOptions(materials={"tarmac": "slum:A002_sw"})


def test_setts_have_dirt_in_their_joints() -> None:
    scene = built(_streets(4, surface="sett"))
    roads = [x for x in layers(scene) if x["name"].startswith("road_cobble")]
    assert roads
    for layer in roads:
        assert [p["material"] for p in layer["blend"]][1] == "illustrative_grime"


def test_wear_lies_once_over_all_the_asphalt_of_a_level() -> None:
    names = [x["name"] for x in layers(built(_streets(20)))]
    assert sum(n.startswith("cracks") for n in names) <= 1
    assert sum(n.startswith("patches") for n in names) <= 1


def test_water_is_what_the_water_model_gives_for_a_turbid_lake_under_a_mirrored_sky() -> None:
    """The painted spectrum (no water block: see the report) against the model it came from."""
    content = PRESET_CONTENT["green_lake"]["content"]
    wavelength = np.array(WAVELENGTHS_NM)
    optics = constituent_optics(Constituents(**content), "fresh")
    absorption, _, _ = optics.evaluate(wavelength)
    back = sum(
        getattr(s.phase, "backscatter_fraction", lambda: 0.5)() * b
        for s, b in zip(optics.scatterers, optics.scattering(wavelength), strict=True)
    )
    u = back / (absorption + back)
    below = 0.089 * u + 0.125 * u * u  # Lee et al. 2002, Applied Optics 41, 5755
    body = np.pi * 0.52 * below / (1 - 1.7 * below)
    sky = np.array([0.4, 0.3, 0.2, 0.15, 0.08, 0.03, 0.02, 0.02])
    # the values are written to two or three figures
    assert DRAWN["water"] == pytest.approx(body + 0.0204 * sky, abs=6e-4)


def test_the_wear_does_not_change_what_unmapped_ground_counts_as_paved() -> None:
    made = _streets(4)
    made.box(-60, -20, 60, 20, building="house")

    def gaps(wear: float) -> list[object]:
        scene = built(made, BuilderOptions(wear=wear))
        return [x["masks"] for x in layers(scene) if x["name"].startswith(("gap_", "garden"))]

    assert gaps(0) == gaps(0.5)
