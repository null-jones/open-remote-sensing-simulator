"""WP-2.10q: which surface each road and area of a map scene is drawn with."""

import json
from collections import Counter

import pytest
from pydantic import ValidationError

from orss.render.water_constituents import Constituents, constituent_optics
from orss.scene.spec.water import PRESET_CONTENT
from orss.scene import paving
from orss.services.osm_scene import BuilderOptions
from orss.services.osm_scene.materials import DRAWN

from .test_rules import Map, built, layers

LAKES = (  # 5th and 95th percentile at 450, 550, 650, 850, 1650 and 2200 nm
    (0.0182, 0.029), (0.0381, 0.0497), (0.0218, 0.0261), (0.0118, 0.0187), (0.0071, 0.0103),
    (0.004, 0.0065),
)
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


def test_water_is_within_the_5th_to_95th_percentile_of_measured_lake_pixels() -> None:
    """The 183 ``Lake/pond`` pixels of the DLR German urban library; the figures are written
    here because CI has no release (test_paving_external recomputes them)."""
    for value, (low, high) in zip(DRAWN["water"][1:7], LAKES, strict=True):
        assert low < value < high


def test_the_wear_does_not_change_what_unmapped_ground_counts_as_paved() -> None:
    made = _streets(4)
    made.box(-60, -20, 60, 20, building="house")

    def gaps(wear: float) -> list[object]:
        scene = built(made, BuilderOptions(wear=wear))
        return [x["masks"] for x in layers(scene) if x["name"].startswith(("gap_", "garden"))]

    assert gaps(0) == gaps(0.5)
