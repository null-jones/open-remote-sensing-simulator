"""The choice of what is in the water (WP-8.5b): kinds, colours, the line and the amounts."""

import re

import numpy as np
import pytest

from orss.render.water_document import document_optics
from orss.scene.spec.water import WATER_PRESETS, WaterBody, WaterContent
from orss.services.run.water import clarity_sentence
from orss.services.water import describe_water, water_kinds, water_reflectance


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _reflectance(preset: str, *wavelength_nm: float) -> np.ndarray:
    water = WaterBody.model_validate({"preset": preset, "bottom": {"depth": 1}})
    return water_reflectance(document_optics(water), np.array(wavelength_nm))


def test_wp85b_every_preset_has_a_name_and_a_colour() -> None:
    kinds = water_kinds().kinds
    assert tuple(k.preset for k in kinds) == WATER_PRESETS
    assert all(k.name and re.fullmatch("#[0-9a-f]{6}", k.colour) for k in kinds)
    assert len({k.colour for k in kinds}) == len({k.name for k in kinds}) == len(kinds)


def test_wp85b_a_river_mouth_is_redder_than_a_coast_and_a_bloom_greener_than_the_sea() -> None:
    """Expected from the waters themselves, not from the code: sediment raises the red (water
    with 50 mg/L of it is brown), a bloom is green where the clear sea is blue."""
    river, coast = _reflectance("river_mouth", 650, 450), _reflectance("coastal", 650, 450)
    assert river[0] / river[1] > 2 * coast[0] / coast[1]
    bloom, sea = _reflectance("cyanobacteria_bloom", 550, 450), _reflectance("clear_sea", 550, 450)
    assert bloom[0] / bloom[1] > 2 * sea[0] / sea[1]
    assert sea[1] > 3 * sea[0]  # the clear sea is blue
    colour = {k.preset: _rgb(k.colour) for k in water_kinds().kinds}
    assert colour["river_mouth"][0] > colour["river_mouth"][2] + 40
    assert colour["river_mouth"][0] > colour["coastal"][0] + 40
    assert colour["cyanobacteria_bloom"][1] > colour["cyanobacteria_bloom"][2] + 40
    assert colour["clear_sea"][2] > colour["clear_sea"][1] + 30


@pytest.mark.parametrize(
    ("preset", "said"),
    # the Secchi depths of the table in docs/guides/water.md
    [("pure_water", "50+"), ("coastal", "6.9"), ("river_mouth", "0.53"), ("green_lake", "1.5")],
)
def test_wp85b_the_line_says_the_seeing_depth_of_the_run(preset: str, said: str) -> None:
    found = describe_water(preset)
    assert found.seeing == f"Visibility {said} m"
    water = WaterBody.model_validate({"preset": preset, "bottom": {"depth": 1}})
    in_a_run = clarity_sentence(water, None)
    assert f"Secchi depth {said.replace('50+', 'over 50')} m" in in_a_run


def test_wp85b_more_sediment_less_is_seen_and_the_sun_counts() -> None:
    before = describe_water("coastal")
    after = describe_water("coastal", content={"minerals_mg_l": 20})
    assert after.secchi_m < 0.5 * before.secchi_m
    assert describe_water("coastal", sun_zenith_deg=70).secchi_m != pytest.approx(
        before.secchi_m, rel=1e-3, abs=0
    )


def test_wp85b_an_adjusted_preset_says_so_and_its_own_values_do_not() -> None:
    plain = describe_water("coastal")
    assert (plain.title, plain.adjusted) == ("Coastal", False)
    same = describe_water("coastal", "sea", {"minerals_mg_l": 1.0})
    assert not same.adjusted
    for change in ({"content": {"minerals_mg_l": 2.0}}, {"salinity": "fresh"}):
        found = describe_water("coastal", **change)  # type: ignore[arg-type]
        assert (found.title, found.adjusted) == ("Coastal, adjusted", True)
    values = {a.key: (a.value, a.preset_value) for a in describe_water("coastal", "sea").amounts}
    assert values["minerals_mg_l"] == (1.0, 1.0)
    assert values["cyanobacteria.chlorophyll_mg_m3"] == (0.0, 0.0)


def test_wp85b_the_ranges_are_the_documents_and_a_value_outside_gets_its_message() -> None:
    limits = {a.key: (a.minimum, a.maximum) for a in describe_water().amounts}
    assert limits["minerals_mg_l"] == (0, 1000)
    assert limits["cyanobacteria.chlorophyll_mg_m3"] == (0, 2000)
    for key, (_, high) in limits.items():
        *outer, name = key.split(".")
        for value, fine in ((high, True), (high * 1.001, False), (-1.0, False)):
            content = {outer[0]: {name: value}} if outer else {name: value}
            found = describe_water("coastal", content=content)
            assert [p.key for p in found.problems] == ([] if fine else [key])
            if not fine:
                assert f"between 0 and {high:g}" in found.problems[0].message
                assert not found.adjusted
    assert set(WaterContent.model_fields) >= {k.split(".")[0] for k in limits}
