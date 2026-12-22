"""Hand-drawn spectra of green vegetation look like green vegetation."""

import numpy as np
import pytest

from orss.materials.starter import load_starter_definition
from orss.scene.recipes import CarParkParams
from orss.scene.recipes._common import (
    FOLIAGE,
    GREEN_ROLES,
    HOME_PAINTS,
    WAVELENGTHS_NM,
    Materials,
    RecipeParams,
    illustrative_colour,
)

BLUE, GREEN, RED, NIR = 475.0, 560.0, 670.0, 840.0


def _spectrum(role: str) -> tuple[list[float], list[float]]:
    materials = Materials(RecipeParams(seed=0, spectra="illustrative"))
    found = materials.table[materials(role)]["reflectance"]
    return found["wavelength_nm"], found["values"]


def test_the_green_roles_are_the_living_plants() -> None:
    assert sorted(GREEN_ROLES) == ["grass_lush", "grass_thin", "leaves", "needles", "weeds"]


@pytest.mark.parametrize("role", GREEN_ROLES)
def test_green_vegetation_absorbs_blue_and_red_and_reflects_near_infrared(role: str) -> None:
    wavelengths, values = _spectrum(role)
    assert wavelengths == sorted(wavelengths)
    blue, green, red, nir = np.interp((BLUE, GREEN, RED, NIR), wavelengths, values)
    # margins: a tenth of the green value separates red and blue from it
    assert red < 0.9 * green
    assert blue < 0.9 * green
    assert nir >= 5.0 * red
    shown_red, shown_green, shown_blue = illustrative_colour(role)
    assert shown_green > max(shown_red, shown_blue)


@pytest.mark.parametrize("role", ["grass_dry", "thatch", "soil", "bark"])
def test_dry_and_mineral_spectra_have_no_red_absorption(role: str) -> None:
    wavelengths, values = _spectrum(role)
    assert wavelengths == list(WAVELENGTHS_NM)
    green, red = np.interp((GREEN, RED), wavelengths, values)
    assert red > green


def test_a_mix_with_a_green_spectrum_keeps_the_points_of_both() -> None:
    materials = Materials(RecipeParams(seed=0, spectra="illustrative"))
    found = materials.table[materials.tone("mix", "grass_lush", "soil", 0.5)]["reflectance"]
    lush, soil = _spectrum("grass_lush"), _spectrum("soil")
    assert found["wavelength_nm"] == lush[0]
    expected = (np.asarray(lush[1]) + np.interp(lush[0], *soil)) / 2
    assert found["values"] == pytest.approx(expected, abs=1e-4)


def test_wp113m_every_plant_spectrum_has_a_leaf_transmittance_in_its_class() -> None:
    definition = load_starter_definition()
    pairs = definition.leaf_pairs()
    for role, class_name in (("needles", "vegetation.leaf_needle"),
                             ("leaves", "vegetation.leaf_broadleaf")):  # fmt: skip
        ids = FOLIAGE[role]
        assert len(ids) == len(set(ids)) >= 4
        assert set(ids) <= set(definition.classes[class_name].ids)
        assert all(i in pairs for i in ids)


def test_wp113m_a_plant_takes_one_of_several_measured_spectra_unless_told_otherwise() -> None:
    use = Materials(CarParkParams())
    name = use.foliage("needles")
    assert use.table[name]["reflectance"]["spectrum_ids"] == list(FOLIAGE["needles"])
    drawn = Materials(CarParkParams(spectra="illustrative"))
    assert drawn.foliage("needles") == "illustrative_needles"
    named = Materials(CarParkParams(classes={"leaves": "vegetation.leaf_grass"}))
    assert named.foliage("leaves") == "leaves"


def test_wp113m_mobile_homes_are_light_or_neutral_and_seldom_green() -> None:
    packed = load_starter_definition().ids()
    for part, paints in HOME_PAINTS.items():
        assert all(spectrum in packed for spectrum, _ in paints), part
        assert sum(share for _, share in paints) == pytest.approx(1.0)
        assert dict(paints)["slum:Z003_sw"] <= 0.05
    use = Materials(CarParkParams())
    assert use.home_paint("roof", 0.0) == "home_roof_0"
    assert use.home_paint("roof", 0.999) == f"home_roof_{len(HOME_PAINTS['roof']) - 1}"
    assert Materials(CarParkParams(spectra="illustrative")).home_paint("wall", 0.5) is None
