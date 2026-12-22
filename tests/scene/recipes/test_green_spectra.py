"""Hand-drawn spectra of green vegetation look like green vegetation."""

import numpy as np
import pytest

from orss.scene.recipes._common import (
    GREEN_ROLES,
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
