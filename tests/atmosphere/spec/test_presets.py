"""Atmosphere presets (WP-1.2 AC4)."""

from importlib import resources

import pytest

from orss.atmosphere.spec import AtmosphereSpec, NoAtmosphere, StandardProfileAtmosphere
from orss.services.specs.presets import list_presets, load_preset

EXPECTED = {
    "midlatitude_summer_clear": ("midlatitude_summer", "continental", 0.1),
    "midlatitude_summer_hazy": ("midlatitude_summer", "urban", 0.5),
    "midlatitude_winter_clear": ("midlatitude_winter", "continental", 0.05),
    "tropical_maritime": ("tropical", "maritime", 0.15),
    "us_standard_clear": ("us_standard_1976", "continental", 0.1),
}


def test_presets_exist() -> None:
    """WP-1.2 AC4: named atmosphere presets, including a clear and a hazy case."""
    assert set(list_presets("atmosphere")) == {*EXPECTED, "none"}


@pytest.mark.parametrize("preset_id", sorted(EXPECTED))
def test_standard_profile_presets(preset_id: str) -> None:
    """WP-1.2 AC4: each preset is valid, states its profile and AOD, and cites the profiles."""
    spec = load_preset("atmosphere", preset_id)
    assert isinstance(spec, AtmosphereSpec)
    assert isinstance(spec.model, StandardProfileAtmosphere)
    assert (spec.model.profile, spec.model.aerosol_type, spec.model.aod_550nm) == EXPECTED[
        preset_id
    ]
    assert any("AFGL-TR-86-0110" in ref for ref in spec.metadata.references)
    assert any("6S User Guide" in ref for ref in spec.metadata.references)
    text = (
        resources.files("orss.atmosphere.spec")
        .joinpath("presets", f"{preset_id}.yaml")
        .read_text("utf-8")
    )
    assert "not measurements" in text


def test_no_atmosphere_preset() -> None:
    """WP-1.2 AC4: the vacuum preset for analytic validation."""
    spec = load_preset("atmosphere", "none")
    assert isinstance(spec, AtmosphereSpec)
    assert isinstance(spec.model, NoAtmosphere)
