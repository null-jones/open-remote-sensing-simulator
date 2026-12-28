"""WP-2.10o: mapped grass, each area its own sward for the season and place."""

from typing import Any

import numpy as np
import pytest
from tests.services.osm_scene.test_builder import Map, valid

from orss.osm.features import Source
from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.surface.ramp import ramp_mean_weights
from orss.services.osm_scene import BuilderOptions, BuiltScene
from orss.services.osm_scene.grass import MIX, PARTS, STOPS, Swards, care_of, month_of

# (green B03, red B04, NIR B08) of the stops' spectra through the Sentinel-2A bands of the
# preset, gaps of the spectra bridged by a straight line (checked against the pack below)
BANDS: dict[str, tuple[float, float, float]] = {
    "ecosis:5b9931c0a78fc802388fd41a": (0.078, 0.036, 0.447),
    "ecosis:5b9931c0a78fc802388fd418": (0.069, 0.032, 0.391),
    "ecosis:5b9931c0a78fc802388fd41b": (0.082, 0.042, 0.406),
    "ecosis:5b9931dba78fc802388fd69d": (0.089, 0.055, 0.439),
    "ecosis:5b9931c9a78fc802388fd4f3": (0.103, 0.074, 0.463),
    "ecosis:5b9931dba78fc802388fd699": (0.085, 0.055, 0.370),
    "ecosis:5b9931c9a78fc802388fd4f2": (0.093, 0.096, 0.346),
    "ecosis:5b9931cda78fc802388fd556": (0.076, 0.090, 0.291),
    "usgs_splib07:splib07a_Grass_Golden_Dry_GDS480_ASDFRa_AREF": (0.169, 0.233, 0.307),
    "usgs_splib07:splib07a_Grass_CA01-TACA-1_meadow_NPV_ASDFRa_AREF": (0.166, 0.264, 0.368),
    "usgs_splib07:splib07a_Grass_AETR70_CA01-AETR-2_NPV_ASDFRa_AREF": (0.124, 0.163, 0.209),
    "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic": (0.169, 0.227, 0.319),
}
SHARES = [share for _, share, _ in STOPS]
FIELDS = 3000


def fields() -> Map:
    """Six lawns, a meadow and a pitch."""
    made = Map()
    for i in range(6):
        made.box(-90 + 30 * i, -40, -65 + 30 * i, -10, landuse="grass")
    made.box(-60, 10, -10, 60, landuse="meadow")
    made.box(10, 10, 60, 60, leisure="pitch", surface="grass")
    return made


def ramps(built: BuiltScene) -> list[dict[str, Any]]:
    ground = built.document["materials"]["ground_surface"]
    return [x for x in ground["layers"] if x["type"] == "ramp"]


def parts(built: BuiltScene) -> list[tuple[float, float]]:
    return [(a["from"], a["to"]) for ramp in ramps(built) for a in ramp["areas"]]


def test_wp210o_c3_each_area_draws_its_own_part_and_the_seed_repeats_it() -> None:
    built = fields().build(seed=4)
    valid(built)
    assert built.document == fields().build(seed=4).document
    found = parts(built)
    assert len(found) == 8
    assert len(set(found)) == 8  # every field its own
    assert parts(fields().build(seed=5)) != found


def test_wp210o_c5_the_grass_areas_take_no_more_layers_than_the_areas_of_one_mix() -> None:
    built = fields().build()
    assert [x["name"] for x in ramps(built)] == ["grass", "leisure"]


def test_wp210o_c3_labels_stay_and_the_weights_are_fractions() -> None:
    built = fields().build(seed=2, options=BuilderOptions(grass="dry"))
    surface = compile_scene(SceneSpec.model_validate(built.document)).surface(0)
    # inside the first lawn
    points = np.random.default_rng(7).uniform((-85, -35), (-70, -15), (4000, 2))
    weights = surface.weights(points).T
    assert weights.min() >= 0
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    classes = {name for name, w in zip(surface.row_classes, weights.T, strict=True) if w.any()}
    assert classes == {"grass", "soil"}
    # within one field the materials still vary from place to place
    top = np.argmax(weights, axis=1)
    assert len(np.unique(top)) >= 3


def test_wp210o_c2_the_scene_says_what_it_assumed() -> None:
    built = fields().build()
    text = built.document["metadata"]["description"]
    assert "Grass is assumed as in June at 52 degrees north" in text
    assert "8 mapped areas" in text
    assert any(line.startswith("grass is assumed") for line in built.report)
    assumed = built.document["provenance"]["layers"]
    assert "grass state" in assumed["grass"]["assumed"]


@pytest.mark.parametrize("state", ["green", "mixed", "dry"])
def test_wp210o_c2_the_user_can_say_the_state(state: str) -> None:
    built = fields().build(options=BuilderOptions(grass=state))
    start, stop = PARTS[state]  # type: ignore[index]
    for low, high in parts(built):
        assert abs(low - start) <= 0.17
        assert high - low == pytest.approx(stop - start, abs=2e-4)
    assert f"all grass is assumed {state}" in built.document["metadata"]["description"].lower()


def test_wp210o_c2_the_user_can_say_the_season() -> None:
    built = fields().build(options=BuilderOptions(season="winter"))
    assert "as in January" in built.document["metadata"]["description"]


def test_wp210o_c2_the_season_is_turned_south_of_the_equator() -> None:
    assert month_of("auto", 52) == 6
    assert month_of("auto", -52) == 12
    assert month_of("late_summer", -34) == 2
    assert month_of("winter", -34) == 7


@pytest.mark.parametrize(
    ("tags", "care"),
    [
        ({"landuse": "grass"}, "lawn"),
        ({"landuse": "meadow"}, "meadow"),
        ({"landuse": "meadow", "meadow": "pasture"}, "pasture"),
        ({"natural": "grassland"}, "meadow"),
        ({"leisure": "pitch"}, "sports"),
        ({"leisure": "park"}, "lawn"),
    ],
)
def test_wp210o_c2_care_follows_the_tags(tags: dict[str, str], care: str) -> None:
    assert care_of(Source("way", 1, tags)) == care


def scene_mean(
    latitude_deg: float, season: str = "auto", grass: str = "auto"
) -> tuple[float, float, float]:
    """``(red, NIR, NDVI)`` of the mean reflectance over many mown lawns, in closed form."""
    swards = Swards(11, latitude_deg, season, grass)  # type: ignore[arg-type]
    spectra = swards.spectra()
    values = np.array([BANDS[spectra[role]] for role, _, _ in STOPS])
    total = np.zeros(3)
    for i in range(FIELDS):
        start, stop = swards.part(Source("way", i, {"landuse": "grass"}), 0)
        total += ramp_mean_weights(SHARES, MIX, start, stop) @ values
    _, red, nir = total / FIELDS
    return float(red), float(nir), float((nir - red) / (nir + red))


# Ranges from published measurements (docs/science/physics/grass-by-season.md): watered turf has
# NDVI up to 0.88 and NIR 0.38 when a quarter short of water, tall fescue short of water 0.51 to
# 0.65 as a mean; short of 62 % of its water, NIR 0.28 and visible reflectance doubled; its NDVI
# falls to 0.23. A dormant or cured sward is low in NDVI and high in red.
def test_wp210o_c4_a_temperate_lawn_in_june() -> None:
    red, nir, ndvi = scene_mean(52)
    assert 0.60 < ndvi < 0.88
    assert 0.33 < nir < 0.50
    assert 0.02 < red < 0.10


def test_wp210o_c4_the_same_lawn_in_a_late_summer_drought() -> None:
    june = scene_mean(52)
    drought = scene_mean(52, "late_summer", "dry")
    assert 0.15 < drought[2] < 0.35
    assert 0.25 < drought[1] < 0.40
    assert drought[0] > 2 * june[0]


def test_wp210o_c4_winter_dormancy_of_a_warm_season_lawn() -> None:
    red, nir, ndvi = scene_mean(30, "winter")
    assert 0.25 < ndvi < 0.55
    assert 0.25 < nir < 0.40
    assert red > 1.5 * scene_mean(52)[0]  # more dead matter shows: red rises


@pytest.mark.external
def test_wp210o_c4_the_bands_of_this_file_are_those_of_the_pack() -> None:
    from orss.instrument.params import band_set_from_spec
    from orss.services.pack_cache import cached_starter_pack
    from orss.services.specs.presets import load_preset

    pack = cached_starter_pack()
    sensor = load_preset("sensor", "sentinel2a_msi")
    names = [band.id for band in sensor.band_table()]
    bands = band_set_from_spec(sensor, pack.grid, min_coverage=0.0, quadrature="projected")
    ids = [r.spectrum_id for r in pack.records]
    wavelength = pack.grid.wavelength_nm
    assert set(BANDS) == {i for _, _, spectra in STOPS for i in spectra}
    for spectrum_id, wanted in BANDS.items():
        values = pack.values[ids.index(spectrum_id)].copy()
        gap = ~np.isfinite(values)
        values[gap] = np.interp(wavelength[gap], wavelength[~gap], values[~gap])
        found = bands.apply(values)
        got = [found[names.index(b)] for b in ("b03", "b04", "b08")]
        assert got == pytest.approx(wanted, abs=0.001), spectrum_id


def test_wp210o_c2_gardens_take_the_likeliest_state_whatever_the_seed() -> None:
    def lawn(seed: int, season: str, latitude_deg: float) -> str:
        return Swards(seed, latitude_deg, season, "auto").likeliest("lawn")  # type: ignore[arg-type]

    assert {lawn(seed, "summer", 52.0) for seed in range(20)} == {"green"}
    assert lawn(0, "winter", 30.0) == "dry"


def test_wp210o_c5_a_dense_town_of_lawns_adds_no_layer() -> None:
    town = Map()
    for i in range(12):
        for j in range(12):
            town.box(-90 + 15 * i, -90 + 15 * j, -80 + 15 * i, -80 + 15 * j, landuse="grass")
    built = town.build(seed=1)
    valid(built)
    ground = built.document["materials"]["ground_surface"]
    assert [(x["name"], len(x["areas"])) for x in ramps(built)] == [("grass", 144)]
    assert len(ground["layers"]) == 1  # however many areas and states
