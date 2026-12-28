"""WP-2.10o: mapped grass, each area its own sward for the season and place."""

from typing import Any

import numpy as np
import pytest
from tests.services.osm_scene.test_builder import Map, valid

from orss.osm.features import Source
from orss.scene.layered import compile_scene
from orss.scene.recipes.grass_season import GrassSeason
from orss.scene.spec.models import SceneSpec
from orss.scene.surface.ramp import ramp_mean_weights
from orss.services.osm_scene import BuilderOptions, BuiltScene
from orss.services.osm_scene.grass import (
    CENTRES,
    DRY_WIDER,
    MIX,
    STOPS,
    WIDTHS,
    Swards,
    care_of,
    month_of,
)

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
EDGE_OF_MAIN = 0.025
"""The mean step between neighbouring metres, over the mean, that a field may have. In renders at
1 m main's mapped grass had 0.013 and this rule about 0.010; a render's blur halves what the bare
surface gives, so this is main's figure on the surface."""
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
    low, high = CENTRES[state]  # type: ignore[index]
    widest = max(WIDTHS.values()) * DRY_WIDER
    for start, stop in parts(built):
        assert low - 0.05 <= (start + stop) / 2 <= high + 0.1  # care and the ramp's ends
        assert stop - start <= widest + 2e-4
    assert f"all grass is assumed {state}" in built.document["metadata"]["description"].lower()


def test_wp210o_c2_the_user_can_say_the_month() -> None:
    built = fields().build(options=BuilderOptions(month=1))
    assert "as in January" in built.document["metadata"]["description"]


def test_wp210o_c2_unset_is_early_summer_in_either_hemisphere() -> None:
    assert month_of(None, 52) == 6
    assert month_of(None, -52) == 12
    assert month_of(2, -34) == 2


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
    latitude_deg: float, month: int | None = None, grass: str = "auto"
) -> tuple[float, float, float]:
    """``(red, NIR, NDVI)`` of the mean reflectance over many mown lawns, in closed form."""
    swards = Swards(11, latitude_deg, month, "forest", grass)  # type: ignore[arg-type]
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
    drought = scene_mean(52, 8, "dry")
    assert 0.15 < drought[2] < 0.35
    assert 0.25 < drought[1] < 0.40
    assert drought[0] > 2 * june[0]


def test_wp210o_c4_winter_dormancy_of_a_warm_season_lawn() -> None:
    red, nir, ndvi = scene_mean(30, 1)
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
    def lawn(seed: int, month: int, latitude_deg: float) -> str:
        return Swards(seed, latitude_deg, month, "forest", "auto").likeliest("lawn")

    assert {lawn(seed, 6, 52.0) for seed in range(20)} == {"green"}
    assert lawn(0, 1, 30.0) == "dry"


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


def green_pictures(seed: int, **options: str) -> dict[str, "np.ndarray[Any, Any]"]:
    """The green-band reflectance of the inside of one field of each care, every 0.2 m."""
    built = fields().build(seed=seed, options=BuilderOptions(**options))  # type: ignore[arg-type]
    scene = compile_scene(SceneSpec.model_validate(built.document))
    surface = scene.surface(0)
    values = []
    for index in surface.indices:
        material = scene.materials[index]
        ids = getattr(material.spectrum, "spectrum_ids", None)
        values.append(BANDS[ids[0]][0] * material.factor if ids and ids[0] in BANDS else np.nan)
    band = np.array(values)
    found = {}
    for name, (x0, y0) in {"lawn": (-88, -38), "meadow": (-55, 15), "sports": (15, 15)}.items():
        east, north = np.meshgrid(x0 + 0.1 + 0.2 * np.arange(100), y0 + 0.1 + 0.2 * np.arange(100))
        weights = surface.weights(np.column_stack([east.ravel(), north.ravel()])).T
        used = weights.max(axis=0) > 0
        found[name] = (weights[:, used] @ band[used]).reshape(100, 100)
    return found


def blocks(picture: "np.ndarray[Any, Any]", size: int) -> "np.ndarray[Any, Any]":
    count = len(picture) // size
    cut = picture[: count * size, : count * size]
    return cut.reshape(count, size, count, size).mean(axis=(1, 3))


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_wp210o_c3_a_field_varies_a_little_and_at_more_than_one_size(seed: int) -> None:
    for care, picture in green_pictures(seed, grass="green").items():
        metre = blocks(picture, 5)
        mean = metre.mean()
        # little of it far from the field's own green: two flat colours would give about half
        assert np.mean(np.abs(metre / mean - 1.0) > 0.10) < 0.03, care
        # at 1 m: about as even as main's mapped grass (0.03), rougher where not mown
        assert metre.std() / mean < (0.06 if care == "meadow" else 0.045), care
        assert metre.std() / mean > 0.008, care
        # no edge: neighbouring metres differ no more than main's (renders, about 0.03)
        steps = np.abs(np.diff(metre, axis=0)).mean() + np.abs(np.diff(metre, axis=1)).mean()
        assert steps / 2 / mean < EDGE_OF_MAIN, care
    # still something at 10 m: a pattern of one small size would average away
    ratios = [
        blocks(p, 50).std() / blocks(p, 5).std()
        for p in green_pictures(seed, grass="green").values()
    ]
    assert np.mean(ratios) > 0.2


def test_wp210o_c3_mown_grass_is_more_even_than_a_meadow() -> None:
    spread = dict.fromkeys(("lawn", "meadow", "sports"), 0.0)
    for seed in range(6):
        for care, picture in green_pictures(seed, grass="green").items():
            spread[care] += float(blocks(picture, 5).std() / picture.mean())
    assert spread["meadow"] > 1.3 * spread["lawn"]
    assert WIDTHS["sports"] < WIDTHS["lawn"] < WIDTHS["meadow"]


def test_the_climate_that_thins_the_trees_thins_the_green_grass() -> None:
    def season(climate: str, care: str) -> GrassSeason:
        return Swards(1, 52.0, 6, climate, "auto").season_of(care)  # type: ignore[arg-type]

    forest, desert = season("forest", "lawn"), season("desert", "lawn")
    assert desert.green == pytest.approx(0.5 * forest.green, rel=1e-12, abs=0)
    assert desert.green + desert.mixed + desert.dry == pytest.approx(1.0, rel=1e-12)
    assert desert.dry > forest.dry
    assert season("desert", "sports") == season("forest", "sports")  # watered
