"""Stated quantities of the recipes, measured on the compiled fields (acceptance: conditions).

Each estimate is the mean over 8 documents with independent seeds (root seeds recorded in the
tests); the z-score uses the spread of those 8 as the standard error.
"""

import numpy as np
import pytest
from tests.scene.recipes.helpers import (
    coverage,
    layers,
    only,
    seeds,
    segment_points,
    spec_of,
    z_score,
)

from orss.scene.layered import compile_scene
from orss.scene.recipes import car_park, lawn

CONDITIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


@pytest.mark.parametrize("left", [1.0, 0.6, 0.3])
def test_remaining_paint_matches_the_request(left: float) -> None:
    found = []
    for seed in seeds(1, 8):
        document = car_park(bays=40, paint_left=left, seed=seed)
        points = segment_points(
            layers(document)["bay_lines"]["strokes"], np.random.default_rng(seed), 20_000
        )
        found.append(float(coverage(document, "bay_lines", points).mean()))
    if left == 1.0:
        assert found == pytest.approx([1.0] * 8, abs=1e-9)
        return
    # The markings field states that its paint_left holds to about 0.01; 0.015 allows that.
    error = float(np.std(found, ddof=1)) / np.sqrt(len(found))
    assert abs(float(np.mean(found)) - left) < 0.015 + 5 * error


@pytest.mark.parametrize("wanted", [0.25, 1.0, 1.8])
def test_crack_length_per_area_matches_the_request(wanted: float) -> None:
    # The quantity is cracked area over crack width; see aisle._CRACK_AREA.
    found = []
    for seed in seeds(2, 8):
        document = car_park(bays=40, crack_m_per_m2=wanted, seed=seed, patch_share=0)
        points = np.random.default_rng(seed).uniform((-20, -12), (20, 12), (250_000, 2))
        found.append(
            sum(
                float(coverage(document, name, points).mean()) / layers(document)[name]["width_m"]
                for name in ("cracks", "cracks_sealed")
            )
        )
    # 6 % allows the calibration of the field's area per length over its spacings.
    error = float(np.std(found, ddof=1)) / np.sqrt(len(found))
    assert abs(float(np.mean(found)) - wanted) < 0.06 * wanted + 5 * error


@pytest.mark.parametrize("wanted", [0.05, 0.2, 0.4])
def test_bare_soil_fraction_matches_the_request(wanted: float) -> None:
    found = []
    for seed in seeds(3, 8):
        document = lawn(bare_soil=wanted, seed=seed)
        points = np.random.default_rng(seed).uniform((-20, -15), (20, 15), (60_000, 2))
        surface = compile_scene(spec_of(only(document))).surface(0)
        compiled = compile_scene(spec_of(only(document)))
        soil = [compiled.materials[i].material_id == "soil" for i in surface.indices]
        found.append(float(surface.weights(points)[soil].sum(0).mean()))
    assert abs(z_score(found, wanted)) < 5


def _stated(condition: float) -> dict[str, float]:
    """What the documents of one condition ask for."""
    park = layers(car_park(condition=condition, seed=4))
    turf = lawn(condition=condition, seed=4)
    shares = {p["material"]: p["share"] for p in turf["materials"]["lawn"]["base"]["stops"]}
    grass = layers(turf)
    cracks = [park[n] for n in ("cracks", "cracks_sealed") if n in park]
    return {
        "paint_left": park["bay_lines"]["paint_left"],
        "cracked": sum(1.0 / x["spacing_m"] for x in cracks),
        "patched": park.get("patches", {}).get("coverage", 0.0),
        "dirt": park.get("dirt", {}).get("coverage", 0.0),
        "bare": shares.get("soil", 0.0),
        "dry": shares.get("grass_dry", 0.0) + shares.get("thatch", 0.0),
        "desire": grass.get("desire_lines", {}).get("strength", 0.0),
    }


def test_quantities_rise_or_fall_with_condition() -> None:
    series = [_stated(c) for c in CONDITIONS]
    for key in series[0]:
        values = [s[key] for s in series]
        steps = np.diff(values)
        if key == "paint_left":
            assert np.all(steps <= 0)
            assert values[-1] < values[0] - 0.3
        else:
            assert np.all(steps >= 0), key
            assert values[-1] > values[0], key


def test_condition_zero_is_clean_and_one_has_every_effect() -> None:
    new = set(layers(car_park(condition=0.0)))
    assert new == {
        "concrete", "slab_joints", "bay_lines", "accessible_marks", "aisle_marks", "drains",
        # grass outside the lot is never one flat mixture
        "verge", "verge_drifts", "verge_swathes", "verge_leaves", "verge_edge",
        # sound asphalt is not flat: paving passes and drawn-out bands show from the first day
        "paving_strips", "bands_dark",
    }  # fmt: skip
    assert layers(car_park(condition=0.0))["bay_lines"]["paint_left"] == 1.0
    old = set(layers(car_park(condition=1.0)))
    assert {
        "tyre_tracks", "drip_line", "oil_drips", "oil_stains", "patches", "cracks",
        "cracks_sealed", "fatigue", "slabs_replaced", "kerb_dirt", "dirt",
        "weeds", "litter", "verge_soil", "desire_path",
    } <= old  # fmt: skip
    assert all("dirt" not in o for o in car_park(condition=0.0)["objects"].values())
    assert any("dirt" in o for o in car_park(condition=1.0)["objects"].values())
    assert set(layers(lawn(condition=0.0))) == {"leaves", "mowing", "walks", "walk_joints"}
    assert {
        "weeds", "trampled", "under_trees", "desire_lines", "edge_wear", "overgrowth", "litter",
    } <= set(layers(lawn(condition=1.0)))  # fmt: skip


def test_new_asphalt_has_soft_tone_and_paving_strips() -> None:
    document = car_park(condition=0.0)
    surface = document["materials"]["pavement"]
    tone = surface["base"]["brightness"]
    assert tone["cv"] >= 0.02  # the round part; the bands below carry the rest
    assert max(tone["scales_m"]) <= 8.0
    assert min(tone["scales_m"]) >= 1.0
    strips = layers(document)["paving_strips"]
    assert strips["fade_m"] > 0  # joints fade out along their length
    long = [line for line in strips["polylines_m"] if line[-1][0] - line[0][0] > 21.0]
    middles = np.sort([np.mean([p[1] for p in line]) for line in long])
    passes = [g.mean() for g in np.split(middles, np.flatnonzero(np.diff(middles) > 2.0) + 1)]
    assert np.ptp(np.diff(passes)) > 0.6  # passes of different widths do not repeat regularly
    sway = [np.ptp([p[1] for p in line]) for line in strips["polylines_m"] if len(line) > 6]
    assert 0.1 < np.median(sway) < 0.7  # a few decimetres over 10 to 20 m


def test_soft_bands_run_along_the_aisles_four_to_eight_times_as_long_as_wide() -> None:
    surface = layers(car_park(condition=0.3))
    for name in ("bands_dark",):
        band = surface[name]
        ends = [(line[0], line[-1]) for line in band["polylines_m"]]
        along, across = np.abs(np.diff(np.asarray(ends), axis=1))[:, 0].T
        ratio = along / band["width_m"]
        assert ratio.min() >= 4.3  # 5 to 8 before the wander moves the ends apart
        assert ratio.max() <= 8.6
        assert np.median(across / along) < np.tan(np.radians(5.0))
