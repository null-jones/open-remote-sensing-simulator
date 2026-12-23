"""WP-2.7 P2: the dataset document's draws."""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime

import numpy as np
import pytest
from pydantic import ValidationError

from orss.atmosphere.sun import solar_position
from orss.errors import OrssError
from orss.factory.draws import SceneDraw, describe, draw_facts, draw_scene, split_of
from orss.factory.spec import SPLITS, DatasetSpec, bay_sites, interleaved


def dataset(**fields: object) -> DatasetSpec:
    return DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 1234, **fields}
    )


def _band(centre_nm: float, name: str = "a") -> dict[str, object]:
    return {"id": name, "center_nm": centre_nm, "fwhm_nm": 20.0}


@pytest.fixture(scope="module")
def draws() -> list[SceneDraw]:
    spec = dataset()
    return [draw_scene(spec, i) for i in range(400)]


def test_wp27_p2_a_scene_is_the_same_alone_shuffled_and_in_any_count() -> None:
    order = list(range(60))
    random.Random(5).shuffle(order)  # noqa: S311 - a test order, not a secret
    small, large = dataset(count=60), dataset(count=1000)
    shuffled = {i: draw_scene(small, i) for i in order}
    alone = draw_scene(large, 57)
    assert alone == shuffled[57]
    assert all(draw_scene(large, i) == shuffled[i] for i in order)


def test_wp27_p2_the_seed_and_the_index_change_the_draw() -> None:
    a, b = draw_scene(dataset(), 3), draw_scene(dataset(seed=1235), 3)
    assert a.view != b.view
    assert draw_scene(dataset(), 4).view != a.view


def test_wp27_p2_each_block_of_twenty_has_the_stated_split_counts(
    draws: list[SceneDraw],
) -> None:
    for start in range(0, 400, 20):
        counts = Counter(d.split for d in draws[start : start + 20])
        assert counts == {"train": 14, "val": 2, "test": 2, "test_assets": 2}
    # and not the same places in every block
    assert [d.split for d in draws[:20]] != [d.split for d in draws[20:40]]


def test_wp27_p2_no_layout_is_in_two_splits(draws: list[SceneDraw]) -> None:
    bays: dict[str, set[int]] = {name: set() for name in SPLITS}
    lawns = []
    for d in draws:
        if d.recipe == "car_park":
            bays[d.split].add(int(d.parameters["bays"]))  # type: ignore[call-overload]
        else:
            lawns.append((d.parameters["width_m"], d.parameters["depth_m"]))
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not bays[a] & bays[b]
    assert len(set(lawns)) == len(lawns) > 0


def test_wp27_p2_bay_counts_are_interleaved_not_in_ranges() -> None:
    pattern = interleaved((14, 2, 2, 2))
    assert Counter(pattern) == {"train": 14, "val": 2, "test": 2, "test_assets": 2}
    values = {name: [16 + i for i in range(33) if pattern[i % 20] == name] for name in SPLITS}
    for name in SPLITS:
        # every split reaches both the small and the large car parks
        assert min(values[name]) <= 26
        assert max(values[name]) >= 36


def test_wp27_p2_test_assets_are_car_parks(draws: list[SceneDraw]) -> None:
    assert {d.recipe for d in draws if d.split == "test_assets"} == {"car_park"}
    assert {d.parameters["standard"] for d in draws if d.split == "test_assets"} == {"us"}
    others = {d.parameters.get("standard") for d in draws if d.split != "test_assets"}
    assert {"uk", "us"} <= others
    share = sum(d.recipe == "lawn" for d in draws if d.split != "test_assets") / 360
    # binomial, n 360, p 0.2: 5 standard errors is 0.105
    assert share == pytest.approx(0.2, abs=0.105)


def test_wp27_p2_the_drawn_numbers_keep_to_their_ranges(draws: list[SceneDraw]) -> None:
    for d in draws:
        assert 0.10 <= d.view.gsd_m <= 0.15
        assert 0 <= d.view.off_nadir_deg <= 20
        assert 0 <= d.view.image_top_azimuth_deg < 360
        assert max(map(abs, d.view.offset_share)) <= 0.25
        assert 35 <= d.sun.latitude_deg <= 58
        assert 0 <= d.sun.solar_zenith_deg <= 70
        assert 0.03 <= d.air.aod_550nm <= 0.6
        summer = 4 <= int(d.sun.time_utc[5:7]) <= 9
        assert d.air.profile == f"midlatitude_{'summer' if summer else 'winter'}"
        low, high = (1.5, 4.0) if summer else (0.4, 1.4)
        assert low <= d.air.water_vapour_cm <= high


def test_wp27_p2_the_sun_is_that_of_the_drawn_time_and_place(draws: list[SceneDraw]) -> None:
    for d in draws[:20]:
        time = datetime.fromisoformat(d.sun.time_utc.replace("Z", "+00:00"))
        found = solar_position(time, d.sun.latitude_deg, 0.0, 0.0)
        # the draw rounds to 4 decimals
        assert float(found.solar_zenith_deg) == pytest.approx(d.sun.solar_zenith_deg, abs=1e-4)
        assert float(found.solar_azimuth_deg) == pytest.approx(d.sun.solar_azimuth_deg, abs=1e-4)


def test_wp27_p2_the_text_says_what_varies_and_the_seeds() -> None:
    draw = draw_scene(dataset(), 0)
    text = describe(draw)
    assert f"render {draw.render_seed}" in text
    assert f"recipe {draw.parameters['seed']}" in text
    assert draw.split in text
    assert split_of(dataset(), 0) == draw.split


def test_wp27_p2_a_negative_scene_number_is_refused() -> None:
    with pytest.raises(OrssError, match="0 or more"):
        draw_scene(dataset(), -1)


def test_wp27_p2_a_sun_never_high_enough_says_what_to_change() -> None:
    with pytest.raises(ValidationError, match="widen hour_utc"):
        dataset(sun={"hour_utc": {"min": 0, "max": 0.5}, "latitude_deg": {"min": 40, "max": 41}})


@pytest.mark.parametrize(
    "sun",
    [
        {"latitude_deg": {"min": 60, "max": 66}, "max_zenith_deg": 37},
        {"latitude_deg": {"min": 50, "max": 66}, "max_zenith_deg": 27},
    ],
)
def test_wp27_p4_a_sun_hardly_ever_high_enough_is_refused_at_once(sun: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="under 1%"):
        dataset(sun=sun)


def test_wp27_p2_no_site_is_in_two_splits(draws: list[SceneDraw]) -> None:
    """A site is one outline and number of rows: neighbouring bay counts share it."""
    sites = bay_sites(16, 48)
    assert sorted(n for site in sites for n in site) == list(range(16, 49))
    assert len(sites) == 18
    assert (31, 32) in sites
    site_of = {n: i for i, site in enumerate(sites) for n in site}
    splits: dict[int, set[str]] = {}
    for d in draws:
        if d.recipe == "car_park":
            splits.setdefault(site_of[int(d.parameters["bays"])], set()).add(d.split)  # type: ignore[call-overload]
    assert all(len(found) == 1 for found in splits.values())
    assert set().union(*splits.values()) == set(SPLITS)


def test_wp27_p2_too_few_sites_for_the_splits_are_refused() -> None:
    with pytest.raises(Exception, match="has 1 sites, too few"):
        dataset(car_park={"bays": {"min": 16, "max": 18}})


def test_wp27_p2_the_parts_of_a_draw_vary_on_their_own(draws: list[SceneDraw]) -> None:
    parks = [d for d in draws if d.recipe == "car_park"]
    lawns = [d for d in draws if d.recipe == "lawn"]
    assert all(d.render_seed != d.parameters["seed"] for d in draws)
    assert all(d.view.view_azimuth_deg != d.view.image_top_azimuth_deg for d in draws)
    assert {d.air.aerosol_type for d in draws} == {"continental", "urban", "maritime"}
    # log-normal with sigma 0.5: the quartiles are a factor exp(0.67) = 2 apart
    low, high = np.quantile([d.air.aod_550nm for d in draws], [0.25, 0.75])
    assert high / low == pytest.approx(1.96, rel=0.2, abs=0)
    assert {d.parameters["trees"] for d in lawns} == set(range(7))
    # bays and occupancy come from separate streams: |r| under 5 / sqrt(n)
    trained = [d for d in parks if d.split == "train" and d.parameters["occupancy"]]
    r = np.corrcoef(
        [d.parameters["bays"] for d in trained], [d.parameters["occupancy"] for d in trained]
    )[0, 1]
    assert abs(r) < 5 / np.sqrt(len(trained))


def test_wp27_p2_the_blocks_are_shuffled_each_on_its_own() -> None:
    spec = dataset()
    blocks = [tuple(split_of(spec, 20 * b + i) for i in range(20)) for b in range(8)]
    assert len(set(blocks)) == 8


def test_wp27_p2_a_few_car_parks_are_empty() -> None:
    spec = dataset()
    parks = [d for i in range(1200) if (d := draw_scene(spec, i)).recipe == "car_park"]
    share = sum(d.parameters["occupancy"] == 0 for d in parks) / len(parks)
    # binomial, p 0.05, n about 980: 5 standard errors is 0.035
    assert share == pytest.approx(0.05, abs=0.035)
    none = dataset(car_park={"empty_share": 0.0})
    assert all(draw_scene(none, i).parameters.get("occupancy", 1) != 0 for i in range(200))


def test_wp27_p2_south_of_the_equator_the_seasons_are_the_other_way() -> None:
    spec = dataset(sun={"latitude_deg": {"min": -50, "max": -35}})
    found = [draw_scene(spec, i) for i in range(60)]
    for d in found:
        month = int(d.sun.time_utc[5:7])
        summer = not 4 <= month <= 9
        assert d.air.profile == f"midlatitude_{'summer' if summer else 'winter'}"
        if month in (12, 1, 2):
            assert d.season == "summer"
        if month in (6, 7, 8):
            assert d.season == "winter"
        assert " S: " in describe(d)


def test_wp27_p2_the_tropics_take_the_tropical_profile() -> None:
    spec = dataset(sun={"latitude_deg": {"min": -20, "max": 20}})
    found = [draw_scene(spec, i) for i in range(30)]
    assert {d.air.profile for d in found} == {"tropical"}
    assert all(1.5 <= d.air.water_vapour_cm <= 4.0 for d in found)


def test_wp27_p2_north_of_the_equator_the_seasons_follow_the_months(
    draws: list[SceneDraw],
) -> None:
    names = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 6: "summer", 9: "autumn"}
    seen = 0
    for d in draws:
        month = int(d.sun.time_utc[5:7])
        if month in names:
            assert d.season == names[month]
            seen += 1
    assert seen > 100
    assert " N: " in describe(draws[0])


def test_wp27_p2_the_facts_of_a_draw_are_plain_data() -> None:
    spec = dataset()
    draw = draw_scene(spec, 5)
    facts = json.loads(json.dumps(draw_facts(spec, draw)))
    assert (facts["scene"], facts["dataset_seed"], facts["render_seed"]) == (
        5,
        1234,
        draw.render_seed,
    )
    assert facts["sun"]["time_utc"] == draw.sun.time_utc
    assert facts["air"]["aod_550nm"] == draw.air.aod_550nm
    assert facts["view"]["gsd_m"] == draw.view.gsd_m


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"air": {"aod_550nm_median": 0.7}}, "within aod_550nm_limits"),
        ({"air": {"aod_550nm_median": 0.02}}, "within aod_550nm_limits"),
        (
            {"sensor": {"bands": {"type": "list", "items": [_band(1300.0)]}}},
            "silicon camera",
        ),
        (
            {"sensor": {"bands": {"type": "list", "items": [_band(395.0)]}}},
            "silicon camera",
        ),
        (
            {"sensor": {"bands": {"type": "list", "items": [_band(560.1), _band(560.3, "b")]}}},
            "same nanometre",
        ),
    ],
)
def test_wp27_p2_impossible_values_are_refused(change: dict[str, object], says: str) -> None:
    with pytest.raises(Exception, match=says):
        dataset(**change)


def test_wp27_p2_the_recipe_numbers_have_their_own_stream(draws: list[SceneDraw]) -> None:
    """The stated construction: purpose 1 of scene i is its recipe numbers, first the cover."""
    spec = dataset()
    for d in [d for d in draws if d.recipe == "car_park" and d.parameters["occupancy"]][:10]:
        stream = np.random.default_rng(np.random.SeedSequence(spec.seed, spawn_key=(0, d.index, 1)))
        assert d.parameters["occupancy"] == round(float(stream.uniform(0.1, 0.95)), 4)
