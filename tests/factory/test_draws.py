"""WP-2.7 P2: the dataset document's draws."""

from __future__ import annotations

import random
from collections import Counter
from datetime import datetime

import pytest

from orss.atmosphere.sun import solar_position
from orss.errors import OrssError
from orss.factory.draws import SceneDraw, describe, draw_scene, split_of
from orss.factory.spec import SPLITS, DatasetSpec, interleaved


def dataset(**fields: object) -> DatasetSpec:
    return DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 1234, **fields}
    )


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
    spec = dataset(sun={"hour_utc": {"min": 0, "max": 0.5}, "latitude_deg": {"min": 40, "max": 41}})
    with pytest.raises(OrssError, match=r"sun\.hour_utc"):
        draw_scene(spec, 0)
