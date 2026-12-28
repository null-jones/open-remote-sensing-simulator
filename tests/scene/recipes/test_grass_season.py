"""WP-2.10o: the rule for how green grass is (criterion 1), against what its sources say."""

import pytest

from orss.scene.recipes.grass_season import (
    CARES,
    STATES,
    field_state,
    grass_season,
    northern_month,
)


@pytest.mark.parametrize("care", CARES)
@pytest.mark.parametrize("latitude", [-90, -52, -35, -15, 0, 5, 30, 45.5, 52, 68, 90])
def test_wp210o_c1_shares_are_shares_at_every_place_and_month(care: str, latitude: float) -> None:
    for month in range(1, 13):
        s = grass_season(latitude, month, care)  # type: ignore[arg-type]
        parts = [s.of(state) for state in STATES]
        assert all(0.0 <= p <= 1.0 for p in parts)
        assert sum(parts) == pytest.approx(1.0, abs=1e-12)
        assert all(0.0 <= s.spread(state) <= 0.5 for state in STATES)


def test_wp210o_c1_the_southern_calendar_is_six_months_on() -> None:
    assert northern_month(-35, 1) == 7
    assert northern_month(-35, 7) == 1
    assert northern_month(35, 1) == 1
    for month in range(1, 13):
        assert grass_season(-52, month) == grass_season(52, (month + 5) % 12 + 1)


def test_wp210o_c1_a_temperate_lawn_is_green_in_june_and_browns_in_late_summer() -> None:
    june = grass_season(52, 6)
    august = grass_season(52, 8)
    assert june.green > 0.7
    assert june.dry < 0.1
    assert august.dry > june.dry + 0.1
    # the southern late summer is February
    assert grass_season(-52, 2) == august


def test_wp210o_c1_cool_season_grass_keeps_some_green_in_a_mild_winter() -> None:
    january = grass_season(52, 1)
    assert 0.1 < january.green < grass_season(52, 5).green
    assert january.mixed > january.dry


def test_wp210o_c1_the_tropics() -> None:
    # equatorial: green all year
    assert all(grass_season(0, m).green > 0.8 for m in range(1, 13))
    # savanna at 15 N: dry season in winter, wet in summer; at 15 S the other way round
    assert grass_season(15, 1).dry > 0.5
    assert grass_season(15, 8).green > 0.75
    assert grass_season(-15, 7) == grass_season(15, 1)


def test_wp210o_c1_subtropical_winter_dormancy_of_warm_season_grass() -> None:
    assert grass_season(30, 1).dry > grass_season(30, 4).dry + 0.2


def test_wp210o_c1_care() -> None:
    lawn, sports = grass_season(45, 8, "lawn"), grass_season(45, 8, "sports")
    assert sports.green > lawn.green
    assert sports.dry < lawn.dry
    assert grass_season(45, 8, "verge").dry > lawn.dry
    assert grass_season(45, 8, "pasture").green < lawn.green


def test_wp210o_c1_latitude_is_linear_between_the_rows() -> None:
    low, mid, high = (grass_season(lat, 8).dry for lat in (45, 50, 55))
    assert mid == pytest.approx((low + high) / 2, abs=1e-12)
    assert grass_season(80, 7) == grass_season(70, 7)


def test_wp210o_c1_a_field_draws_its_state_with_the_shares() -> None:
    season = grass_season(30, 1)
    assert field_state(season, 0.0) == "green"
    assert field_state(season, season.green + 1e-9) == "mixed"
    assert field_state(season, 1.0 - 1e-9) == "dry"


@pytest.mark.parametrize(
    ("latitude", "month", "care", "field"),
    [(91, 1, "lawn", "latitude_deg"), (0, 13, "lawn", "month"), (0, 1, "golf", "care")],
)
def test_wp210o_c1_bad_values_are_named(latitude: float, month: int, care: str, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        grass_season(latitude, month, care)  # type: ignore[arg-type]
