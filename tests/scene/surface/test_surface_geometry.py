"""WP-1.13a (b): marking areas, distances and mask values match closed forms.

Areas are measured on a regular grid of spacing ``h`` = 4 mm. The error of such a count is at
most about perimeter times ``h`` and in practice far less; 1% (relative) is allowed, which for
every shape here is well below the area of a 1 cm error in a line's width.
"""

import itertools
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from orss.scene.surface import (
    Arc,
    Arrow,
    CoverageField,
    Crossing,
    Footprint,
    InsidePolygon,
    Inverse,
    Markings,
    NearEdge,
    NearFootprints,
    NearPolyline,
    Patches,
    Paths,
    Polyline,
    PolylineDistance,
    Product,
    RectangleOutline,
    Segment,
    Spots,
    Stripes,
    Uniform,
    Union,
    paint_left,
    wear_for_paint_left,
)

H = 0.004


def _area(field: CoverageField, low: tuple[float, float], high: tuple[float, float]) -> float:
    x = np.arange(low[0] + 0.31 * H, high[0], H)
    y = np.arange(low[1] + 0.63 * H, high[1], H)
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    return float(field.evaluate(grid).sum()) * H * H


def _at(field: CoverageField, *points: tuple[float, float]) -> npt.NDArray[np.float64]:
    return field.evaluate(np.array(points))


def _rotate(x: float, y: float, angle_deg: float) -> tuple[float, float]:
    turn = np.radians(angle_deg)
    return (
        float(x * np.cos(turn) - y * np.sin(turn)),
        float(x * np.sin(turn) + y * np.cos(turn)),
    )


def test_b_segment_area_and_edges() -> None:
    end = _rotate(5.0, 0.0, 30.0)
    paint = Markings((Segment((0.0, 0.0), end, 0.2),))
    assert _area(paint, (-0.5, -0.5), (5.0, 3.0)) == pytest.approx(5.0 * 0.2, rel=0.01, abs=0)
    inside = [_rotate(2.0, side * (0.1 - 1e-6), 30.0) for side in (-1, 1)]
    outside = [_rotate(2.0, side * (0.1 + 1e-6), 30.0) for side in (-1, 1)]
    assert list(_at(paint, *inside)) == [1.0, 1.0]
    assert list(_at(paint, *outside)) == [0.0, 0.0]
    # Flat ends: nothing beyond them.
    assert list(_at(paint, _rotate(-0.001, 0, 30.0), _rotate(5.001, 0, 30.0))) == [0.0, 0.0]


@pytest.mark.parametrize("sweep_deg", [90.0, 250.0, 360.0])
def test_b_arc_area_is_radius_sweep_width(sweep_deg: float) -> None:
    paint = Markings((Arc((1.0, -2.0), 1.5, 40.0, sweep_deg, 0.12),))
    expected = 1.5 * np.radians(sweep_deg) * 0.12
    assert _area(paint, (-0.7, -3.7), (2.7, -0.3)) == pytest.approx(expected, rel=0.01, abs=0)
    middle = _rotate(1.5, 0.0, 40.0 + sweep_deg / 2)
    assert list(_at(paint, (1.0 + middle[0], -2.0 + middle[1]))) == [1.0]


def test_b_rectangle_outline_area() -> None:
    paint = Markings((RectangleOutline((0.0, 0.0), 4.0, 2.0, 20.0, 0.15),))
    assert _area(paint, (-2.5, -2.0), (2.5, 2.0)) == pytest.approx(
        2.0 * (4.0 + 2.0) * 0.15, rel=0.01, abs=0
    )
    assert list(_at(paint, (0.0, 0.0), _rotate(2.0 + 0.07, 1.0 + 0.07, 20.0))) == [0.0, 1.0]


def test_b_arrow_area() -> None:
    arrow = Arrow((0.0, 0.0), 0.0, 2.0, 0.2, 0.7, 0.6)
    expected = 1.3 * 0.2 + 0.5 * 0.7 * 0.6
    assert arrow.area_m2 == pytest.approx(expected, rel=1e-12, abs=0)
    paint = Markings((arrow,))
    assert _area(paint, (-0.1, -0.4), (2.1, 0.4)) == pytest.approx(expected, rel=0.01, abs=0)
    assert list(_at(paint, (1.999, 0.0), (2.001, 0.0), (1.31, 0.29), (1.31, 0.31))) == [1, 0, 1, 0]


def test_b_crossing_area_and_stripe_count() -> None:
    crossing = Crossing((0.0, 0.0), 0.0, span_m=4.6, length_m=2.5, stripe_m=0.5, gap_m=0.5)
    assert crossing.stripes == 5
    paint = Markings((crossing,))
    assert _area(paint, (-3.0, -1.5), (3.0, 1.5)) == pytest.approx(5 * 0.5 * 2.5, rel=0.01, abs=0)
    assert list(_at(paint, (0.0, 0.0), (0.5, 0.0), (1.0, 0.0))) == [1.0, 0.0, 1.0]


def test_b_polyline_right_angle_area() -> None:
    """Two bars sharing a ``w/2`` square at the corner, plus a quarter disc outside it."""
    w = 0.3
    paint = Markings((Polyline(((0.0, 0.0), (2.0, 0.0), (2.0, 1.5)), w),))
    expected = (2.0 + 1.5) * w - w**2 / 4 + np.pi * w**2 / 16
    assert _area(paint, (-0.2, -0.2), (2.3, 1.6)) == pytest.approx(expected, rel=0.01, abs=0)


def test_b_polyline_distance_matches_closed_form() -> None:
    lines = (((0.0, 0.0), (10.0, 0.0), (10.0, 10.0)),)
    distance = PolylineDistance(lines, 5.0)
    points = np.array([(3.0, 2.0), (-3.0, -4.0 + 1e-3), (8.0, 1.5), (13.0, 14.0 - 1e-3)])
    expected = [2.0, np.hypot(3.0, 4.0 - 1e-3), 1.5, np.hypot(3.0, 4.0 - 1e-3)]
    assert distance(points) == pytest.approx(expected, rel=1e-12, abs=0)
    assert np.isinf(distance(np.array([(3.0, 9.0)]))[0])


def test_b_paths_profile_and_wheel_tracks() -> None:
    line = (((0.0, 0.0), (20.0, 0.0)),)
    track = Paths(1, line, width_m=1.0, softness_m=0.4, strength=0.8, ragged_m=0.0, patchiness=0.0)
    values = _at(track, (10.0, 0.0), (10.0, 0.299), (10.0, 0.5), (10.0, 0.701))
    assert values == pytest.approx([0.8, 0.8, 0.4, 0.0], rel=1e-9, abs=1e-9)
    tyres = Paths(
        1, line, width_m=0.4, softness_m=0.0, gauge_m=1.6, strength=1.0, ragged_m=0, patchiness=0
    )
    assert list(_at(tyres, (5, 0.0), (5, 0.8), (5, -0.8), (5, 1.1), (5, 0.59))) == [0, 1, 1, 0, 0]
    assert _area(tyres, (2.0, -2.0), (6.0, 2.0)) == pytest.approx(2 * 0.4 * 4.0, rel=0.01, abs=0)


def test_b_near_polyline_and_near_edge_values() -> None:
    near = NearPolyline((((0.0, 0.0), (10.0, 0.0)),), 2.0)
    assert _at(near, (5, 0), (5, 1), (5, 2.5)) == pytest.approx([1.0, 0.5, 0.0], abs=1e-12)
    square = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
    edge = NearEdge(square, 2.0)
    assert _at(edge, (1.0, 5.0), (-1.0, 5.0), (5.0, 5.0)) == pytest.approx([0.5, 0, 0], abs=1e-12)
    both = NearEdge(square, 2.0, inside_only=False)
    assert _at(both, (-1.0, 5.0)) == pytest.approx([0.5], abs=1e-12)


def test_b_inside_polygon_area() -> None:
    triangle = InsidePolygon(((0.0, 0.0), (3.0, 0.0), (0.0, 2.0)))
    assert _area(triangle, (-0.5, -0.5), (3.5, 2.5)) == pytest.approx(3.0, rel=0.01, abs=0)


def test_b_near_footprints_distance() -> None:
    car = Footprint((2.0, 3.0), 4.0, 2.0, 90.0)
    hard = NearFootprints((car,))
    assert list(_at(hard, (2.0, 4.99), (2.0, 5.01), (2.99, 3.0), (3.01, 3.0))) == [1, 0, 1, 0]
    soft = NearFootprints((car,), 1.0)
    assert _at(soft, (3.5, 3.0), (2.0, 6.0)) == pytest.approx([0.5, 0.0], abs=1e-12)
    assert NearFootprints((), 1.0).evaluate([(0.0, 0.0)]).tolist() == [0.0]


def test_b_combinations() -> None:
    a, b = Uniform(0.5), Uniform(0.4)
    point = [(0.0, 0.0)]
    assert Product((a, b)).evaluate(point) == pytest.approx([0.2], rel=1e-12, abs=0)
    assert Union((a, b)).evaluate(point) == pytest.approx([0.7], rel=1e-12, abs=0)
    assert Inverse(b).evaluate(point) == pytest.approx([0.6], rel=1e-12, abs=0)


def test_b_stripes_cover_half_the_ground() -> None:
    stripes = Stripes(1, width_m=1.0, strength=1.0, wander_m=0.0, softness_m=0.0)
    assert list(_at(stripes, (0.0, 0.5), (0.0, 1.5), (7.0, 2.5), (0.0, -0.5))) == [0, 1, 0, 1]
    soft = Stripes(1, width_m=1.0, strength=1.0, wander_m=0.0, softness_m=0.2)
    assert _at(soft, (0.0, 1.0), (0.0, 2.0)) == pytest.approx([0.5, 0.5], abs=1e-9)


def test_b_placed_spot_size() -> None:
    """A regular disc covers ``pi R**2``."""
    spot = Spots(
        1,
        centres=((0.0, 0.0),),
        diameter_m=(1.0, 1.0),
        strength=(1.0, 1.0),
        softness=0.0,
        irregularity=0.0,
        core=0.0,
    )
    assert _area(spot, (-0.7, -0.7), (0.7, 0.7)) == pytest.approx(np.pi / 4, rel=0.01, abs=0)


def test_b_worn_paint_loses_the_stated_share() -> None:
    """Without extra wear, more wear leaves less paint and none appears outside the line by
    more than the nibbled edge."""
    line = (Segment((0.0, 0.0), (200.0, 0.0), 0.1),)
    x = np.random.default_rng(5).uniform(0.5, 199.5, 60_000)
    y = np.random.default_rng(6).uniform(-0.03, 0.03, 60_000)
    on = np.stack([x, y], axis=1)
    kept = [Markings(line, wear=w, seed=3).evaluate(on).mean() for w in (0.0, 0.3, 0.6, 1.0)]
    assert kept[0] == 1.0
    assert all(a - b > 0.1 for a, b in itertools.pairwise(kept))
    assert kept[-1] < 0.25
    far = on + np.array([0.0, 0.2])
    assert Markings(line, wear=1.0, seed=3).evaluate(far).max() == 0.0
    tracked = Markings(line, wear=0.3, seed=3, extra_wear=Uniform(1.0))
    assert tracked.evaluate(on).mean() < kept[1] - 0.2
    untouched = Markings(line, wear=0.0, seed=3, extra_wear=Uniform(0.0))
    assert untouched.evaluate(on).mean() > 0.999


def test_b_patch_seam_is_the_band_inside_each_edge() -> None:
    """A rectangle's seam of width ``s`` covers ``2 s (a + b - 2 s)``; both share placement."""
    patch = Patches(3, density_per_m2=0.001, size_m=(2.0, 2.0), aspect_min=1.0, ragged_m=0.0)
    seam = replace(patch, seam_m=0.1)
    points = np.random.default_rng(8).uniform(-300.0, 300.0, (400_000, 2))
    whole, band = patch.evaluate(points), seam.evaluate(points)
    assert np.all(band <= whole)
    # A 2 m square: the band is 1 - (1.8 / 2)**2 = 0.19 of it (standard error 0.01).
    assert band.sum() / whole.sum() == pytest.approx(0.19, abs=0.05)
    irregular = replace(patch, shape="irregular")
    inner = replace(irregular, seam_m=0.1).evaluate(points)
    assert 0 < inner.sum() < irregular.evaluate(points).sum()


@pytest.mark.parametrize("presence", [0.0, 0.4, 1.0])
def test_b_spot_presence_is_the_share_of_places_with_a_spot(presence: float) -> None:
    centres = tuple((float(x), float(y)) for x in range(0, 100, 5) for y in range(0, 100, 5))
    spots = Spots(4, centres=centres, diameter_m=(1.0, 1.0), presence=presence)
    share = (spots.evaluate(np.array(centres)) > 0).mean()
    assert share == pytest.approx(presence, abs=0.12)  # 400 places: 5 standard errors


def test_b_mask_fade_sets_a_hard_or_soft_band() -> None:
    line = (((0.0, 0.0), (10.0, 0.0)),)
    hard = NearPolyline(line, 1.0, fade_m=0.0)
    assert list(_at(hard, (5, 0.99), (5, 1.01))) == [1.0, 0.0]
    half = NearPolyline(line, 1.0, fade_m=0.5)
    assert _at(half, (5, 0.4), (5, 0.75), (5, 1.2)) == pytest.approx([1.0, 0.5, 0.0], abs=1e-12)
    car = (Footprint((0.0, 0.0), 2.0, 2.0),)
    around = NearFootprints(car, 1.0, fade_m=0.0)
    assert list(_at(around, (1.99, 0.0), (2.01, 0.0))) == [1.0, 0.0]


@pytest.mark.parametrize("wear", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_b_paint_left_predicts_the_paint_that_stays(wear: float) -> None:
    """Worn paint over 16 independent seeds against ``paint_left``; 0.02 covers the flake
    threshold's finite width."""
    line = (Segment((0.0, 0.0), (400.0, 0.0), 0.4),)
    rng = np.random.default_rng(12)
    points = np.stack([rng.uniform(1, 399, 20_000), rng.uniform(-0.15, 0.15, 20_000)], axis=1)
    seeds = np.random.SeedSequence(1136).generate_state(16, np.uint64)
    means = [Markings(line, wear=wear, seed=int(s)).evaluate(points).mean() for s in seeds]
    assert np.mean(means) == pytest.approx(paint_left(wear), abs=0.02)
    assert wear_for_paint_left(paint_left(wear)) == pytest.approx(wear, abs=1e-3)
