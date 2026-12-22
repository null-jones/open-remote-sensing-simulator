"""Polygons with holes: the pure functions behind extruded-polygon geometry (WP-2.10b-3)."""

import math
from collections import Counter
from typing import Any

import numpy as np
import pytest

from orss.scene import polygon as polygon_module
from orss.scene.polygon import (
    MAX_CORNERS,
    ROOF,
    WALLS,
    Polygon,
    PolygonError,
    Prism,
    extrude,
    make_polygon,
    triangulate,
)

SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
ELL = [(0, 0), (20, 0), (20, 8), (8, 8), (8, 20), (0, 20)]


def _rect(x: float, y: float, w: float, h: float) -> list[tuple[float, float]]:
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _star(n: int, seed: int, radius: float = 40.0) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    angle = 2 * math.pi * (np.arange(n) + rng.uniform(0, 0.8, n)) / n
    r = rng.uniform(0.3, 1.0, n) * radius
    return [(float(a), float(b)) for a, b in zip(r * np.cos(angle), r * np.sin(angle), strict=True)]


def _comb(teeth: int) -> list[tuple[float, float]]:
    """A base with thin teeth: many reflex corners."""
    points: list[tuple[float, float]] = [(0.0, 0.0), (float(teeth), 0.0)]
    for i in range(teeth - 1, -1, -1):
        points += [(i + 0.6, 10.0), (i + 0.4, 10.0), (i + 0.4, 1.0), (i + 0.0, 1.0)]
    return points[:-1]


def _check_triangles(polygon: Polygon) -> None:
    """Exact on the integer grid: every triangle turns left, together they have the polygon's
    area, and each edge of a ring is used once and each inner edge once in each direction."""
    faces = triangulate(polygon)
    n = len(polygon.points_m)
    assert len(faces) == n + 2 * (polygon.rings - 1) - 2
    g = polygon.grid
    a, b, c = g[faces[:, 0]], g[faces[:, 1]], g[faces[:, 2]]
    twice = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    assert (twice > 0).all()
    after = polygon.following()
    ring_twice = sum((g[:, 0] * g[after, 1] - g[after, 0] * g[:, 1]).tolist())
    assert sum(twice.tolist()) == ring_twice
    used = Counter((int(f[k]), int(f[(k + 1) % 3])) for f in faces for k in range(3))
    assert set(used.values()) == {1}
    ring_edges = {(i, int(after[i])) for i in range(n)}
    assert ring_edges <= set(used)
    for u, v in set(used) - ring_edges:
        assert (v, u) in used


def _closed(prism: Prism) -> None:
    """Watertight: every edge is used once in each direction."""
    used = Counter((int(f[k]), int(f[(k + 1) % 3])) for f in prism.faces for k in range(3))
    assert set(used.values()) == {1}
    assert all((v, u) in used for u, v in used)


def _volume(prism: Prism) -> float:
    """Divergence theorem; positive only if the faces point outwards."""
    p = prism.vertices[prism.faces] - prism.vertices[0]
    return float(np.sum(p[:, 0] * np.cross(p[:, 1], p[:, 2])) / 6.0)


SHAPES: dict[str, tuple[list, list]] = {
    "square": (SQUARE, []),
    "clockwise": (SQUARE[::-1], []),
    "closing_point_repeated": ([*SQUARE, SQUARE[0]], []),
    "ell": (ELL, []),
    "collinear": ([(0, 0), (5, 0), (10, 0), (10, 5), (10, 10), (5, 10), (0, 10), (0, 5)], []),
    "collinear_hole": (
        SQUARE,
        [[(2, 2), (5, 2), (8, 2), (8, 5), (8, 8), (5, 8), (2, 8), (2, 5)]],
    ),
    "courtyard": (SQUARE, [_rect(3, 3, 4, 4)]),
    "three_holes_in_line": (
        _rect(0, 0, 20, 10),
        [_rect(2, 4, 2, 2), _rect(6, 4, 2, 2), _rect(10, 4, 2, 2)],
    ),
    "grid_of_holes": (
        _rect(0, 0, 41, 41),
        [_rect(1 + 4 * i, 1 + 4 * j, 3, 3) for i in range(10) for j in range(10)],
    ),
    "one_cm_gap": (SQUARE, [_rect(0.01, 0.01, 9.98, 9.98)]),
    "one_cm_slivers": ([(0, 0), (30, 0), (30, 0.01), (15, 0.01), (15, 5), (14.99, 5)], []),
    "comb_1999": (_comb(499), []),
    "star_2000": (_star(2000, 1), []),
    "star_with_holes": (
        _star(200, 2),
        [[(x + dx, y + dy) for x, y in _star(30, 3, 2.0)] for dx, dy in ((-5, 0), (0, 5), (5, -2))],
    ),
    "far_from_origin": ([(x + 49_000.3, y - 51_000.7) for x, y in ELL], []),
}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_triangles_fill_the_polygon_and_the_solid_is_closed_and_outward(name: str) -> None:
    polygon = make_polygon(*SHAPES[name])
    _check_triangles(polygon)
    prism = extrude(polygon, 1.0, 7.0)
    _closed(prism)
    # float64 rounding of the two sums only; the far shape loses about 1e-9 of the value
    assert _volume(prism) == pytest.approx(polygon.area_m2 * 6.0, rel=1e-7, abs=0)


@pytest.mark.parametrize("seed", range(20))
def test_random_polygons(seed: int) -> None:
    holes = [
        [(x + dx, y) for x, y in _star(3 + seed % 7, 100 + seed + int(dx), 1.5)] for dx in (-4, 4)
    ]
    _check_triangles(make_polygon(_star(12 + 5 * seed, seed), holes))


def test_area_and_perimeter_are_the_shoelace_values() -> None:
    polygon = make_polygon(ELL, [_rect(2, 2, 3, 2)])
    assert polygon.area_m2 == pytest.approx(20 * 8 + 8 * 12 - 6, rel=1e-12, abs=0)
    assert polygon.perimeter_m == pytest.approx(80 + 10, rel=1e-12, abs=0)


def test_faces_point_out_and_are_in_the_named_slots() -> None:
    prism = extrude(make_polygon(SQUARE, [_rect(3, 3, 4, 4)]), 0.0, 3.0)
    p = prism.vertices[prism.faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    centre = p.mean(axis=1)
    roof = prism.face_slot == ROOF
    assert (normal[roof] == (0, 0, 1)).all()
    assert (centre[roof, 2] == 3.0).all()
    assert (prism.face_slot[~roof] == WALLS).all()
    assert (normal[(centre[:, 2] == 0.0)] == (0, 0, -1)).all()
    south = np.isclose(centre[:, 1], 0.0)
    assert np.allclose(normal[south], (0, -1, 0))
    # the courtyard's south wall faces north, into the courtyard
    assert np.allclose(normal[np.isclose(centre[:, 1], 3.0) & (~roof)], (0, 1, 0))


def test_wall_coordinates_are_distance_along_and_height_above_base() -> None:
    prism = extrude(make_polygon([(100, 50), (104, 50), (104, 53), (100, 53)]), 2.0, 5.0)
    wall = prism.uvs_m[:8]
    assert wall[..., 0].min() == 100
    assert wall[..., 0].max() == 100 + 14  # once round
    assert wall[..., 1].min() == 50
    assert wall[..., 1].max() == 53  # 3 m of wall
    corner = prism.vertices[prism.faces[:8]]
    # one metre along the wall is one unit of u: compare the edge lengths
    du = wall[:, 1, 0] - wall[:, 0, 0]
    length = np.linalg.norm(corner[:, 1, :2] - corner[:, 0, :2], axis=1)
    assert np.allclose(np.abs(du), length)


def test_neighbours_sharing_a_wall_have_identical_corners() -> None:
    a = make_polygon(_rect(0.1, 0.2, 0.3, 5.0))
    b = make_polygon(_rect(0.1 + 0.3, 0.2, 5.0, 5.0))
    shared = {tuple(p) for p in a.points_m} & {tuple(p) for p in b.points_m}
    assert len(shared) == 2


def test_order_and_result_are_deterministic() -> None:
    outline, holes = SHAPES["grid_of_holes"]
    first = triangulate(make_polygon(outline, holes))
    assert np.array_equal(first, triangulate(make_polygon(outline, holes)))


REFUSED: dict[str, tuple[list, list, int, str]] = {
    "two_points": ([(0, 0), (1, 0)], [], 0, "at least 3"),
    "bow_tie": ([(0, 0), (1, 1), (1, 0), (0, 1)], [], 0, "crosses or touches"),
    "touches_itself": ([(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)], [], 0, "crosses or touches"),
    "folds_back": ([(0, 0), (4, 0), (2, 0), (2, 3)], [], 0, "folds back|crosses or touches"),
    "spike": ([(0, 0), (4, 0), (4, 4), (4, 6), (4, 4.5), (0, 4)], [], 0, "folds back|crosses"),
    "all_on_a_line": ([(0, 0), (1, 0), (2, 0)], [], 0, "folds back|crosses or touches"),
    "duplicate": ([(0, 0), (1, 0), (1, 0), (0, 1)], [], 0, "less than 1 mm apart"),
    "hole_outside": (SQUARE, [_rect(12, 2, 1, 1)], 1, "outside"),
    "hole_crosses": (SQUARE, [_rect(8, 2, 4, 1)], 1, "outside"),
    "hole_touches_outline": (SQUARE, [_rect(0, 2, 1, 1)], 1, "crosses or touches"),
    "holes_touch_at_a_corner": (
        SQUARE,
        [_rect(2, 2, 2, 2), _rect(4, 4, 2, 2)],
        1,
        "crosses or touches",
    ),
    "holes_overlap": (SQUARE, [_rect(2, 2, 3, 3), _rect(4, 4, 3, 3)], 1, "crosses or touches"),
    "hole_in_hole": (SQUARE, [_rect(2, 2, 6, 6), _rect(3, 3, 1, 1)], 2, "inside hole 0"),
    "too_wide": (_rect(0, 0, 10_001, 5), [], 0, "wider"),
    "too_many": (_star(MAX_CORNERS + 1, 1), [], 0, "at most"),
    "too_many_holes": (SQUARE, [_rect(1, 1, 1, 1)] * 101, 1, "at most 100"),
    "not_finite": ([(0, 0), (math.nan, 0), (0, 1)], [], 0, "finite"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refused_with_the_place(name: str) -> None:
    outline, holes, ring, text = REFUSED[name]
    with pytest.raises(PolygonError, match=text) as raised:
        make_polygon(outline, holes)
    assert raised.value.ring == ring


def test_crossing_says_which_edge_and_where() -> None:
    with pytest.raises(PolygonError, match=r"edge 0 of the outline \(from point 0 at east 0") as e:
        make_polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    assert e.value.point == 0


def test_top_below_base_is_refused() -> None:
    with pytest.raises(PolygonError, match="above the base"):
        extrude(make_polygon(SQUARE), 3.0, 3.0)


def test_a_long_zigzag_is_triangulated_with_few_ear_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    # the reviewer's worst case: walking round the ring again and again was cubic
    tests = 0
    real = polygon_module._is_ear

    def counted(*args: Any) -> bool:
        nonlocal tests
        tests += 1
        return real(*args)

    monkeypatch.setattr(polygon_module, "_is_ear", counted)
    n = 500
    zigzag = [[float(k), 5.0 if k % 2 else 0.0] for k in range(n // 2)]
    ring = zigzag + [[x, y + 0.5] for x, y in zigzag[::-1]]
    shape = make_polygon(ring)
    faces = triangulate(shape)
    assert len(faces) == n - 2
    a, b, c = (shape.points_m[faces[:, k]] for k in range(3))
    areas = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    assert (areas > 0).all()
    assert areas.sum() == pytest.approx(shape.area_m2, rel=1e-12)
    # every corner once, and two more for each ear cut
    assert tests <= 3 * n


def test_a_hole_in_the_notch_of_an_l_is_outside() -> None:
    with pytest.raises(PolygonError, match="hole 0 lies outside"):
        make_polygon(ELL, [_rect(14, 14, 2, 2)])


def test_corners_closer_than_a_millimetre_are_refused() -> None:
    with pytest.raises(PolygonError, match="less than 1 mm"):
        make_polygon([(0, 0), (4, 0), (4, 0.0005), (4, 4), (0, 4)])


def test_every_ring_starts_its_wall_coordinate_afresh_and_the_roof_has_its_place() -> None:
    shape = make_polygon(_rect(100, 50, 10, 10), [_rect(102, 52, 2, 2), _rect(106, 56, 2, 2)])
    prism = extrude(shape, 0.0, 3.0)
    n = len(shape.points_m)
    u = prism.uvs_m[:n, 0, 0]  # the first corner of each wall's first triangle
    assert u[shape.starts[:-1]] == pytest.approx([shape.points_m[0, 0]] * 3)
    roof = prism.face_slot == ROOF
    np.testing.assert_array_equal(prism.uvs_m[roof], prism.vertices[prism.faces[roof], :2])
