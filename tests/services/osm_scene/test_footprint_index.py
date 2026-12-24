"""WP-2.10c2: the edges of a large outline are looked up in bands, and every answer is the one a
loop over all of them gives."""

import math
from collections.abc import Sequence

import numpy as np

from orss.services.osm_scene import geometry
from orss.services.osm_scene.footprints import _Area, _cross

Ring = list[tuple[float, float]]


def _ring(rng: np.random.Generator, centre: tuple[float, float], radius: float, n: int) -> Ring:
    """A star-shaped outline, its corners on whole decimetres so that some line up exactly."""
    angles = np.sort(rng.uniform(0, 2 * math.pi, n))
    radii = rng.uniform(0.3, 1.0, n) * radius
    return [
        (round(centre[0] + r * math.cos(a), 1), round(centre[1] + r * math.sin(a), 1))
        for a, r in zip(angles, radii, strict=True)
    ]


def _covers(outer: Ring, holes: Sequence[Ring], p: tuple[float, float], radius: float) -> bool:
    if geometry.inside(p, outer) and not any(geometry.inside(p, h) for h in holes):
        return True
    return radius > 0 and any(
        geometry.distance_to_segment(p, a, b) < radius
        for ring in (outer, *holes)
        for a, b in geometry.edges(ring)
    )


def _overlaps(outer: Ring, holes: Sequence[Ring], shape: Ring) -> bool:
    if any(
        _cross(a, b, c, d)
        for a, b in geometry.edges(shape)
        for ring in (outer, *holes)
        for c, d in geometry.edges(ring)
    ):
        return True
    return _covers(outer, holes, geometry.interior_point(shape), 0.0) or any(
        geometry.inside(p, shape) for p in outer
    )


def test_wp210c2_an_indexed_outline_answers_as_a_loop_over_every_edge() -> None:
    rng = np.random.default_rng(210)
    answers = []
    for case in range(12):
        outer = _ring(rng, (0.0, 0.0), 60.0, int(rng.integers(3, 700)))
        holes = tuple(_ring(rng, (0.0, 0.0), 12.0, 40) for _ in range(case % 3))
        area = _Area("ground", outer, holes)
        places = [(float(x), float(y)) for x, y in rng.uniform(-70, 70, (60, 2))]
        places += outer[:20]  # on the outline itself
        for x, y in places:
            radius = float(rng.choice([0.0, 0.5, 3.0]))
            expected = _covers(outer, holes, (x, y), radius)
            assert area.covers((x, y), radius) == expected, (case, x, y, radius)
            shape = _ring(rng, (x, y), float(rng.uniform(0.2, 4.0)), int(rng.integers(3, 8)))
            found = _overlaps(outer, holes, shape)
            assert area.overlaps(shape) == found, (case, x, y)
            answers += [expected, found]
    assert 0.2 < sum(answers) / len(answers) < 0.8  # both answers are tried


def test_wp210c2_a_flat_outline_is_no_trouble() -> None:
    flat = [(0.0, 1.0), (5.0, 1.0), (9.0, 1.0)]
    area = _Area("ground", flat, ())
    assert area.covers((4.0, 1.2), 0.5)
    assert not area.covers((4.0, 3.0), 0.5)


def test_wp210c2_long_edges_do_not_fill_every_band() -> None:
    # 4000 teeth, each edge spanning the whole height: in 256 bands, a million entries
    teeth = [(i * 0.1, 100.0 if i % 2 else 0.0) for i in range(4000)]
    outline = [*teeth, (400.0, -1.0), (0.0, -1.0)]
    area = _Area("water", outline, ())
    assert sum(map(len, area._edges)) <= 10 * len(outline)
    assert sum(len(band) for ring in area._sides for band in ring) <= 10 * len(outline)
    assert area.covers((200.05, 1.0), 0.0) is geometry.inside((200.05, 1.0), outline)
