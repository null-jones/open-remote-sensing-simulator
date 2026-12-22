"""Limits, holes and warnings of ``inside_areas`` (review of the first version)."""

from typing import Any

import numpy as np
import pytest

from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_checks import MAX_EDGE_TESTS, estimate_seconds_per_million
from orss.scene.spec.surfaces import MAX_MASK_CORNERS
from orss.scene.surface import InsideAreas
from orss.services.specs.documents import check_data

Point = tuple[float, float]


def square(x: float, y: float, size: float) -> list[Point]:
    return [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]


def teeth(n: int) -> list[Point]:
    """``n`` edges crowded into the lowest metre of an outline 1 km high."""
    return [(i * 100 / n, float(i % 2)) for i in range(n)] + [(100.0, 1000.0), (0.0, 1000.0)]


def document(*masks: dict[str, Any]) -> dict[str, Any]:
    layer = {"type": "noise", "material": "m", "coverage": 1, "masks": list(masks)}
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "ground"},
        "materials": {
            "m": {"reflectance": 0.2},
            "ground": {"type": "layered", "base": {"material": "m"}, "layers": [layer]},
        },
    }


def mask(*areas: list[Point], lines: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    found: dict[str, Any] = {"type": "inside_areas"}
    if areas:
        found["areas"] = [{"outer_m": ring} for ring in areas]
    if lines:
        found["lines"] = list(lines)
    return found


def errors(data: dict[str, Any]) -> dict[str, str]:
    return {i.path: i.message for i in check_data(data).issues if i.severity == "error"}


def warnings(data: dict[str, Any]) -> list[str]:
    return [i.message for i in check_data(data).issues if i.severity == "warning"]


def test_edges_crowded_in_one_slab_are_counted_and_refused_naming_the_mask() -> None:
    n = int(MAX_EDGE_TESTS) * 2
    assert InsideAreas(((teeth(n), ()),)).tests_per_point >= n
    found = errors(document(mask(teeth(n))))
    assert "edges and line pieces" in found["/materials/ground/layers/0/masks/0"]


def test_many_areas_on_one_place_count_even_with_hardly_an_edge() -> None:
    sliver = [(0.0, 1.0), (10.0, 1.0), (5.0, 1.0)]
    assert InsideAreas(tuple((sliver, ()) for _ in range(500))).tests_per_point == 0
    triangle = [(0.0, 0.0), (10.0, 0.0), (5.0, 1.0)]
    assert InsideAreas(tuple((triangle, ()) for _ in range(500))).tests_per_point >= 500


def test_an_outline_with_no_sloped_edge_holds_nothing() -> None:
    sliver = [(0.0, 1.0), (10.0, 1.0), (5.0, 1.0)]
    found = InsideAreas(((sliver, ()), (square(20, 0, 2), ()))).evaluate([[5, 1], [21, 1]])
    assert found.tolist() == [0.0, 1.0]


def test_an_uneven_real_outline_is_cut_where_its_corners_are() -> None:
    angle = np.linspace(0, 2 * np.pi, 10_000, endpoint=False)
    radius = 100 + np.random.default_rng(0).uniform(-1, 1, len(angle))
    ring = np.column_stack([radius * np.cos(angle), radius * np.sin(angle) ** 5])
    found = InsideAreas(((ring.tolist(), ()),))
    # slabs of equal height would put about 5 900 edges into one
    assert found.tests_per_point < 500


def test_a_huge_outline_beside_tiny_ones_does_not_fill_millions_of_cells() -> None:
    areas = tuple((ring, ()) for ring in (square(0, 0, 5000), square(0, 0, 1), square(2, 0, 1)))
    found = InsideAreas(areas)
    assert found.evaluate([[2500, 2500], [6000, 0]]).tolist() == [1.0, 0.0]
    assert len(found._outlines.index.items) <= 200_000  # the memory guard


def test_line_pieces_count_and_cost_time() -> None:
    line = {"points_m": [[0, 0], [1, 0]], "width_m": 1}
    one = InsideAreas(lines=(([(0, 0), (1, 0)], 1.0),)).tests_per_point
    many = InsideAreas(lines=tuple(([(0, 0), (1, 0)], 1.0) for _ in range(100))).tests_per_point
    assert many == pytest.approx(100 * one)

    def seconds(count: int) -> float:
        found = SceneSpec.model_validate(document(mask(lines=(line,) * count)))
        return estimate_seconds_per_million(found.materials["ground"])  # type: ignore[arg-type]

    assert seconds(101) - seconds(1) == pytest.approx(0.03 * 100 * one)


@pytest.mark.parametrize(
    ("holes", "points", "expected"),
    [
        # a hole reaching outside its outline takes away and adds nothing
        ([square(5, 0, 10)], [[2, 2], [7, 2], [12, 2]], [1, 0, 0]),
        # a hole given twice is still a hole
        ([square(2, 2, 2), square(2, 2, 2)], [[3, 3], [1, 1]], [0, 1]),
        # two holes that overlap
        ([square(2, 2, 4), square(4, 4, 4)], [[5, 5], [3, 3], [7, 7], [9, 9]], [0, 0, 0, 1]),
    ],
)
def test_a_point_is_inside_the_outline_and_no_hole(
    holes: list[list[Point]], points: list[list[float]], expected: list[int]
) -> None:
    assert InsideAreas(((square(0, 0, 10), holes),)).evaluate(points).tolist() == expected


@pytest.mark.parametrize("part", ["holes", "lines"])
def test_hole_corners_and_line_points_count_towards_the_corner_limit(part: str) -> None:
    half = MAX_MASK_CORNERS // 2 + 1
    ring = [(float(i), float(i % 2)) for i in range(half)]
    if part == "holes":
        found = {"type": "inside_areas", "areas": [{"outer_m": ring, "holes_m": [ring]}]}
    else:
        line = {"points_m": ring, "width_m": 1}
        found = {"type": "inside_areas", "lines": [line, line]}
    assert any("corners and line points" in m for m in errors(document(found)).values())


def test_invert_is_everywhere_else() -> None:
    def weights(invert: bool) -> Any:
        from orss.scene.layered import compile_scene

        data = document({**mask(square(0, 0, 4)), "invert": invert})
        data["materials"]["m2"] = {"reflectance": 0.5}
        data["materials"]["ground"]["layers"][0]["material"] = "m2"
        scene = compile_scene(SceneSpec.model_validate(data))
        return scene.surface(0).weights(np.array([[2.0, 2.0], [9.0, 9.0]]))[1].tolist()

    assert weights(False) == [1.0, 0.0]
    assert weights(True) == [0.0, 1.0]


@pytest.mark.parametrize(
    ("ring", "words"),
    [
        ([(0, 0), (10, 10), (10, 0), (0, 10)], "crosses itself"),
        ([(0, 0), (5, 0), (10, 0)], "no area"),
        ([(1, 1), (1, 1), (1, 1)], "no area"),
    ],
)
def test_an_outline_that_looks_mistaken_is_warned_of(ring: list[Point], words: str) -> None:
    data = document(mask(ring))
    assert errors(data) == {}
    assert any(words in m for m in warnings(data))
    assert not any("outline" in m for m in warnings(document(mask(square(0, 0, 4)))))
