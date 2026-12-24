"""WP-8.3 review: under the bank, memory and what the renderer says of water."""

from typing import Any

import numpy as np
import pytest
import yaml

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.renderer import Renderer, RenderSettings, estimate_render, tile_bytes
from orss.render.scene import RenderScene, compile_scene
from orss.render.water_bank import Bank
from orss.render.water_trace import water_tile_bytes
from orss.render.water_truth import water_depths
from orss.scene.surface.areas import InsideAreas
from orss.services.specs.documents import check_text

WAVELENGTH_NM = np.array([450.0, 650.0])


def ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def document(water: dict[str, Any] | None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "m"},
        "materials": {"m": {"reflectance": 0.3}, "s": {"reflectance": 0.5}},
        **extra,
    }
    if water is not None:
        out["water"] = water
    return out


def shelf(past_m: float = 0.0) -> dict[str, Any]:
    """Water 6 m square, 1 m deep west of x = 0 and 3 m east of it; the shelf's zone reaches
    ``past_m`` beyond the outline."""
    area = ring(-3 - past_m, -3 - past_m, 0, 3 + past_m)
    return {
        "outline": {"areas": [{"outer_m": ring(-3, -3, 3, 3)}]},
        "bottom": {
            "depth": 3.0,
            "material": "s",
            "zones": [{"depth_m": 1.0, "areas": [{"outer_m": area}]}],
        },
    }


def compiled(doc: dict[str, Any]) -> RenderScene:
    checked = check_text(yaml.safe_dump(doc), kind="scene")
    assert checked.spec is not None, checked.issues
    return compile_scene(checked.spec)


def look(doc: dict[str, Any], view_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(radiance, depth, notes)`` of 40 x 40 pixels of 0.2 m seen from the east."""
    camera = Camera(40, 40, 0.2, view_zenith_deg=view_deg, view_azimuth_deg=90.0,
                    projection="orthographic")  # fmt: skip
    found = Renderer(compiled(doc), camera, 30.0, 180.0,
                     settings=RenderSettings(samples_per_pixel=16, workers=1))  # fmt: skip
    light = next(iter(found.tiles())).transfer(WAVELENGTH_NM).k_dir
    return light, water_depths(found, (0, 0, 40, 40))[0], list(found.issues)


@pytest.mark.parametrize("past_m", [0.0, 1.0])
def test_review_h1_beside_an_outline_the_bottom_goes_on_as_at_the_outline(past_m: float) -> None:
    light, depth, _ = look(document(shelf(past_m)))
    row = depth[20]
    west = np.flatnonzero(np.isfinite(row))[:8]
    # every pixel of the shelf's west edge: the rays go on under the bank, where the bottom
    # is as at the edge, 1 m; before, they landed on the 3 m of the rest
    assert row[west] == pytest.approx(np.ones(8), abs=1e-5)
    # and the zone drawn past the outline is the same picture as the one that ends at it
    ended = look(document(shelf(0.0)))
    np.testing.assert_array_equal(light, ended[0])
    np.testing.assert_array_equal(depth, ended[1])


def test_review_h1_the_bank_is_an_islands_and_overlapping_areas_are_one_water() -> None:
    hole = ring(1.0, -1.0, 2.0, 1.0)
    outline = InsideAreas(
        [(ring(-3, -3, 1.5, 3), []), (ring(0, -3, 3, 3), [hole])]  # type: ignore[list-item]
    )
    bank = Bank(outline)
    points = np.array(
        [
            [-4.0, 0.5],  # beyond the west edge
            [4.0, 4.0],  # beyond a corner
            [1.9, 0.2],  # in the hole, east of where the first area covers it
            [0.5, 0.5],  # in the water, where the areas overlap
            [0.0, 3.5],  # beyond an edge the two areas share a line of
        ]
    )
    found = bank.place(points)
    want = np.array([[-3.0, 0.5], [3.0, 3.0], [2.0, 0.2], [0.5, 0.5], [0.0, 3.0]])
    # a micrometre inside the outline
    assert found == pytest.approx(want, abs=1e-5)
    assert np.all(outline.evaluate(found) > 0)


def test_review_h1_the_nearest_point_of_a_fine_outline_is_found() -> None:
    angle = np.linspace(0.0, 2 * np.pi, 5000, endpoint=False)
    circle = np.stack([10 * np.cos(angle), 10 * np.sin(angle)], axis=1)
    outline = InsideAreas([(circle, [])])
    rng = np.random.default_rng(3)
    at, out = rng.uniform(0, 2 * np.pi, 2000), rng.uniform(10.001, 25.0, 2000)
    points = out[:, None] * np.stack([np.cos(at), np.sin(at)], axis=1)
    found = Bank(outline).place(points)
    # nearest: as near as the circle is (the polygon is within 2 micrometres of it, the nudge
    # one more), and on it
    assert np.linalg.norm(points - found, axis=1) == pytest.approx(out - 10, abs=1e-5)
    assert np.linalg.norm(found, axis=1) == pytest.approx(np.full(2000, 10.0), abs=1e-5)


def test_review_m3_water_counts_in_the_estimate_and_in_the_tiles_at_once() -> None:
    wet, dry = compiled(document(shelf())), compiled(document(None))
    camera = Camera(960, 1280, 0.02)
    each = tile_bytes(RenderSettings(tile_size=128), 960, 1280, 9, 95)
    more = water_tile_bytes(128 * 128, 9, 1, 95, scatters=True)
    assert more > 4e8
    fit = each // more + 2  # so many that as many and one more would fit without the water
    settings = RenderSettings(
        tile_size=128,
        workers=64,
        memory_budget_bytes=fit * (each + more),
        history_budget_bytes=1,  # the histories of one tile alone, however many are at once
    )
    one = estimate_render(wet, camera, settings, 9, 95)
    none = estimate_render(dry, camera, settings, 9, 95)
    assert one.tiles_in_flight == fit < none.tiles_in_flight
    # per tile in flight, what water takes (the scenes are otherwise the same)
    assert one.peak_bytes - fit * (each + more) == pytest.approx(
        none.peak_bytes - none.tiles_in_flight * each, abs=10_000
    )
    found = Renderer(wet, camera, 30.0, 180.0, settings=settings)
    assert found.tiles_in_flight(95) < Renderer(
        dry, camera, 30.0, 180.0, settings=settings
    ).tiles_in_flight(95)


def test_review_m5_a_camera_under_the_water_is_said_to_be_so() -> None:
    doc = document({"level_m": 40.0, "bottom": {"depth": 2.0}})
    camera = Camera(8, 8, 0.5, 30.0)
    with pytest.raises(RenderError, match=r"/water/level_m.*not above the water"):
        Renderer(compiled(doc), camera, 30.0, 180.0)


@pytest.mark.parametrize(("bottom_m", "noted"), [(-0.003, False), (-0.05, True)])
def test_review_l2_millimetres_below_the_water_are_not_called_under_it(
    bottom_m: float, noted: bool
) -> None:
    box = {
        "geometry": {"type": "box", "size_m": [1.0, 1.0, 0.5]},
        "transform": {"translation_m": [0.0, 0.0, 0.25 + bottom_m]},
        "material": "m",
        "semantic_class": "thing",
        "instance_id": 1,
    }
    _, _, notes = look(document(shelf(), objects={"b": box}))
    assert any("below the water are not seen" in n for n in notes) is noted


def test_review_l7_pure_water_says_what_is_not_there() -> None:
    from orss.scene.spec.water import WaterBody

    said = WaterBody.model_fields["preset"].description
    assert said is not None
    assert all(part in said for part in ("real, pure", "scatters", "turbidity", "illustrative"))
